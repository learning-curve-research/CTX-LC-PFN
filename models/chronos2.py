"""Baseline: Chronos-2, a pretrained time-series forecaster, evaluated without fine-tuning
(paper Section 5.1, Appendix A.4).

Chronos-2 outputs quantile forecasts. One `predict_quantiles` call per batch requests the
union of its 21 trained quantile levels (0.01 ... 0.99) and the 15 levels j/16 used for
calibration; levels that were not trained are interpolated by the model.

* Quantile loss and MSCE are computed from the 15 calibration levels.
* NLL uses a predictive density reconstructed from the 21 trained levels: the predicted
  quantiles v_j at levels tau_j define a piecewise-linear CDF through (0, 0), (v_j, tau_j),
  (1, 1), i.e. a piecewise-constant density (tau_{j+1} - tau_j) / (v_{j+1} - v_j). Quantile
  crossing is removed by monotone rearrangement (sorting the predicted values), and interval
  widths are lower-bounded by MIN_INTERVAL_WIDTH (2e-5) to keep the density bounded.
* Point metrics use the predicted median.

The performance values lie in [0, 1] while Chronos-2 forecasts on the real line, so the
observed prefix is passed in softened-logit space and the predicted quantiles are mapped back.

Requires `pip install chronos-forecasting` (version 2.3.1 was used for the paper).
"""
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from models.curves import SCORE_MAX, SCORE_MIN, group_tensor_indices_by_valid_length, stack_group_curves

CHRONOS_MODEL = "amazon/chronos-2"
# The 21 trained quantile levels of Chronos-2 (used if `pipeline.quantiles` is unavailable).
CHRONOS2_TRAINED_LEVELS = [
    0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
]
# Lower bound on the interval widths of the piecewise density, which caps the density and hence
# the NLL.
MIN_INTERVAL_WIDTH = 2e-5


def load_chronos2():
    """The Chronos-2 pipeline on the best available device and its trained quantile levels."""
    from chronos import Chronos2Pipeline

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pipeline = Chronos2Pipeline.from_pretrained(CHRONOS_MODEL, device_map=device)
    return pipeline, [float(l) for l in getattr(pipeline, "quantiles", CHRONOS2_TRAINED_LEVELS)]


def build_quantile_levels(density_levels, num_quantile_levels: int):
    """Union of the density levels and the m/(M+1) confidence levels, plus index maps."""
    conf_levels = [m / (num_quantile_levels + 1) for m in range(1, num_quantile_levels + 1)]
    all_levels = sorted({round(float(l), 6) for l in list(density_levels) + conf_levels})
    density_idx = [all_levels.index(round(float(l), 6)) for l in density_levels]
    conf_idx = [all_levels.index(round(l, 6)) for l in conf_levels]
    median_idx = all_levels.index(0.5)
    return all_levels, conf_levels, density_idx, conf_idx, median_idx


def softened_logit(y: Tensor, eps: float = 1e-4) -> Tensor:
    """Map [0, 1] to R: z = logit(eps + (1 - 2*eps) * y), with 0 < eps < 0.5.

    Returns a tensor with the same shape, device and floating dtype as y.
    """
    if not 0.0 < eps < 0.5:
        raise ValueError(f"eps must be between 0 and 0.5, got {eps}")

    if not y.is_floating_point():
        y = y.float()

    eps_tensor = torch.as_tensor(eps, dtype=y.dtype, device=y.device)
    y_soft = eps_tensor + (1.0 - 2.0 * eps_tensor) * y

    return torch.logit(y_soft)


def inverse_softened_logit(z: Tensor, eps: float = 1e-4) -> Tensor:
    """Inverse of softened_logit: y = (sigmoid(z) - eps) / (1 - 2*eps), clipped to [SCORE_MIN, 1]."""
    if not 0.0 < eps < 0.5:
        raise ValueError(f"eps must be between 0 and 0.5, got {eps}")

    if not z.is_floating_point():
        z = z.float()

    eps_tensor = torch.as_tensor(eps, dtype=z.dtype, device=z.device)
    y_soft = torch.sigmoid(z)
    y = (y_soft - eps_tensor) / (1.0 - 2.0 * eps_tensor)

    return y.clamp(SCORE_MIN, 1.0)


@torch.no_grad()
def chronos2_quantiles(pipeline, contexts: torch.Tensor, num_last_anchor: int, levels):
    """Forecast a batch of same-length contexts and return the predicted quantile values.

    contexts: [B, cutoff] float32 (cpu; the pipeline moves data to its own device and
    batches internally).

    The forecast is made in softened-logit space and the predicted quantiles are mapped back,
    so it cannot leave [0, 1]. The sigmoid is monotone, so the quantile order survives.

    Returns values: [K, B, len(levels)] float32 on cpu.
    """
    inputs = softened_logit(contexts.unsqueeze(1))  # [B, 1, cutoff] = (n_series, n_variates, history)
    quantiles, _ = pipeline.predict_quantiles(
        inputs,
        prediction_length=num_last_anchor,
        quantile_levels=list(levels),
    )
    values = inverse_softened_logit(torch.stack([q[0] for q in quantiles]))  # [B, K, n_levels]
    return values.to(torch.float32).cpu().permute(1, 0, 2).contiguous()  # [K, B, n_levels]


def _min_gap_push(knots: torch.Tensor, min_width: float, lower: float, upper: float):
    """Smallest feasible knot vector that is >= `knots` componentwise (left-to-right push).

    `v[i+1] - v[i] >= d` is equivalent to `u[i] = v[i] - i*d` being non-decreasing, so the
    push is a cummax in u-space. Pinning u's endpoints afterwards preserves monotonicity:
    the first entry can only be lowered and the last can only be raised.
    """
    n_knots = knots.shape[-1]
    offsets = torch.arange(n_knots, dtype=knots.dtype, device=knots.device) * min_width
    u_max = upper - (n_knots - 1) * min_width
    u = (knots - offsets).clamp(lower, u_max)
    u = torch.cummax(u, dim=-1).values
    u = torch.cat(
        [torch.full_like(u[..., :1], lower), u[..., 1:-1], torch.full_like(u[..., -1:], u_max)],
        dim=-1,
    )
    return u + offsets


def separate_knots(knots: torch.Tensor, min_width: float, lower: float, upper: float):
    """Push CDF knots apart so every segment is at least `min_width` wide, endpoints pinned.

    The constraints are linear, so the feasible set is convex: a left-to-right push and its
    mirror image are both feasible, hence so is their average. Averaging matters -- a bare
    cummax only ever moves knots upward, which spreads a collapsed cluster in one direction
    and biases the density off-centre.
    """
    n_segments = knots.shape[-1] - 1
    if n_segments * min_width > upper - lower:
        raise ValueError(
            f"min_width={min_width:g} is infeasible: {n_segments} segments need "
            f"{n_segments * min_width:g} of room but the support is only {upper - lower:g} wide"
        )
    # The downward push is the upward one on the reflected support [-upper, -lower].
    pushed_up = _min_gap_push(knots, min_width, lower, upper)
    pushed_down = -_min_gap_push(-knots.flip(-1), min_width, -upper, -lower).flip(-1)
    return 0.5 * (pushed_up + pushed_down)


def piecewise_quantile_nll(values: torch.Tensor, levels, y: torch.Tensor, min_width: float):
    """NLL of y under the piecewise-constant density implied by predicted quantiles
    (Appendix A.4).

    The predicted values are sorted (monotone rearrangement). The CDF is piecewise-linear
    through (0, 0), (v_1, tau_1), ..., (v_n, tau_n), (1, 1); the density on each segment is
    (tau_{j+1} - tau_j) / (v_{j+1} - v_j).

    Interval widths are lower-bounded by `min_width`. The knots are pushed apart rather than
    the widths floored, so the density still integrates to 1 (a no-op on well-separated
    quantiles).

    values: [K, B, n] predicted quantile values at `levels` (strictly inside (0, 1)).
    y:      [K, B] true values.
    Returns nll: [K, B].
    """
    values = values.sort(dim=-1).values.clamp(SCORE_MIN, SCORE_MAX)
    K, B, n = values.shape
    lv = torch.as_tensor(list(levels), dtype=values.dtype, device=values.device)

    # A repeated or out-of-order level would give a zero or negative segment mass.
    if lv.ndim != 1 or lv.numel() != n:
        raise ValueError(
            f"levels must be 1-D with one entry per quantile: got {tuple(lv.shape)} for "
            f"values with {n} quantiles"
        )
    if not bool(torch.all((lv > 0) & (lv < 1))):
        raise ValueError(f"levels must lie strictly inside (0, 1): got {lv.tolist()}")
    if not bool(torch.all(lv[1:] > lv[:-1])):
        raise ValueError(f"levels must be strictly increasing: got {lv.tolist()}")

    # Support = [SCORE_MIN, SCORE_MAX], the interval `values` and `y` are clamped into.
    low = values.new_full((K, B, 1), SCORE_MIN)
    high = values.new_full((K, B, 1), SCORE_MAX)
    v = torch.cat([low, values, high], dim=-1)                       # [K, B, n+2]
    q = torch.cat([lv.new_zeros(1), lv, lv.new_ones(1)])             # [n+2]

    v = separate_knots(v, min_width, SCORE_MIN, SCORE_MAX)
    widths = v[..., 1:] - v[..., :-1]                                # [K, B, n+1], all >= min_width
    density = (q[1:] - q[:-1]).view(1, 1, -1) / widths               # [K, B, n+1]

    y_c = y.clamp(SCORE_MIN, SCORE_MAX)
    # right=True puts a y that lands exactly on a knot in the segment to its right; with the
    # knots separated there is no longer a run of identical knots for it to fall between.
    seg = torch.searchsorted(
        v.contiguous(), y_c.unsqueeze(-1).contiguous(), right=True
    ).squeeze(-1)
    seg = (seg - 1).clamp(0, n)                                       # segment of y
    density_y = torch.gather(density, -1, seg.unsqueeze(-1)).squeeze(-1)
    return -torch.log(density_y.clamp_min(1e-30))


@torch.no_grad()
def eval_chronos_native(
    pipeline,
    test_curves: torch.Tensor,
    num_last_anchor: int,
    density_levels,
    num_quantile_levels: int = 15,
    min_interval_width: float = 2e-5,
    verbose=True,
):
    """Evaluate Chronos-2 at one cutoff. All metrics come from one `predict_quantiles` call
    per group of same-length curves: the piecewise-density NLL, coverage (MSCE) and quantile
    loss at the calibration levels, and the point metrics of the predicted median."""
    device = test_curves.device
    all_levels, conf_level_list, density_idx, conf_idx, median_idx = build_quantile_levels(
        density_levels, num_quantile_levels
    )
    conf_levels = torch.tensor(conf_level_list, dtype=torch.float32, device=device)

    anchor_sizes = torch.ceil(
        16 * 2 ** (torch.arange(137, dtype=torch.float32, device=device) / 8)
    )  # [137]

    rmsle_list, mse_list, nll_list, mae_list, mae_x_list, last_mae_list = [], [], [], [], [], []
    mase_list = []
    coverage_count = torch.zeros_like(conf_levels)
    pinball_sum = torch.tensor(0.0, device=device)
    total_tail_points = 0
    length_to_indices = group_tensor_indices_by_valid_length(test_curves, num_last_anchor)

    if not length_to_indices:
        return (
            float("nan"), [],
            float("nan"), [],
            float("inf"), [],
            float("nan"), float("nan"),
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
        )

    total_curves = sum(len(v) for v in length_to_indices.values())
    pbar = tqdm(total=total_curves, desc="Eval chronos-2 native quantiles", disable=not verbose)

    for valid_length in sorted(length_to_indices.keys()):
        idxs = length_to_indices[valid_length]
        cutoff = valid_length - num_last_anchor

        # training-set sizes of the held-out anchors
        tail_anchor_sizes = anchor_sizes[cutoff:valid_length].unsqueeze(1)  # [K,1]

        y_full = stack_group_curves(test_curves, idxs, valid_length)   # [L, B]
        y_tail = y_full[cutoff:]                                        # [K, B]
        contexts = y_full[:cutoff].transpose(0, 1).contiguous()         # [B, cutoff]

        qvals = chronos2_quantiles(pipeline, contexts, num_last_anchor, all_levels)  # [K, B, n_levels]

        y_tail_clamped = torch.clamp(y_tail, min=SCORE_MIN, max=SCORE_MAX)

        nll = piecewise_quantile_nll(
            qvals[..., density_idx], density_levels, y_tail, min_interval_width
        )  # [K, B]

        pred_median = torch.clamp(qvals[..., median_idx], min=SCORE_MIN, max=SCORE_MAX)  # [K, B]

        rmsle_per_curve = torch.sqrt(
            torch.mean((torch.log1p(pred_median) - torch.log1p(y_tail_clamped)) ** 2, dim=0)
        )  # [B]
        mse_per_curve = torch.mean((pred_median - y_tail_clamped) ** 2, dim=0)  # [B]
        mae_per_curve = torch.mean(torch.abs(pred_median - y_tail_clamped), dim=0)  # [B]
        # MASE scale: mean absolute one-step difference of the observed prefix
        # (Hyndman & Koehler); undefined for <2 observed points or a flat prefix.
        if cutoff >= 2:
            mase_scale = torch.mean(
                torch.abs(y_full[1:cutoff] - y_full[:cutoff - 1]), dim=0
            )  # [B]
        else:
            mase_scale = torch.zeros_like(mae_per_curve)
        mase_per_curve = torch.where(
            mase_scale > 0,
            mae_per_curve / mase_scale,
            torch.full_like(mae_per_curve, float("nan")),
        )  # [B]
        mae_x_per_curve = torch.mean(
            torch.abs(tail_anchor_sizes * (pred_median - y_tail_clamped)),
            dim=0,
        )  # [B]
        # absolute error at the last anchor (as avg_last_mae in models.metric)
        last_mae_per_curve = torch.abs(pred_median[-1] - y_tail_clamped[-1])  # [B]

        quantiles = torch.clamp(qvals[..., conf_idx], min=SCORE_MIN, max=SCORE_MAX)  # [K, B, M]
        y_tail_expanded = y_tail_clamped.unsqueeze(-1)                                # [K, B, 1]
        coverage_count += (y_tail_expanded <= quantiles).sum(dim=(0, 1)).to(conf_levels.dtype)
        residual = y_tail_expanded - quantiles
        pinball = torch.where(
            residual >= 0,
            conf_levels.view(1, 1, -1) * residual,
            (conf_levels.view(1, 1, -1) - 1.0) * residual,
        )
        pinball_sum += pinball.sum()
        total_tail_points += y_tail.numel()

        rmsle_list.extend(rmsle_per_curve.detach().cpu().tolist())
        mse_list.extend(mse_per_curve.detach().cpu().tolist())
        mae_list.extend(mae_per_curve.detach().cpu().tolist())
        mase_list.extend(mase_per_curve.detach().cpu().tolist())
        mae_x_list.extend(mae_x_per_curve.detach().cpu().tolist())
        last_mae_list.extend(last_mae_per_curve.detach().cpu().tolist())
        nll_list.extend(nll.detach().reshape(-1).cpu().tolist())

        pbar.update(len(idxs))

    pbar.close()

    avg_rmsle = float(np.mean(rmsle_list)) if rmsle_list else float("nan")
    avg_mse = float(np.mean(mse_list)) if mse_list else float("nan")
    avg_nll = float(np.mean(nll_list)) if nll_list else float("inf")
    avg_mae = float(np.mean(mae_list)) if mae_list else float("nan")
    # nanmean: per-curve MASE is NaN for <2-point or flat observed prefixes.
    _mase_arr = np.asarray(mase_list, dtype=np.float64)
    avg_mase = float(np.nanmean(_mase_arr)) if np.sum(~np.isnan(_mase_arr)) > 0 else float("nan")
    avg_mae_x = float(np.mean(mae_x_list)) if mae_x_list else float("nan")
    avg_last_mae = float(np.mean(last_mae_list)) if last_mae_list else float("nan")
    if total_tail_points == 0:
        avg_msce = float("nan")
        avg_pinball = float("nan")
    else:
        observed = coverage_count / float(total_tail_points)
        avg_msce = float(((observed - conf_levels) ** 2).mean().item())
        avg_pinball = float((pinball_sum / float(total_tail_points * conf_levels.numel())).item())

    return (
        avg_rmsle, rmsle_list,
        avg_mse, mse_list,
        avg_nll, nll_list,
        avg_msce, avg_pinball,
        avg_mae, mae_list,
        avg_mase, mase_list,
        avg_mae_x, mae_x_list,
        avg_last_mae, last_mae_list,
    )
