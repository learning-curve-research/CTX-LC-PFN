"""Baseline mmf4 as a predictive distribution (paper Section 5.1, Appendix A.3).

On every curve, mmf4 is fitted to the observed prefix by Levenberg-Marquardt least squares (REP
random initializations, lowest training error kept). Its extrapolation is the mean of a Gaussian
whose scale is estimated, per cutoff and prediction horizon, as the root mean squared residual
over the training curves of the split. The Gaussian is truncated to [1e-8, 1], renormalized, and
integrated over the same equal-frequency bins as the PFN models, which gives a binned predictive
distribution that is scored with the same criterion.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from models import bar_distribution
from models.curves import (
    SCORE_MIN,
    SCORE_MAX,
    extract_valid_anchor_indices,
    extract_valid_curve,
    fit_tail_prediction,
    get_anchor_slices,
    get_batch_limit,
    group_indices_by_valid_length,
    make_rng,
)

# Settings of the paper, shared with models/last1.py.
NUM_BARS = 1000        # bins of the predictive distribution, as for the PFNs
BIN_NOISE_STD = 1e-5   # jitter added to the training values before the bin edges are fitted
BAR_PROB_EPS = 1e-12   # floor of the bin probabilities
REP = 5                # random initializations per mmf4 fit


def build_frequency_bar_criterion(
    train_curves: np.ndarray,
    num_bars: int,
    bin_noise_std: float,
    seed: int,
):
    """The 1000-bin equal-frequency discretization of the PFN models, fitted on the values of
    the training curves (slightly jittered so that bin borders are distinct)."""
    ys = train_curves[np.isfinite(train_curves)].astype(np.float32, copy=False)
    if ys.size < num_bars:
        raise ValueError(
            f"Need at least num_bars finite y values; got {ys.size} for {num_bars} bars."
        )
    if bin_noise_std > 0:
        rng = np.random.RandomState(int(seed) % (2 ** 32 - 1))
        ys = ys + rng.normal(0.0, float(bin_noise_std), size=ys.shape).astype(np.float32)
    bucket_limits = bar_distribution.get_bucket_limits(
        int(num_bars),
        ys=torch.from_numpy(ys).float(),
    )
    return bar_distribution.FullSupportBarDistribution(bucket_limits).eval()


def truncated_gaussian_bar_logits(mu, sigma, criterion, prob_eps: float):
    """Log-probabilities over the bins of `criterion` for Normal(mu, sigma) truncated to
    [SCORE_MIN, SCORE_MAX] (sigma floored at 1e-6)."""
    mu_t = torch.as_tensor(mu, dtype=torch.float64).view(-1, 1)
    sigma_t = torch.as_tensor(sigma, dtype=torch.float64).view(-1, 1).clamp_min(1e-6)
    borders = criterion.borders.detach().to(dtype=torch.float64)

    left = borders[:-1].clone()
    right = borders[1:].clone()
    left[0] = SCORE_MIN
    right[-1] = SCORE_MAX
    left = torch.clamp(left, SCORE_MIN, SCORE_MAX).view(1, -1)
    right = torch.clamp(right, SCORE_MIN, SCORE_MAX).view(1, -1)

    normal = torch.distributions.Normal(
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
    )
    z_low = (SCORE_MIN - mu_t) / sigma_t
    z_high = (SCORE_MAX - mu_t) / sigma_t
    normalizer = (normal.cdf(z_high) - normal.cdf(z_low)).clamp_min(prob_eps)

    valid_width = right > left
    mass = normal.cdf((right - mu_t) / sigma_t) - normal.cdf((left - mu_t) / sigma_t)
    mass = torch.where(valid_width, mass, torch.zeros_like(mass))
    probs = (mass / normalizer).clamp_min(prob_eps)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.log(probs).to(dtype=torch.float32)


@torch.no_grad()
def fit_sigma_parametric(
    train_curves: np.ndarray,
    num_last_anchor: int,
    model_id: str,
    rep: int = 5,
    max_batch_size=None,
    verbose: bool = True,
    fit_seed: int = 0,
):
    """Gaussian scale per prediction horizon for one cutoff, from the training curves.

    Fits the parametric curve on the prefix of every training curve, measures the residuals on
    its last `num_last_anchor` anchors, and returns sqrt(mean squared residual) per horizon.
    Horizons without a valid fit get the mean scale of the remaining horizons.
    """
    length_to_indices = group_indices_by_valid_length(train_curves, num_last_anchor)
    if not length_to_indices:
        return (
            np.full((num_last_anchor,), np.nan, dtype=np.float64),
            np.zeros((num_last_anchor,), dtype=np.int64),
            0.0, 0.0, 0,
        )

    sum_sq_error = np.zeros(num_last_anchor, dtype=np.float64)
    total_points = np.zeros(num_last_anchor, dtype=np.int64)
    fails_init_list, fails_fit_list = [], []
    fit_count = 0

    total_curves = sum(len(v) for v in length_to_indices.values())
    pbar = tqdm(total=total_curves, desc=f"Fit sigma ({model_id})", disable=not verbose)

    for valid_length in sorted(length_to_indices.keys()):
        idxs = length_to_indices[valid_length]
        cutoff = valid_length - num_last_anchor
        batch_limit = get_batch_limit(len(idxs), max_batch_size)

        for start in range(0, len(idxs), batch_limit):
            chunk = idxs[start:start + batch_limit]
            for curve_idx in chunk:
                y = extract_valid_curve(train_curves, curve_idx, valid_length)
                y_tail = y[cutoff:valid_length]
                if y_tail.shape[0] != num_last_anchor:
                    continue

                # Per curve, not per length group: curves with a leading NaN or a
                # mid-curve hole sit on different real anchors than their hole-free
                # group mates.
                x_prefix, x_tail = get_anchor_slices(
                    extract_valid_anchor_indices(train_curves, curve_idx, valid_length),
                    num_last_anchor,
                )

                pred, fails_init, fails_fit, _ = fit_tail_prediction(
                    y=y, x_prefix=x_prefix, x_tail=x_tail,
                    model_id=model_id, rep=rep,
                    rng=make_rng(fit_seed, curve_idx),
                )
                if pred is None:
                    continue

                residual = y_tail - pred
                finite = np.isfinite(residual)
                sum_sq_error[finite] += residual[finite] ** 2
                total_points[finite] += 1
                fails_init_list.append(fails_init)
                fails_fit_list.append(fails_fit)
                fit_count += 1

            pbar.update(len(chunk))

    pbar.close()

    sigma = np.full((num_last_anchor,), np.nan, dtype=np.float64)
    valid_steps = total_points > 0
    sigma[valid_steps] = np.sqrt(
        np.clip(sum_sq_error[valid_steps] / total_points[valid_steps].astype(np.float64), 1e-12, None)
    )
    if np.any(~valid_steps) and np.any(valid_steps):
        sigma[~valid_steps] = float(np.mean(sigma[valid_steps]))

    avg_fi = float(np.mean(fails_init_list)) if fails_init_list else 0.0
    avg_ff = float(np.mean(fails_fit_list)) if fails_fit_list else 0.0
    return sigma, total_points, avg_fi, avg_ff, fit_count


@torch.no_grad()
def eval_parametric_binned_truncnorm(
    test_curves: np.ndarray,
    num_last_anchor: int,
    model_id: str,
    sigma,
    criterion,
    rep: int = 5,
    num_quantile_levels: int = 15,
    max_batch_size=None,
    verbose: bool = True,
    fit_seed: int = 0,
    prob_eps: float = 1e-12,
):
    """Evaluate the parametric baseline at one cutoff.

    For each curve:
      - fit the parametric curve on the observed prefix -> mean prediction for the tail;
      - pair it with the per-horizon scale `sigma` -> truncated Normal(mean, sigma_j);
      - integrate it over the bins of `criterion` -> log-probabilities;
      - compute the metrics of Appendix F.1 (curves whose fit fails are skipped).
    """
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sigma.size == 1:
        sigma = np.repeat(sigma, num_last_anchor)
    if sigma.size != num_last_anchor:
        raise ValueError(f"sigma must have length {num_last_anchor}, got {sigma.size}")
    finite_sigma = sigma[np.isfinite(sigma) & (sigma > 0)]
    if finite_sigma.size == 0:
        sigma = np.full((num_last_anchor,), 1e-6, dtype=np.float64)
    else:
        sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, float(np.mean(finite_sigma)))
        sigma = np.clip(sigma, 1e-6, None)

    conf_levels = (
        np.arange(1, num_quantile_levels + 1, dtype=np.float64) / float(num_quantile_levels + 1)
    )

    rmsle_list, mse_list, nll_list, mae_list, mase_list, mae_x_list = [], [], [], [], [], []
    fails_init_list, fails_fit_list = [], []
    coverage_count = np.zeros_like(conf_levels)
    pinball_sum = 0.0
    total_tail_points = 0

    length_to_indices = group_indices_by_valid_length(test_curves, num_last_anchor)
    if not length_to_indices:
        return (
            float("nan"), [], float("nan"), [], float("inf"), [],
            float("nan"), float("nan"),
            float("nan"), [], float("nan"), [], float("nan"), [],
            0.0, 0.0,
        )

    total_curves = sum(len(v) for v in length_to_indices.values())
    pbar = tqdm(total=total_curves, desc=f"Eval {model_id} truncnorm bins", disable=not verbose)

    for valid_length in sorted(length_to_indices.keys()):
        idxs = length_to_indices[valid_length]
        cutoff = valid_length - num_last_anchor
        batch_limit = get_batch_limit(len(idxs), max_batch_size)

        for start in range(0, len(idxs), batch_limit):
            chunk = idxs[start:start + batch_limit]
            chunk_nll_rows = []   # per-curve [K] NLL rows of this chunk
            for curve_idx in chunk:
                y = extract_valid_curve(test_curves, curve_idx, valid_length)
                y_tail = y[cutoff:valid_length]
                if y_tail.shape[0] != num_last_anchor:
                    continue

                # Per curve, not per length group -- see fit_sigma_parametric.
                x_prefix, x_tail = get_anchor_slices(
                    extract_valid_anchor_indices(test_curves, curve_idx, valid_length),
                    num_last_anchor,
                )

                pred, fails_init, fails_fit, _ = fit_tail_prediction(
                    y=y, x_prefix=x_prefix, x_tail=x_tail,
                    model_id=model_id, rep=rep,
                    rng=make_rng(fit_seed, curve_idx),
                )
                if pred is None:
                    continue

                mu_tail = np.clip(pred, SCORE_MIN, SCORE_MAX)
                logits = truncated_gaussian_bar_logits(
                    mu_tail, sigma, criterion, prob_eps=prob_eps,
                ).unsqueeze(1)  # [K, 1, num_bars]
                y_tail_t = torch.as_tensor(
                    np.clip(y_tail, SCORE_MIN, SCORE_MAX), dtype=torch.float32,
                ).view(num_last_anchor, 1)

                nll = criterion(logits, y_tail_t).squeeze(1)
                pred_median = criterion.icdf(logits, 0.5).squeeze(1)
                pred_median_np = np.clip(
                    pred_median.detach().cpu().numpy().astype(np.float64, copy=False),
                    SCORE_MIN, SCORE_MAX,
                )

                y_tail_clamped = np.clip(y_tail, SCORE_MIN, SCORE_MAX)
                rmsle = float(np.sqrt(np.mean((np.log1p(pred_median_np) - np.log1p(y_tail_clamped)) ** 2)))
                mse = float(np.mean((pred_median_np - y_tail_clamped) ** 2))
                mae = float(np.mean(np.abs(pred_median_np - y_tail_clamped)))
                # MASE scale: mean absolute one-step difference of the observed prefix
                # (Hyndman & Koehler); undefined for <2 observed points or a flat prefix.
                mase_scale = float(np.mean(np.abs(np.diff(y[:cutoff])))) if cutoff >= 2 else 0.0
                mase = mae / mase_scale if mase_scale > 0 else float("nan")
                mae_x = float(np.mean(np.abs(x_tail * (pred_median_np - y_tail_clamped))))

                quantiles = np.stack(
                    [
                        np.clip(
                            criterion.icdf(logits, float(level)).squeeze(1).detach().cpu().numpy().astype(np.float64),
                            SCORE_MIN, SCORE_MAX,
                        )
                        for level in conf_levels
                    ],
                    axis=1,
                )  # [K, M]
                coverage_count += (y_tail_clamped[:, None] <= quantiles).sum(axis=0)
                residual = y_tail_clamped[:, None] - quantiles
                pinball = np.where(
                    residual >= 0,
                    conf_levels[None, :] * residual,
                    (conf_levels[None, :] - 1.0) * residual,
                )
                pinball_sum += float(np.sum(pinball))
                total_tail_points += int(y_tail.size)

                rmsle_list.append(rmsle)
                mse_list.append(mse)
                mae_list.append(mae)
                mase_list.append(mase)
                mae_x_list.append(mae_x)
                chunk_nll_rows.append(nll.detach().reshape(-1).cpu().numpy().astype(np.float64))
                fails_init_list.append(fails_init)
                fails_fit_list.append(fails_fit)

            if chunk_nll_rows:
                # Same layout as models.metric: one [K, B] block per chunk, flattened
                # horizon-major (k * B + b), so that models can be paired by array position.
                nll_list.extend(np.stack(chunk_nll_rows, axis=0).T.reshape(-1).tolist())
            pbar.update(len(chunk))

    pbar.close()

    avg_rmsle = float(np.mean(rmsle_list)) if rmsle_list else float("nan")
    avg_mse = float(np.mean(mse_list)) if mse_list else float("nan")
    avg_nll = float(np.mean(nll_list)) if nll_list else float("inf")
    avg_mae = float(np.mean(mae_list)) if mae_list else float("nan")
    _mase_arr = np.asarray(mase_list, dtype=np.float64)
    avg_mase = float(np.nanmean(_mase_arr)) if np.sum(~np.isnan(_mase_arr)) > 0 else float("nan")
    avg_mae_x = float(np.mean(mae_x_list)) if mae_x_list else float("nan")
    if total_tail_points == 0:
        avg_msce = float("nan")
        avg_pinball = float("nan")
    else:
        observed = coverage_count / float(total_tail_points)
        avg_msce = float(np.mean((observed - conf_levels) ** 2))
        avg_pinball = float(pinball_sum / float(total_tail_points * conf_levels.size))

    avg_fi = float(np.mean(fails_init_list)) if fails_init_list else 0.0
    avg_ff = float(np.mean(fails_fit_list)) if fails_fit_list else 0.0

    return (
        avg_rmsle, rmsle_list,
        avg_mse, mse_list,
        avg_nll, nll_list,
        avg_msce, avg_pinball,
        avg_mae, mae_list,
        avg_mase, mase_list,
        avg_mae_x, mae_x_list,
        avg_fi, avg_ff,
    )
