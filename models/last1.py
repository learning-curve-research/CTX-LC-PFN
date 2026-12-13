"""Baseline last1: every future value is predicted by the last observed one (paper Section 5.1,
Appendix A.3).

As for mmf4 (models/parametric.py), the point prediction becomes a predictive distribution:
it is the mean of a Gaussian whose scale is estimated, per cutoff and prediction horizon, as the
root mean squared residual over the training curves of the split. The Gaussian is truncated to
[1e-8, 1], renormalized, and integrated over the same equal-frequency bins as the PFN models
(built by models.parametric.build_frequency_bar_criterion).
"""
import numpy as np
import torch
from tqdm import tqdm

from models.curves import SCORE_MAX, SCORE_MIN, group_tensor_indices_by_valid_length, stack_group_curves


def truncated_gaussian_bar_logits(mu, sigma, criterion, prob_eps: float):
    """Log-probabilities over the bins of `criterion` for Normal(mu, sigma) truncated to
    [SCORE_MIN, SCORE_MAX]. mu: [K, B], sigma: [K, 1]."""
    device = mu.device
    mu_t = torch.clamp(mu.to(dtype=torch.float64), SCORE_MIN, SCORE_MAX)
    sigma_t = sigma.to(device=device, dtype=torch.float64).clamp_min(1e-6)
    borders = criterion.borders.detach().to(device=device, dtype=torch.float64)

    left = borders[:-1].clone()
    right = borders[1:].clone()
    left[0] = SCORE_MIN
    right[-1] = SCORE_MAX
    left = torch.clamp(left, SCORE_MIN, SCORE_MAX).view(1, 1, -1)
    right = torch.clamp(right, SCORE_MIN, SCORE_MAX).view(1, 1, -1)

    normal = torch.distributions.Normal(
        torch.tensor(0.0, dtype=torch.float64, device=device),
        torch.tensor(1.0, dtype=torch.float64, device=device),
    )
    z_low = (SCORE_MIN - mu_t) / sigma_t
    z_high = (SCORE_MAX - mu_t) / sigma_t
    normalizer = (normal.cdf(z_high) - normal.cdf(z_low)).clamp_min(prob_eps)

    valid_width = right > left
    mass = normal.cdf((right - mu_t.unsqueeze(-1)) / sigma_t.unsqueeze(-1)) - normal.cdf(
        (left - mu_t.unsqueeze(-1)) / sigma_t.unsqueeze(-1)
    )
    mass = torch.where(valid_width, mass, torch.zeros_like(mass))
    probs = (mass / normalizer.unsqueeze(-1)).clamp_min(prob_eps)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.log(probs).to(dtype=torch.float32)


@torch.no_grad()
def fit_sigma_last1(
    train_curves: torch.Tensor,
    num_last_anchor: int,
    max_batch_size=None,
    verbose=True,
):
    """Gaussian scale per prediction horizon for one cutoff, from the training curves: with the
    mean fixed to the last observed value mu, sigma_j = sqrt(mean((y_j - mu)^2)) at horizon j."""
    device = train_curves.device
    length_to_indices = group_tensor_indices_by_valid_length(train_curves, num_last_anchor)

    if not length_to_indices:
        return np.full((num_last_anchor,), np.nan, dtype=np.float64), np.zeros((num_last_anchor,), dtype=np.int64)

    sum_sq_error = torch.zeros(num_last_anchor, dtype=torch.float32, device=device)
    total_points = torch.zeros(num_last_anchor, dtype=torch.int64, device=device)

    total_curves = sum(len(v) for v in length_to_indices.values())
    pbar = tqdm(total=total_curves, desc="Fit sigma (last1)", disable=not verbose)

    for valid_length in tqdm(sorted(length_to_indices.keys()), desc="Groups by length", disable=not verbose):
        idxs = length_to_indices[valid_length]
        cutoff = valid_length - num_last_anchor
        batch_limit = len(idxs) if max_batch_size is None else max_batch_size

        for start in range(0, len(idxs), batch_limit):
            chunk = idxs[start:start + batch_limit]
            y_full = stack_group_curves(train_curves, chunk, valid_length)  # [L, B]
            y_tail = y_full[cutoff:]                                        # [K, B]
            mu_tail = y_full[cutoff - 1:cutoff].expand_as(y_tail)           # [K, B]

            residual = y_tail - mu_tail
            sum_sq_error += torch.sum(residual ** 2, dim=1)
            total_points += residual.shape[1]
            pbar.update(len(chunk))

    pbar.close()

    if int(total_points.sum().item()) == 0:
        return np.full((num_last_anchor,), np.nan, dtype=np.float64), np.zeros((num_last_anchor,), dtype=np.int64)

    sigma = torch.sqrt(
        torch.clamp(sum_sq_error / torch.clamp(total_points.to(torch.float32), min=1.0), min=1e-12)
    )
    return sigma.detach().cpu().numpy().astype(np.float64), total_points.detach().cpu().numpy().astype(np.int64)


@torch.no_grad()
def eval_last1_binned_truncnorm(
    test_curves: torch.Tensor,
    num_last_anchor: int,
    sigma,
    criterion,
    num_quantile_levels: int = 15,
    max_batch_size=None,
    verbose=True,
    prob_eps: float = 1e-12,
):
    """Evaluate last1 at one cutoff: Normal(last observed value, sigma_j) at horizon j,
    truncated to [SCORE_MIN, SCORE_MAX] and discretized into the bins of `criterion`, scored
    with the metrics of Appendix F.1."""
    device = test_curves.device
    criterion = criterion.to(device)
    sigma_t = torch.as_tensor(sigma, dtype=torch.float32, device=device).flatten()
    if sigma_t.numel() == 1:
        sigma_t = sigma_t.expand(num_last_anchor)
    if sigma_t.numel() != num_last_anchor:
        raise ValueError(
            f"sigma must have length {num_last_anchor} for this cutoff, got {sigma_t.numel()}"
        )
    sigma_t = torch.clamp(sigma_t, min=1e-6).view(num_last_anchor, 1)
    conf_levels = (
        torch.arange(1, num_quantile_levels + 1, device=device, dtype=torch.float32)
        / float(num_quantile_levels + 1)
    )

    anchor_sizes = torch.ceil(
        16 * 2 ** (torch.arange(137, dtype=torch.float32, device=device) / 8)
    )  # [137]

    rmsle_list, mse_list, nll_list, mae_list, mase_list, mae_x_list = [], [], [], [], [], []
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
        )

    total_curves = sum(len(v) for v in length_to_indices.values())
    pbar = tqdm(total=total_curves, desc="Eval last1 truncnorm bins", disable=not verbose)

    for valid_length in tqdm(sorted(length_to_indices.keys()), desc="Groups by length", disable=not verbose):
        idxs = length_to_indices[valid_length]
        cutoff = valid_length - num_last_anchor
        batch_limit = len(idxs) if max_batch_size is None else max_batch_size

        # training-set sizes of the held-out anchors
        tail_anchor_sizes = anchor_sizes[cutoff:valid_length].unsqueeze(1)  # [K,1]

        for start in range(0, len(idxs), batch_limit):
            chunk = idxs[start:start + batch_limit]
            y_full = stack_group_curves(test_curves, chunk, valid_length)   # [L, B]
            y_tail = y_full[cutoff:]                                         # [K, B]
            mu_tail = y_full[cutoff - 1:cutoff].expand_as(y_tail)            # [K, B]

            y_tail_clamped = torch.clamp(y_tail, min=SCORE_MIN, max=SCORE_MAX)
            logits = truncated_gaussian_bar_logits(
                mu_tail,
                sigma_t,
                criterion,
                prob_eps=prob_eps,
            )  # [K, B, num_bars]
            pred_median = criterion.icdf(logits, 0.5)
            if pred_median.ndim == 3:
                pred_median = pred_median.squeeze(-1)
            pred_median = torch.clamp(pred_median, min=SCORE_MIN, max=SCORE_MAX)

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

            nll = criterion(logits, y_tail_clamped)                          # [K, B]
            quantile_chunks = []
            for level in conf_levels:
                quantile = criterion.icdf(logits, float(level.item()))
                if quantile.ndim == 3:
                    quantile = quantile.squeeze(-1)
                quantile_chunks.append(torch.clamp(quantile, min=SCORE_MIN, max=SCORE_MAX))
            quantiles = torch.stack(quantile_chunks, dim=-1)                 # [K, B, M]
            y_tail_expanded = y_tail_clamped.unsqueeze(-1)                   # [K, B, 1]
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
            nll_list.extend(nll.detach().reshape(-1).cpu().tolist())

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
    )
