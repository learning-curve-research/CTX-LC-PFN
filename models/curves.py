"""Parametric learning-curve models: definitions and least-squares fits (numpy / scipy).

Three models are used in the paper:

* `mmf4`         y = (a b + c x^d) / (b + x^d), the parametric extrapolation baseline
                 (Section 5.1, Appendix A.3) and one of the LOC surrogates (Section 6);
* `pow_law_loc`  y = a x^b + c, the power law of the original LOC (Section 6.1);
* `last1`        the last observed value, repeated.

`x` is the training-set size of an anchor, `y` the performance. The last two functions are the
tensor versions of the curve grouping, for last1 and Chronos-2.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import scipy.optimize
import torch


# Training-set sizes of the LCDB 1.1 anchor grid, ceil(16 * 2^(k/8)).
ANCHOR_LIST = np.ceil(16 * 2 ** (np.arange(137, dtype=np.float64) / 8.0)).astype(np.float64)
SCORE_MIN = 1e-8
SCORE_MAX = 1.0


def get_num_par(model_id: str) -> int:
    if model_id == "last1":
        return 1
    if model_id == "pow_law_loc":
        return 3
    if model_id == "mmf4":
        return 4
    raise ValueError(f"Unknown model_id: {model_id!r}")


def get_fun_from_beta(model_id: str, beta: np.ndarray):
    """Return f(x) callable for a fitted parametric curve."""
    n = get_num_par(model_id)
    if beta.shape[0] != n:
        raise ValueError(f"beta size mismatch for {model_id}: expected {n}, got {beta.shape[0]}")

    if model_id == "last1":
        a = beta[0]
        return lambda x: np.full_like(np.asarray(x, dtype=np.float64), a, dtype=np.float64)
    if model_id == "pow_law_loc":
        a, b, c = beta[0], beta[1], beta[2]
        return lambda x: a * (x ** b) + c
    a, b, c, d = beta[0], beta[1], beta[2], beta[3]
    return lambda x: (a * b + c * (x ** d)) / (b + (x ** d))


def fit_model(
    sizes,
    scores,
    sizes_extrapolation,
    model_id: str,
    rep: int = 5,
    rng=None,
):
    """Fit a parametric curve to the observed points (`sizes`, `scores`).

    `mmf4` follows LCDB 1.0 (Appendix A.3): Levenberg-Marquardt least squares from `rep` random
    initializations drawn from U[0, 1]^4, keeping the fit with the lowest training error. An
    initialization or a fit is rejected if it is not finite on the observed and the
    extrapolation sizes.

    `pow_law_loc` follows the LOC setup of Mahmood et al.: trust-region least squares from the
    fixed initialization [1, 0, 0] with bounds [0, 100], [0, 0.999], [-10, 10].

    Returns (beta, fun, fails_init, fails_fit, success), with (None, None, ..., False) when
    fitting fails.
    """
    sizes = np.asarray(sizes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)

    valid = np.isfinite(scores)
    sizes = sizes[valid]
    scores = scores[valid]

    num_par = get_num_par(model_id)
    if model_id == "last1":
        beta = np.array([float(scores[-1])], dtype=np.float64)
        return beta, get_fun_from_beta(model_id, beta), 0, 0, True

    if sizes.shape[0] < max(num_par, 2):
        return None, None, 0, 0, False

    if rng is None:
        rng = np.random.RandomState()

    sizes_extrapolation = np.asarray(sizes_extrapolation, dtype=np.float64)

    def objective(beta):
        return get_fun_from_beta(model_id, beta)(sizes) - scores

    if model_id == "pow_law_loc":
        init = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        lower = np.array([0.0, 0.0, -10.0], dtype=np.float64)
        upper = np.array([100.0, 0.999, 10.0], dtype=np.float64)
        try:
            beta = scipy.optimize.least_squares(
                objective,
                init,
                method="trf",
                bounds=(lower, upper),
            ).x
            fun = get_fun_from_beta(model_id, beta)
            sizes_all = np.concatenate([sizes, sizes_extrapolation])
            hat_all = fun(sizes_all)
            fit_error = np.mean(objective(beta) ** 2)
            if np.isfinite(hat_all).all() and np.isfinite(fit_error):
                return beta, fun, 0, 0, True
            return None, None, 0, 1, False
        except Exception:
            return None, None, 0, 1, False

    beta_list = []
    trn_error = []
    fails_fit = 0
    fails_init = 0

    for _ in range(rep):
        init = None
        while init is None:
            if fails_init > 100 or fails_fit > 20:
                return None, None, fails_init, fails_fit, False

            candidate = rng.rand(num_par)
            try:
                fun_init = get_fun_from_beta(model_id, candidate)
                sizes_all = np.concatenate([sizes, sizes_extrapolation])
                hat_all = fun_init(sizes_all)
                trn_error_init = np.mean(objective(candidate) ** 2)
                if np.isfinite(hat_all).all() and np.isfinite(trn_error_init):
                    init = candidate
                else:
                    fails_init += 1
            except Exception:
                fails_init += 1

        try:
            beta = scipy.optimize.least_squares(objective, init, method="lm").x
            fun = get_fun_from_beta(model_id, beta)
            extrap = fun(sizes_extrapolation)
            fit_error = np.mean(objective(beta) ** 2)
            if np.isfinite(extrap).all() and np.isfinite(fit_error):
                beta_list.append(beta)
                trn_error.append(fit_error)
            else:
                fails_fit += 1
        except Exception:
            fails_fit += 1

    if not beta_list:
        return None, None, fails_init, fails_fit, False

    best_i = int(np.argmin(np.asarray(trn_error)))
    best_beta = beta_list[best_i]
    return best_beta, get_fun_from_beta(model_id, best_beta), fails_init, fails_fit, True


def sanitize_tail_prediction(pred):
    pred = np.asarray(pred, dtype=np.float64)
    if not np.isfinite(pred).all():
        return None
    return np.clip(pred, SCORE_MIN, SCORE_MAX)


def fit_tail_prediction(
    y: np.ndarray,
    x_prefix: np.ndarray,
    x_tail: np.ndarray,
    model_id: str,
    rep: int,
    rng,
):
    """Fit the model on the observed prefix and predict the tail.

    Returns (prediction or None, fails_init, fails_fit, success); the prediction is None when
    the prefix is too short for the model or the fit fails.
    """
    cutoff = x_prefix.shape[0]
    y_prefix = y[:cutoff]

    if cutoff < max(get_num_par(model_id), 2):
        return None, 0, 0, False

    beta, fun, fails_init, fails_fit, ok = fit_model(x_prefix, y_prefix, x_tail, model_id, rep=rep, rng=rng)
    if ok and fun is not None:
        pred = sanitize_tail_prediction(fun(x_tail))
        if pred is not None:
            return pred, fails_init, fails_fit, True
    return None, fails_init, fails_fit, False


def group_indices_by_valid_length(curves: np.ndarray, num_last_anchor: int):
    length_to_indices = defaultdict(list)
    for i in range(curves.shape[0]):
        valid_length = int(np.isfinite(curves[i]).sum())
        if valid_length > num_last_anchor:
            length_to_indices[valid_length].append(i)
    return length_to_indices


def extract_valid_curve(curves: np.ndarray, curve_idx: int, valid_length: int):
    curve = curves[curve_idx]
    y = curve[np.isfinite(curve)].astype(np.float64, copy=False)
    if y.shape[0] != valid_length:
        y = y[:valid_length]
    return y


def extract_valid_anchor_indices(curves: np.ndarray, curve_idx: int, valid_length: int):
    """0-based real anchor columns of a curve's observed points (companion to
    ``extract_valid_curve``, which compacts the same points' values).

    Not ``arange(valid_length)``: curves with a leading NaN or a mid-curve hole put the
    p-th observed point at a column > p-1. Same convention as ``real_anchors`` in
    ``models/metric.py``, one origin lower (``ANCHOR_LIST`` is 0-indexed).
    """
    row = np.asarray(curves[curve_idx])
    idx = np.flatnonzero(np.isfinite(row))
    if idx.shape[0] != valid_length:
        idx = idx[:valid_length]
    return idx


def get_anchor_slices(anchor_indices, num_last_anchor: int):
    """(prefix, tail) training-set sizes for one curve's observed anchors.

    Takes the curve's real anchor columns (``extract_valid_anchor_indices``), not a length:
    the fits extrapolate in training-set-size units, so mislabelled anchors bias the exponent.
    """
    anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
    if anchor_indices.ndim != 1:
        raise ValueError(f"anchor_indices must be 1D, got shape {anchor_indices.shape}")
    valid_length = anchor_indices.shape[0]
    if valid_length and int(anchor_indices[-1]) >= ANCHOR_LIST.shape[0]:
        raise ValueError(
            f"anchor index {int(anchor_indices[-1])} exceeds anchor list length="
            f"{ANCHOR_LIST.shape[0]}"
        )
    sizes = ANCHOR_LIST[anchor_indices]
    cutoff = valid_length - num_last_anchor
    return sizes[:cutoff], sizes[cutoff:]


def get_batch_limit(num_items: int, max_batch_size):
    if max_batch_size is None:
        return num_items
    max_batch_size = int(max_batch_size)
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
    return max_batch_size


def make_rng(fit_seed: int, curve_idx: int):
    seed = (int(fit_seed) + int(curve_idx)) % (2 ** 32 - 1)
    return np.random.RandomState(seed)


def group_tensor_indices_by_valid_length(curves: torch.Tensor, num_last_anchor: int):
    """group_indices_by_valid_length for a tensor: anchors that are not NaN count as observed."""
    length_to_indices = defaultdict(list)
    for i in range(curves.shape[0]):
        valid_length = int((~torch.isnan(curves[i])).sum().item())
        if valid_length > num_last_anchor:
            length_to_indices[valid_length].append(i)
    return length_to_indices


def stack_group_curves(curves: torch.Tensor, curve_indices, valid_length: int):
    """The finite values of the given curves, stacked to [valid_length, B]."""
    stacked = []
    for i in curve_indices:
        curve = curves[i]
        curve = curve[~torch.isnan(curve)].float()
        if curve.numel() != valid_length:
            curve = curve[:valid_length]
        stacked.append(curve)
    return torch.stack(stacked, dim=1)  # [L, B]
