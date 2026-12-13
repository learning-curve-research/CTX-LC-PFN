"""Learn-Optimize-Collect (LOC) for cost-aware data collection (paper Sec. 3.2, Algorithm 1).

Notation of the paper: x_1 < ... < x_N are the training set sizes (anchors), V* is the target
performance, the data requirement x* is the smallest anchor at which the curve reaches V*, and
F(x) = Pr(x* <= x | observed prefix) is the requirement CDF estimated in the Learn step.

  * the Optimize step: the expected-cost objective of Eq. 1 and its projected-gradient solver
    (`optimize_continuous_loc_increments`), fed either a Gaussian-KDE-smoothed CDF of requirement
    samples (KDE-GD) or a closed-form CDF on the anchor grid (GD; App. D);
  * one rollout of Algorithm 1 with any surrogate (`run_loc_rollout`);
  * the surrogates of the Learn step: bootstrapped parametric fits (`BootstrapSurrogate`) and a
    PFN (`PFNSurrogate`);
  * reading the LOC curves and building the target sweep.
experiments/eval_loc.py runs it on the curves of one split.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from models.curves import fit_model, get_fun_from_beta, get_num_par
from models.runs import LEARNER_MODELS, TRAININFO_MODELS
from models.train import _read_error_rate_split
from dataset.lcdb11.meta_feature import resolve_lcdb11_learner_ids, resolve_lcdb11_learner_names


@dataclass(frozen=True)
class ParametricFit:
    model_id: str
    coeffs: tuple[float, ...]


@dataclass(frozen=True)
class ContinuousLocDecision:
    """Result of one Optimize step: the planned sizes of the remaining rounds."""

    chosen_total_size: float
    first_increment: float
    increments: np.ndarray
    objective: float
    estimated_success_probability: float
    iterations: int
    converged: bool
    bandwidth: float
    finite_sample_count: int


def build_anchor_list(num_anchors: int = 137) -> np.ndarray:
    return np.ceil(
        16 * 2 ** (np.arange(num_anchors, dtype=np.float64) / 8.0)
    ).astype(np.int64)


def compute_required_total_size(
    prefix_values: np.ndarray,
    future_values: np.ndarray,
    target_value: float,
    current_anchor_size: int,
    future_anchor_sizes: np.ndarray,
) -> float:
    """Oracle data requirement x*: the first anchor at which the curve reaches the target
    (the current size if the observed prefix already does; inf if the curve never does)."""
    if np.max(np.asarray(prefix_values, dtype=np.float64)) >= target_value:
        return float(current_anchor_size)

    future_curve = np.asarray(future_values, dtype=np.float64)
    if future_curve.size == 0:
        return float("inf")

    hit = np.flatnonzero(future_curve >= target_value)
    if hit.size == 0:
        return float("inf")
    return float(future_anchor_sizes[int(hit[0])])


def evaluate_parametric_fit(fit: ParametricFit, anchor_sizes: np.ndarray) -> np.ndarray:
    fun = get_fun_from_beta(fit.model_id, np.asarray(fit.coeffs, dtype=np.float64))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return fun(anchor_sizes)


def _fit_rng_from_generator(rng):
    if rng is None:
        return np.random.RandomState()
    if isinstance(rng, np.random.Generator):
        return np.random.RandomState(int(rng.integers(0, 2**32 - 1)))
    return rng


def fit_parametric_curve(
    anchor_sizes: np.ndarray,
    values: np.ndarray,
    *,
    sizes_extrapolation: np.ndarray | None = None,
    model_id: str = "pow_law_loc",
    rng=None,
) -> ParametricFit:
    """Least-squares fit of one parametric curve model (`pow_law_loc`: y = a x^b + c, the
    surrogate of the original LOC; `mmf4`) to the given points. With too few points for the
    model it falls back to the last value; a failed fit raises ValueError."""
    q = np.asarray(anchor_sizes, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(q) & np.isfinite(y) & (q > 0)
    q = q[mask]
    y = y[mask]
    if q.size == 0:
        raise ValueError("fit_parametric_curve requires at least one finite point.")
    model_id = str(model_id)
    get_num_par(model_id)
    if q.size == 1:
        return ParametricFit(model_id="last1", coeffs=(float(y[0]),))

    order = np.argsort(q)
    q = q[order]
    y = y[order]
    if sizes_extrapolation is None:
        sizes_extrapolation = q
    sizes_extrapolation = np.asarray(sizes_extrapolation, dtype=np.float64)
    sizes_extrapolation = sizes_extrapolation[
        np.isfinite(sizes_extrapolation) & (sizes_extrapolation > 0)
    ]
    if sizes_extrapolation.size == 0:
        sizes_extrapolation = q

    if q.size < max(get_num_par(model_id), 2):
        return ParametricFit(model_id="last1", coeffs=(float(y[-1]),))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coeffs, fun, _, _, ok = fit_model(
            q,
            y,
            sizes_extrapolation,
            model_id,
            rep=1,
            rng=_fit_rng_from_generator(rng),
        )
    if not ok or coeffs is None or fun is None:
        raise ValueError(f"parametric {model_id} fit failed.")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pred = fun(q)
    mse = float(np.mean((pred - y) ** 2))
    if not np.isfinite(mse):
        raise ValueError(f"parametric {model_id} fit produced non-finite training error.")

    return ParametricFit(model_id=model_id, coeffs=tuple(float(v) for v in coeffs))


def estimate_requirement_from_fit(
    fit: ParametricFit,
    *,
    future_anchor_sizes: np.ndarray,
    target_value: float,
) -> float:
    """Invert a fitted curve: the first future anchor at which it reaches the target (inf if none)."""
    future_anchor_sizes = np.asarray(future_anchor_sizes, dtype=np.int64)
    if future_anchor_sizes.size == 0:
        return float("inf")
    pred = evaluate_parametric_fit(fit, future_anchor_sizes)
    hit = np.flatnonzero(pred >= float(target_value))
    if hit.size == 0:
        return float("inf")
    return float(future_anchor_sizes[int(hit[0])])


def bootstrap_requirement_samples(
    *,
    observed_anchor_sizes: np.ndarray,
    observed_values: np.ndarray,
    future_anchor_sizes: np.ndarray,
    target_value: float,
    current_anchor_size: int,
    num_bootstrap: int,
    rng: np.random.Generator,
    model_id: str = "pow_law_loc",
) -> np.ndarray:
    """Learn step of the parametric surrogates (Sec. 3.2, App. D): refit the curve model on
    `num_bootstrap` resamples (with replacement) of the observed prefix and invert each fit to
    a requirement sample. Failed fits are dropped, so fewer samples may be returned."""
    observed_anchor_sizes = np.asarray(observed_anchor_sizes, dtype=np.float64)
    observed_values = np.asarray(observed_values, dtype=np.float64)
    future_anchor_sizes = np.asarray(future_anchor_sizes, dtype=np.int64)

    if observed_anchor_sizes.size != observed_values.size:
        raise ValueError(
            "Observed anchor sizes and values must have the same length, got "
            f"{observed_anchor_sizes.size} and {observed_values.size}."
        )
    if num_bootstrap <= 0:
        raise ValueError(f"num_bootstrap must be positive, got {num_bootstrap}.")

    if observed_values.size > 0 and float(np.max(observed_values)) >= float(target_value):
        return np.full(int(num_bootstrap), float(current_anchor_size), dtype=np.float64)

    if future_anchor_sizes.size == 0:
        return np.full(int(num_bootstrap), float("inf"), dtype=np.float64)

    # A failed fit (e.g. overflow in an unbounded 4-parameter model) is dropped, not replaced
    # by a placeholder that would inject a requirement the model never produced. The KDE
    # bandwidth selection and the optimizer handle short or empty arrays.
    sample_list: list[float] = []
    num_points = int(observed_anchor_sizes.size)
    for _ in range(int(num_bootstrap)):
        bootstrap_idx = rng.integers(0, num_points, size=num_points, endpoint=False)
        try:
            fit = fit_parametric_curve(
                observed_anchor_sizes[bootstrap_idx],
                observed_values[bootstrap_idx],
                sizes_extrapolation=future_anchor_sizes,
                model_id=model_id,
                rng=rng,
            )
        except ValueError:
            continue
        sample_list.append(
            estimate_requirement_from_fit(
                fit,
                future_anchor_sizes=future_anchor_sizes,
                target_value=target_value,
            )
        )
    return np.asarray(sample_list, dtype=np.float64)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return ndtr(np.asarray(x, dtype=np.float64))


def select_gaussian_kde_bandwidth(
    samples: np.ndarray,
    bandwidth_grid: np.ndarray,
) -> float:
    """Gaussian-KDE bandwidth for the requirement samples: the grid value with the highest
    leave-one-out log-likelihood. Infinite samples (target never reached) are mass at infinity
    for the CDF/PDF routines, so only the finite ones inform the kernel width."""
    finite = np.asarray(samples, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    grid = np.asarray(bandwidth_grid, dtype=np.float64)
    grid = grid[np.isfinite(grid) & (grid > 0)]
    if grid.size == 0:
        raise ValueError("bandwidth_grid must contain at least one positive finite value.")
    if finite.size <= 1:
        return float(grid[0])

    best_bandwidth = float(grid[0])
    best_score = -float("inf")
    diff = finite[:, None] - finite[None, :]
    n = float(finite.size)
    normalizer = math.sqrt(2.0 * math.pi)
    for bandwidth in grid:
        bw = float(bandwidth)
        z = diff / bw
        kernel = np.exp(-0.5 * z * z) / (normalizer * bw)
        np.fill_diagonal(kernel, 0.0)
        density = np.sum(kernel, axis=1) / (n - 1.0)
        score = float(np.mean(np.log(np.maximum(density, 1e-300))))
        if score > best_score:
            best_score = score
            best_bandwidth = bw
    return best_bandwidth


def smooth_requirement_cdf_pdf(
    q_values: np.ndarray | float,
    requirement_samples: np.ndarray,
    bandwidth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """KDE-smoothed requirement CDF and its density at `q_values` (KDE-GD, App. D): one
    Gaussian kernel per requirement sample, which makes the step-function CDF of the samples
    differentiable. Non-finite samples contribute no CDF mass at finite sizes.
    """
    q_arr = np.asarray(q_values, dtype=np.float64)
    out_shape = q_arr.shape
    q_flat = q_arr.reshape(-1)
    samples = np.asarray(requirement_samples, dtype=np.float64)
    sample_count = int(samples.size)
    finite = samples[np.isfinite(samples)]
    if sample_count == 0 or finite.size == 0:
        zeros = np.zeros(out_shape, dtype=np.float64)
        return zeros, zeros

    bw = float(max(bandwidth, 1e-12))
    z = (q_flat[:, None] - finite[None, :]) / bw
    cdf_kernel = _normal_cdf(z)
    pdf_kernel = np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * bw)
    cdf = np.sum(cdf_kernel, axis=1) / float(sample_count)
    pdf = np.sum(pdf_kernel, axis=1) / float(sample_count)
    return cdf.reshape(out_shape), pdf.reshape(out_shape)


def build_interpolated_requirement_cdf(
    support_sizes: np.ndarray,
    hit_pmf: np.ndarray,
    lower_size: float,
):
    """Piecewise-linear CDF/PDF of a requirement distribution given on the anchor grid.

    The PFN surrogates' counterpart of smooth_requirement_cdf_pdf (GD; Sec. 4.3, App. D):
    hit_pmf[t] = Pr(x* = support_sizes[t]) is a closed-form function of the PFN's per-anchor
    probabilities, and the CDF is linearly interpolated between lower_size (where it is 0:
    the observed prefix missed the target) and each support anchor, which makes it
    differentiable without sampling or a bandwidth. Mass outside the finite support
    (Pr(x* = inf) = 1 - sum(hit_pmf)) never enters the CDF, as for non-finite samples in the
    KDE routine. Returns a callable (q_values) -> (cdf, pdf) with the interface of
    smooth_requirement_cdf_pdf.
    """
    support = np.asarray(support_sizes, dtype=np.float64).reshape(-1)
    pmf = np.asarray(hit_pmf, dtype=np.float64).reshape(-1)
    if support.shape != pmf.shape:
        raise ValueError(
            f"support_sizes and hit_pmf must match, got {support.shape} vs {pmf.shape}."
        )
    knots = np.concatenate([[float(lower_size)], support])
    if np.any(np.diff(knots) <= 0):
        raise ValueError("lower_size followed by support_sizes must be strictly increasing.")
    cdf_knots = np.concatenate([[0.0], np.cumsum(np.clip(pmf, 0.0, 1.0))])
    cdf_knots = np.minimum(cdf_knots, 1.0)
    slopes = np.diff(cdf_knots) / np.diff(knots)

    def cdf_pdf_fn(q_values):
        q_arr = np.asarray(q_values, dtype=np.float64)
        out_shape = q_arr.shape
        q_flat = q_arr.reshape(-1)
        cdf = np.interp(q_flat, knots, cdf_knots)
        segment = np.searchsorted(knots, q_flat, side="right") - 1
        inside = (segment >= 0) & (segment < slopes.size)
        pdf = np.zeros_like(q_flat)
        pdf[inside] = slopes[segment[inside]]
        return cdf.reshape(out_shape), pdf.reshape(out_shape)

    return cdf_pdf_fn


def interpolated_requirement_quantiles(
    support_sizes: np.ndarray,
    hit_pmf: np.ndarray,
    lower_size: float,
    quantile_levels: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95),
) -> list[float]:
    """Quantiles of the interpolated requirement CDF, conditional on the target being reached.

    The warm starts of optimize_continuous_loc_increments for a closed-form CDF (the
    counterpart of the sample quantiles used with KDE). Returns [] when no finite mass exists.
    """
    support = np.asarray(support_sizes, dtype=np.float64).reshape(-1)
    pmf = np.clip(np.asarray(hit_pmf, dtype=np.float64).reshape(-1), 0.0, 1.0)
    total = float(np.sum(pmf))
    if total <= 0.0 or support.size == 0:
        return []
    knots = np.concatenate([[float(lower_size)], support])
    cdf_knots = np.concatenate([[0.0], np.cumsum(pmf)])
    targets = np.asarray(quantile_levels, dtype=np.float64) * total
    return [float(v) for v in np.interp(targets, cdf_knots, knots)]


def continuous_loc_objective_and_gradient(
    increments: np.ndarray,
    *,
    current_total_size: float,
    requirement_samples: np.ndarray | None,
    cost_per_sample: float,
    failure_penalty: float,
    bandwidth: float,
    cdf_pdf_fn=None,
) -> tuple[float, np.ndarray]:
    """Expected-cost objective of Eq. 1 and its gradient in the per-round increments
    d_t = x_{n_t} - x_{n_{t-1}} (sizes relaxed to continuous values):

        sum_t c * d_t * (1 - F(x_{n_{t-1}}))  +  P * (1 - F(x_{n_T})).

    F is the KDE-smoothed CDF of `requirement_samples` (bandwidth `bandwidth`) or, when
    `cdf_pdf_fn` is given, that callable (q_values) -> (cdf, pdf), e.g. the PFN's closed-form
    CDF; requirement_samples and bandwidth are then ignored.
    """
    def _cdf_pdf(q_values):
        if cdf_pdf_fn is not None:
            return cdf_pdf_fn(q_values)
        return smooth_requirement_cdf_pdf(q_values, requirement_samples, bandwidth)

    d = np.maximum(np.asarray(increments, dtype=np.float64), 0.0)
    horizon = int(d.size)
    if horizon == 0:
        cdf, _ = _cdf_pdf(np.asarray([current_total_size], dtype=np.float64))
        objective = float(failure_penalty) * (1.0 - float(cdf[0]))
        return objective, np.zeros(0, dtype=np.float64)

    prefix_before = np.empty(horizon, dtype=np.float64)
    running = float(current_total_size)
    for idx in range(horizon):
        prefix_before[idx] = running
        running += float(d[idx])
    final_total = running

    cdf_before, pdf_before = _cdf_pdf(prefix_before)
    cdf_final, pdf_final = _cdf_pdf(np.asarray([final_total], dtype=np.float64))
    survival_before = 1.0 - cdf_before
    survival_final = 1.0 - float(cdf_final[0])

    objective = float(cost_per_sample) * float(np.dot(d, survival_before))
    objective += float(failure_penalty) * survival_final

    grad = np.empty(horizon, dtype=np.float64)
    final_pdf = float(pdf_final[0])
    for j in range(horizon):
        value = float(cost_per_sample) * float(survival_before[j])
        if j + 1 < horizon:
            value -= float(cost_per_sample) * float(
                np.dot(d[j + 1 :], pdf_before[j + 1 :])
            )
        value -= float(failure_penalty) * final_pdf
        grad[j] = value
    return float(objective), grad


def project_nonnegative_l1_ball(values: np.ndarray, radius: float) -> np.ndarray:
    """Euclidean projection onto {x >= 0, sum(x) <= radius}."""
    v = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    r = float(radius)
    if r < 0:
        raise ValueError(f"Projection radius must be non-negative, got {radius}.")
    if v.sum() <= r:
        return v
    if r == 0:
        return np.zeros_like(v)

    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho_candidates = np.flatnonzero(u * (np.arange(1, u.size + 1)) > (cssv - r))
    if rho_candidates.size == 0:
        return np.zeros_like(v)
    rho = int(rho_candidates[-1])
    theta = (cssv[rho] - r) / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def optimize_continuous_loc_increments(
    *,
    requirement_samples: np.ndarray | None,
    current_total_size: float,
    rounds_remaining: int,
    cost_per_sample: float,
    failure_penalty: float,
    max_total_size: float,
    max_iter: int,
    learning_rates: tuple[float, ...] | list[float] | np.ndarray,
    optimizer_methods: tuple[str, ...] | list[str],
    tolerance: float,
    bandwidth_grid: np.ndarray | None = None,
    cdf_pdf_fn=None,
    init_totals: list[float] | tuple[float, ...] | np.ndarray | None = None,
    finite_support_count: int | None = None,
) -> ContinuousLocDecision:
    """Optimize step of Algorithm 1: minimize Eq. 1 over the remaining rounds' increments by
    projected gradient descent, the solver shared by every surrogate.

    The variables are the increments of the remaining rounds, scaled as d = budget * u with
    budget = max_total_size - current_total_size, which keeps the step size stable across
    data-count scales; the projection enforces d >= 0 and a final size <= max_total_size.
    Every combination of warm start, optimizer method and learning rate is run with a
    backtracking step, and the best objective is kept.

    Two sources of the requirement CDF F:
      * KDE-GD: `requirement_samples` smoothed by a Gaussian KDE whose bandwidth is chosen from
        `bandwidth_grid`; warm starts are quantiles of the finite samples.
      * GD: `cdf_pdf_fn`, a closed-form callable (q_values) -> (cdf, pdf); samples and
        bandwidth are unused (bandwidth is reported as NaN), warm starts come from
        `init_totals` (absolute sizes), and `finite_support_count` fills finite_sample_count.
    """
    horizon = int(rounds_remaining)
    if horizon < 1:
        raise ValueError(f"rounds_remaining must be >= 1, got {rounds_remaining}.")

    if cdf_pdf_fn is None:
        if requirement_samples is None:
            raise ValueError("requirement_samples is required when cdf_pdf_fn is None.")
        if bandwidth_grid is None:
            raise ValueError("bandwidth_grid is required when cdf_pdf_fn is None.")
        samples = np.asarray(requirement_samples, dtype=np.float64)
        finite = samples[np.isfinite(samples)]
        bw = select_gaussian_kde_bandwidth(samples, bandwidth_grid)
    else:
        samples = None
        finite = np.zeros(0, dtype=np.float64)
        bw = float("nan")

    def _cdf_pdf(q_values):
        if cdf_pdf_fn is not None:
            return cdf_pdf_fn(q_values)
        return smooth_requirement_cdf_pdf(q_values, samples, bw)
    rates = [float(rate) for rate in learning_rates]
    rates = [rate for rate in rates if np.isfinite(rate) and rate > 0]
    if not rates:
        raise ValueError("learning_rates must contain at least one positive finite value.")
    methods = tuple(optimizer_methods)
    valid_methods = {"projected_gd", "momentum", "adam"}
    unknown_methods = sorted(set(methods) - valid_methods)
    if unknown_methods:
        raise ValueError(f"Unsupported optimizer method(s): {unknown_methods}.")

    current = float(current_total_size)
    max_total = max(current, float(max_total_size))
    budget = max(0.0, max_total - current)

    if budget <= 0.0:
        cdf, _ = _cdf_pdf(np.asarray([current], dtype=np.float64))
        return ContinuousLocDecision(
            chosen_total_size=current,
            first_increment=0.0,
            increments=np.zeros(horizon, dtype=np.float64),
            objective=float(failure_penalty) * (1.0 - float(cdf[0])),
            estimated_success_probability=float(cdf[0]),
            iterations=0,
            converged=True,
            bandwidth=bw,
            finite_sample_count=int(
                finite.size if finite_support_count is None else finite_support_count
            ),
        )

    initializations: list[np.ndarray] = [np.zeros(horizon, dtype=np.float64)]
    warm_start_totals: list[float] = []
    if finite.size:
        warm_start_totals.extend(float(np.quantile(finite, q)) for q in (0.5, 0.75, 0.9, 0.95))
    if init_totals is not None:
        warm_start_totals.extend(float(t) for t in init_totals)
    for warm_total in warm_start_totals:
        total = min(max_total, max(current, warm_total))
        inc_total = max(0.0, total - current)
        one_shot = np.zeros(horizon, dtype=np.float64)
        one_shot[0] = inc_total / budget
        initializations.append(one_shot)
        initializations.append(np.full(horizon, inc_total / budget / horizon))
    initializations.append(np.full(horizon, 1.0 / horizon))

    best_u = None
    best_objective = float("inf")
    best_iterations = 0
    best_converged = False

    def eval_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        increments = budget * u
        obj, grad_d = continuous_loc_objective_and_gradient(
            increments,
            current_total_size=current,
            requirement_samples=samples,
            cost_per_sample=cost_per_sample,
            failure_penalty=failure_penalty,
            bandwidth=bw,
            cdf_pdf_fn=cdf_pdf_fn,
        )
        return obj, grad_d * budget

    for init in initializations:
        for method in methods:
            for base_rate in rates:
                u = project_nonnegative_l1_ball(init, 1.0)
                step = float(base_rate)
                obj, grad = eval_u(u)
                velocity = np.zeros_like(u)
                adam_m = np.zeros_like(u)
                adam_v = np.zeros_like(u)
                converged = False
                iteration = 0
                for iteration in range(1, int(max_iter) + 1):
                    grad_norm = float(np.linalg.norm(grad))
                    if grad_norm <= tolerance:
                        converged = True
                        break

                    if method == "momentum":
                        velocity = 0.9 * velocity + grad
                        direction = velocity
                    elif method == "adam":
                        adam_m = 0.9 * adam_m + 0.1 * grad
                        adam_v = 0.999 * adam_v + 0.001 * (grad * grad)
                        m_hat = adam_m / (1.0 - 0.9 ** iteration)
                        v_hat = adam_v / (1.0 - 0.999 ** iteration)
                        direction = m_hat / (np.sqrt(v_hat) + 1e-8)
                    else:
                        direction = grad

                    accepted = False
                    trial_step = step
                    for _ in range(20):
                        candidate = project_nonnegative_l1_ball(
                            u - trial_step * direction,
                            1.0,
                        )
                        movement = float(np.linalg.norm(candidate - u))
                        cand_obj, cand_grad = eval_u(candidate)
                        if cand_obj <= obj + 1e-10:
                            u = candidate
                            obj = cand_obj
                            grad = cand_grad
                            step = min(trial_step * 1.05, 1.0)
                            accepted = True
                            if movement <= tolerance:
                                converged = True
                            break
                        trial_step *= 0.5
                    if not accepted:
                        converged = grad_norm <= 1e-5
                        break

                    if converged:
                        break

                if obj < best_objective:
                    best_objective = float(obj)
                    best_u = u.copy()
                    best_iterations = int(iteration)
                    best_converged = bool(converged)

    if best_u is None:
        best_u = np.zeros(horizon, dtype=np.float64)
        best_objective, _ = eval_u(best_u)
        best_iterations = 0
        best_converged = False

    increments = budget * best_u
    chosen_total = current + float(increments[0])
    cdf, _ = _cdf_pdf(np.asarray([chosen_total], dtype=np.float64))
    return ContinuousLocDecision(
        chosen_total_size=float(chosen_total),
        first_increment=float(increments[0]),
        increments=increments.astype(np.float64, copy=False),
        objective=float(best_objective),
        estimated_success_probability=float(cdf[0]),
        iterations=int(best_iterations),
        converged=bool(best_converged),
        bandwidth=float(bw),
        finite_sample_count=int(
            finite.size if finite_support_count is None else finite_support_count
        ),
    )


def round_total_size_to_anchor(
    requested_total_size: float,
    anchor_sizes: np.ndarray,
    current_cutoff: int,
    valid_length: int,
) -> tuple[int, float]:
    """Round a continuous collection size up to the next anchor (end of the Optimize step)."""
    anchors = np.asarray(anchor_sizes, dtype=np.int64)
    if not (1 <= current_cutoff <= valid_length <= anchors.size):
        raise ValueError(
            "Expected 1 <= current_cutoff <= valid_length <= len(anchor_sizes), got "
            f"{current_cutoff}, {valid_length}, {anchors.size}."
        )
    current_pos = int(current_cutoff) - 1
    current_anchor = float(anchors[current_pos])
    requested = float(requested_total_size)
    if requested <= current_anchor:
        return int(current_cutoff), current_anchor

    future = anchors[current_pos:valid_length]
    rel = np.flatnonzero(future >= requested)
    if rel.size == 0:
        return int(valid_length), float(anchors[valid_length - 1])
    new_pos = current_pos + int(rel[0])
    return int(new_pos + 1), float(anchors[new_pos])


def run_loc_rollout(
    *,
    curve: np.ndarray,
    anchor_sizes: np.ndarray,
    initial_cutoff: int,
    target_value: float,
    num_rounds: int,
    learn,
    cost_per_sample: float,
    failure_penalty: float,
    gradient: dict,
) -> dict:
    """Algorithm 1 on one curve, with any surrogate.

    Starting from the first `initial_cutoff` anchors, each round forms the requirement CDF with
    `learn` (Learn), plans all remaining rounds by projected gradient descent on Eq. 1 (Optimize),
    and reveals the curve up to the planned size rounded up to the next anchor (Collect). Only
    the current round's decision is executed; the CDF is re-estimated on the extended prefix.
    The rollout stops when the observed curve reaches `target_value` or after `num_rounds`.

    `learn(values, anchors, cutoff, valid_length, current_anchor_size, target_value)` returns
    the arguments of optimize_continuous_loc_increments that describe the CDF (see the
    surrogates below); `gradient` holds the solver settings (max_iter, learning_rates,
    optimizer_methods, tolerance).
    """
    values = np.asarray(curve, dtype=np.float64)
    valid_length = int(np.isfinite(values).sum())
    if valid_length == 0:
        raise ValueError("curve contains no finite values.")
    values = values[:valid_length]
    anchors = np.asarray(anchor_sizes, dtype=np.int64)
    if valid_length > anchors.size:
        raise ValueError(
            f"valid_length={valid_length} exceeds anchor_sizes length={anchors.size}."
        )
    if not (1 <= int(initial_cutoff) < valid_length):
        raise ValueError(
            f"initial_cutoff must be in [1, {valid_length - 1}], got {initial_cutoff}."
        )

    current_cutoff = int(initial_cutoff)
    initial_anchor_size = int(anchors[current_cutoff - 1])
    initial_prefix = values[:current_cutoff]
    initial_prefix_best = float(np.max(initial_prefix))
    oracle_total = compute_required_total_size(
        prefix_values=initial_prefix,
        future_values=values[current_cutoff:],
        target_value=float(target_value),
        current_anchor_size=initial_anchor_size,
        future_anchor_sizes=anchors[current_cutoff:valid_length],
    )

    current_anchor_size = initial_anchor_size
    final_observed_size = float(initial_anchor_size)
    final_observed_best = initial_prefix_best
    pred_total = float("inf")
    rounds_used = 0
    terminated_by_observed_hit = 0
    terminated_by_predicted_unreachable = 0
    decisions: list[ContinuousLocDecision] = []

    if float(initial_prefix_best) >= float(target_value):
        pred_total = float(initial_anchor_size)
        terminated_by_observed_hit = 1
    else:
        for round_idx in range(1, int(num_rounds) + 1):
            if current_cutoff >= valid_length:
                terminated_by_predicted_unreachable = 1
                pred_total = float("inf")
                break

            decision = optimize_continuous_loc_increments(
                **learn(values, anchors, current_cutoff, valid_length, current_anchor_size, float(target_value)),
                current_total_size=float(current_anchor_size),
                rounds_remaining=int(num_rounds) - round_idx + 1,
                cost_per_sample=float(cost_per_sample),
                failure_penalty=float(failure_penalty),
                max_total_size=float(anchors[valid_length - 1]),
                **gradient,
            )
            decisions.append(decision)
            pred_total = float(decision.chosen_total_size)
            rounds_used = int(round_idx)

            new_cutoff, rounded_total = round_total_size_to_anchor(
                pred_total,
                anchors,
                current_cutoff,
                valid_length,
            )
            current_cutoff = new_cutoff
            current_anchor_size = int(rounded_total)
            final_observed_size = float(rounded_total)
            final_observed_best = float(np.max(values[:current_cutoff]))

            if float(final_observed_best) >= float(target_value):
                terminated_by_observed_hit = 1
                break

    oracle_reachable = bool(np.isfinite(oracle_total))
    predicted_reachable = bool(np.isfinite(pred_total))
    policy_success = bool(
        oracle_reachable and float(final_observed_size) >= float(oracle_total)
    )
    return {
        "initial_observed_train_size": float(initial_anchor_size),
        "final_observed_train_size": float(final_observed_size),
        "oracle_required_train_size": float(oracle_total),
        "pred_required_train_size": float(pred_total),
        "oracle_reachable": int(oracle_reachable),
        "predicted_reachable": int(predicted_reachable),
        "policy_success": int(policy_success),
        "initial_prefix_best": float(initial_prefix_best),
        "final_observed_best": float(final_observed_best),
        "rounds_used": int(rounds_used),
        "terminated_by_observed_hit": int(terminated_by_observed_hit),
        "terminated_by_predicted_unreachable": int(
            terminated_by_predicted_unreachable
        ),
        "decisions": decisions,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Defaults, the result-row schema, and reading the LOC curves (dataset/loc_raw).
# ─────────────────────────────────────────────────────────────────────────────
# Bandwidth grid of the Gaussian KDE (in training-set-size units) for KDE-GD.
LCDB11_DEFAULT_KDE_BANDWIDTH_GRID = np.asarray(
    [200, 400, 1_000, 2_000, 4_000], dtype=np.float64
)

LOC_ROLLOUT_ROW_FIELDNAMES_BASE = [
    "policy",
    "domain",
    "task",
    "data_seed",
    "dataset_id",
    "learner_id",
    "learner",
    "model",
    "split_training_1_points",
    "split_training_0_points",
    "n_points",
    "cutoff",
    "current_seen",
    "prefix_best_accuracy",
    "full_best_accuracy",
    "target_v",
    "horizon_t",
    "oracle_reachable",
    "oracle_total",
    "final_observed_total",
    "failure_penalty",
    "kde_bandwidth_grid",
    "pred_total_first_round",
    "first_increment",
    "first_round_success_probability",
    "first_round_objective",
    "first_round_bandwidth",
    "first_round_finite_samples",
    "optimizer_all_converged",
    "optimizer_mean_iterations",
    "data_collected_ratio",
    "additional_collected_ratio_minus_one",
    "policy_success",
    "rounds_used",
    "terminated_by_observed_hit",
    "terminated_by_predicted_unreachable",
    "terminated_by_no_progress",
    "fit_failed",
    # Split of a raw curve (dataset/loc_raw/); empty for a curve file without split columns. final_accuracy is the
    # value at the curve's last anchor.
    "outer_seed",
    "inner_seed",
    "final_accuracy",
]


@dataclass(frozen=True)
class LocalCurveRecord:
    seen: np.ndarray
    acc: np.ndarray
    data_seed: str = ""
    dataset_id: str = ""
    learner_id: str = ""
    learner: str = ""
    outer_seed: str = ""
    inner_seed: str = ""

    @property
    def metadata(self) -> dict[str, str]:
        return {
            "data_seed": self.data_seed,
            "dataset_id": self.dataset_id,
            "learner_id": self.learner_id,
            "learner": self.learner,
            "outer_seed": self.outer_seed,
            "inner_seed": self.inner_seed,
        }

    @property
    def is_single_fold(self) -> bool:
        return self.outer_seed != "" and self.inner_seed != ""

    @property
    def label_suffix(self) -> str:
        parts = []
        if self.data_seed != "":
            parts.append(f"seed={self.data_seed}")
        if self.dataset_id != "":
            parts.append(f"dataset_id={self.dataset_id}")
        if self.learner != "":
            parts.append(f"learner={self.learner}")
        if self.is_single_fold:
            parts.append(f"fold={self.outer_seed}/{self.inner_seed}")
        return "" if not parts else f" [{', '.join(parts)}]"


def validate_local_curve(seen: np.ndarray, acc: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    if seen.size < 5:
        raise ValueError(f"{label} must contain at least 5 points, got {seen.size}.")
    if not np.all(np.isfinite(seen)) or not np.all(np.isfinite(acc)):
        raise ValueError(f"{label} contains non-finite q or accuracy values.")
    if np.any(np.diff(seen) <= 0):
        raise ValueError(f"{label} q values must be strictly increasing.")
    return seen, acc


def normalise_metadata_value(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def normalise_accuracy(value: str) -> float:
    accuracy_raw = float(value)
    return accuracy_raw / 100.0 if accuracy_raw > 1.0 else accuracy_raw


def iter_local_curve_records(path: Path) -> list[LocalCurveRecord]:
    """Read one LOC curve file (long format, one row per (curve, anchor); written by
    dataset/loc_raw/export_loc_curves.py) into one record per curve, sorted by key."""
    if not path.exists():
        raise FileNotFoundError(f"LOC curve CSV not found: {path}")

    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = {"dataset_id", "learner", "q", "accuracy"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        # The raw curve set carries outer_seed / inner_seed columns; they are part of the key.
        groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
        for row in reader:
            key = (
                normalise_metadata_value(row.get("seed")),
                normalise_metadata_value(row.get("dataset_id")),
                normalise_metadata_value(row.get("learner")),
                normalise_metadata_value(row.get("outer_seed")),
                normalise_metadata_value(row.get("inner_seed")),
            )
            groups.setdefault(key, []).append(row)

    records: list[LocalCurveRecord] = []
    for (data_seed, dataset_id, learner, outer_seed, inner_seed), rows in sorted(groups.items()):
        parsed_rows = []
        learner_ids = set()
        for row in rows:
            try:
                q = float(row["q"])
                accuracy = normalise_accuracy(row["accuracy"])
                anchor_idx = float(row.get("anchor_idx", q))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(q) or not np.isfinite(accuracy):
                continue
            parsed_rows.append((anchor_idx, q, accuracy))
            learner_id = normalise_metadata_value(row.get("learner_id"))
            if learner_id != "":
                learner_ids.add(learner_id)

        if not parsed_rows:
            raise ValueError(
                f"{path} group seed={data_seed}, dataset_id={dataset_id}, learner={learner} "
                "has no finite q/accuracy rows."
            )

        parsed_rows.sort(key=lambda item: (item[0], item[1]))
        seen = np.asarray([item[1] for item in parsed_rows], dtype=np.float64)
        acc = np.asarray([item[2] for item in parsed_rows], dtype=np.float64)
        label = f"{path} group seed={data_seed}, dataset_id={dataset_id}, learner={learner}"
        if outer_seed != "" or inner_seed != "":
            label += f", fold={outer_seed}/{inner_seed}"
        seen, acc = validate_local_curve(seen, acc, label)
        records.append(
            LocalCurveRecord(
                seen=seen,
                acc=acc,
                data_seed=data_seed,
                dataset_id=dataset_id,
                learner_id=";".join(sorted(learner_ids)),
                learner=learner,
                outer_seed=outer_seed,
                inner_seed=inner_seed,
            )
        )

    return records


def compute_cutoff_from_fraction(seen_examples: np.ndarray, fraction: float, min_points: int = 4) -> int:
    """Initial cutoff n_0: the anchors up to `fraction` of the curve's largest size (Sec. 6.1
    starts from the 10% observed portion), at least `min_points` and at most all but one."""
    seen = np.asarray(seen_examples, dtype=np.float64)
    cap = float(seen[-1]) * float(fraction)
    candidates = np.flatnonzero(seen <= cap)
    cutoff = int(candidates[-1]) + 1 if candidates.size else int(min_points)
    return max(int(min_points), min(cutoff, int(seen.size) - 1))


def build_v_star_grid(accuracy_values: np.ndarray, cutoff: int, step: float, stride: int) -> np.ndarray:
    """Target sweep of one curve (Sec. 6.1): V* from just above the best observed value up to
    the best value of the full curve, in steps of `step`, so every target is reachable."""
    values = np.asarray(accuracy_values, dtype=np.float64)
    prefix_best = float(np.max(values[:cutoff]))
    full_best = float(np.max(values))
    if full_best - prefix_best < float(step):
        return np.array([], dtype=np.float64)
    grid = np.arange(prefix_best + float(step), full_best + float(step) / 2.0, float(step))
    grid = grid[grid <= full_best + 1e-12]
    return grid[:: int(stride)]


# ─────────────────────────────────────────────────────────────────────────────
# The surrogates of the Learn step. `learner(context)` returns the `learn` function of one
# rollout (see run_loc_rollout); `curve_context(record)` prepares a curve.
# ─────────────────────────────────────────────────────────────────────────────
ROW_FIELDNAMES = LOC_ROLLOUT_ROW_FIELDNAMES_BASE + [
    "seed", "checkpoint_path", "display_model_name", "rollout_elapsed_seconds", "decision_rule",
]


class BootstrapSurrogate:
    """The parametric surrogates of the original LOC (Sec. 3.2): in every round, `num_bootstrap`
    least-squares fits of `model_id` to resamples of the observed prefix give requirement samples,
    whose CDF is smoothed by a Gaussian KDE ("KDE-GD"). The bootstrap random stream starts at
    `bootstrap_seed` and runs through the rollouts in the order they are made."""

    decision_rule = "continuous"
    warmup = False

    def __init__(self, model_id: str, num_bootstrap: int, bootstrap_seed: int,
                 bandwidth_grid: np.ndarray = LCDB11_DEFAULT_KDE_BANDWIDTH_GRID):
        self.model_id, self.num_bootstrap, self.bandwidth_grid = model_id, int(num_bootstrap), bandwidth_grid
        self.bandwidth_label = ";".join(str(float(v)) for v in bandwidth_grid)
        self.loc_rng = np.random.default_rng(int(bootstrap_seed))

    def prepare(self, records) -> None:
        pass

    def curve_context(self, record):
        return None

    def learner(self, context):
        base_rng = np.random.default_rng(int(self.loc_rng.integers(2**31)))

        def learn(values, anchors, cutoff, valid_length, current_anchor_size, target_value):
            samples = bootstrap_requirement_samples(
                observed_anchor_sizes=anchors[:cutoff],
                observed_values=values[:cutoff],
                future_anchor_sizes=anchors[cutoff:valid_length],
                target_value=target_value,
                current_anchor_size=current_anchor_size,
                num_bootstrap=self.num_bootstrap,
                rng=np.random.default_rng(int(base_rng.integers(2 ** 31))),
                model_id=self.model_id,
            )
            return dict(requirement_samples=samples, bandwidth_grid=self.bandwidth_grid)

        return learn


class PFNSurrogate:
    """A PFN surrogate (Sec. 4.3): one forward pass on the observed prefix gives, for every future
    anchor, p_i = Pr(y_i >= V*); the requirement CDF is the upper bound of Eq. 2,
    F(x_j) = 1 - prod_{i<=j} (1 - p_i), linearly interpolated between anchors ("GD"). `model` is
    the --model of the network (Real-LC-PFN, CTX-LC-PFN or original_lcpfn), which decides
    its context; no random numbers are drawn."""

    decision_rule = "analytic_gd"
    bandwidth_label = ""
    warmup = True   # an untimed rollout before the timed ones, to exclude start-up effects

    def __init__(self, model: str, net):
        self.model, self.net = model, net
        self.learner_ids = resolve_lcdb11_learner_ids()
        self.learner_names = resolve_lcdb11_learner_names()
        self.anchor_to_t = {int(a): i for i, a in enumerate(build_anchor_list())}
        self.train_data = None

    def prepare(self, records) -> None:
        """Training performance curves of the curves' datasets, for the z_T token."""
        if self.model in TRAININFO_MODELS:
            self.train_data = load_train_curves_for_dataset_ids(
                PROJECT_ROOT / "dataset" / "lcdb11" / "LCDB11_ER_265_26.hdf5",
                [int(r.dataset_id) for r in records], self.learner_ids,
            )

    def curve_context(self, record):
        """(model input x, learner one-hot or None) of one curve."""
        train_curve = h5_t_indices = None
        if self.train_data is not None:
            if not record.is_single_fold:
                raise ValueError(
                    f"{record.label_suffix}: z_T needs the curve's own split "
                    "(outer_seed / inner_seed columns, as in dataset/loc_raw/)."
                )
            ds_pos = self.train_data["dataset_ids"].index(int(record.dataset_id))
            learner_pos = self.learner_ids.index(int(record.learner_id.split(";")[0]))
            train_curve = self.train_data["train_fold"][
                ds_pos, learner_pos, int(record.outer_seed), int(record.inner_seed)
            ]
            h5_t_indices = np.array([self.anchor_to_t[int(q)] for q in record.seen], dtype=np.int64)
        train_info_values, learner_onehot = build_model_context(
            spec_model=self.model,
            curve_record=record,
            active_learner_ids=self.learner_ids,
            active_learner_names=self.learner_names,
            train_curve=train_curve,
            h5_t_indices=h5_t_indices,
        )
        model_x_input = make_model_x_input(resolve_model_x_positions(record.seen), train_info_values)
        return model_x_input, learner_onehot

    def learner(self, context):
        model_x_input, learner_onehot = context

        def learn(values, anchors, cutoff, valid_length, current_anchor_size, target_value):
            future_sizes, hit_pmf, _ = exact_local_bar_requirement_pmf(
                model=self.net,
                curve=values,
                anchor_sizes=anchors,
                model_x_input=model_x_input,
                learner_onehot=learner_onehot,
                current_cutoff=cutoff,
                target_value=target_value,
            )
            return dict(
                requirement_samples=None,
                cdf_pdf_fn=build_interpolated_requirement_cdf(future_sizes, hit_pmf, float(current_anchor_size)),
                init_totals=interpolated_requirement_quantiles(future_sizes, hit_pmf, float(current_anchor_size)),
                finite_support_count=int(future_sizes.size),
            )

        return learn


def resolve_model_x_positions(anchor_sizes: np.ndarray) -> np.ndarray:
    """Map each training set size to its 1-based index on the LCDB anchor grid, the x input the
    models were trained on. Raises if a size is not an LCDB anchor."""
    canonical = build_anchor_list()
    lookup = {int(v): idx for idx, v in enumerate(canonical.tolist())}
    positions = []
    missing = []
    for q in np.asarray(anchor_sizes, dtype=np.float64):
        q_int = int(round(float(q)))
        if not math.isclose(float(q), float(q_int), rel_tol=0.0, abs_tol=1e-6):
            missing.append(float(q))
            continue
        idx = lookup.get(q_int)
        if idx is None:
            missing.append(float(q))
        else:
            positions.append(float(idx + 1))
    if missing:
        raise ValueError(
            "Training set sizes must lie on the LCDB anchor grid. "
            f"Unmatched values: {missing[:10]}"
        )
    return np.asarray(positions, dtype=np.float32)


def load_train_curves_for_dataset_ids(
    h5_path: str | Path,
    dataset_ids: list[int],
    active_learner_ids: list[int],
) -> dict:
    """Training performance curves for the token z_T, read from the LCDB 1.1 tensor.

    A raw curve of dataset/loc_raw/ belongs to one split, and its z_T uses that split's own
    training curve, as in training.

    Returns a dict with:
      'train_fold' : float32 [N_ds, N_lrn, n_outer, n_inner, max_t] per-split training accuracy
      'dataset_ids': sorted list[int] of the loaded dataset ids (axis-0 order)
    """
    import h5py

    ds_ids_sorted = sorted(set(int(d) for d in dataset_ids))
    with h5py.File(h5_path, "r") as f:
        er = f["error rate"]  # (n_datasets, n_learners, n_outer, n_inner, t, split)
        train_err = _read_error_rate_split(
            er,
            np.asarray(ds_ids_sorted, dtype=np.int64),
            split_idx=0,
            learner_ids=list(active_learner_ids),
        )  # [N_ds, N_lrn, n_outer, n_inner, max_t]
    train_acc = 1.0 - np.asarray(train_err, dtype=np.float32)
    return {"train_fold": train_acc, "dataset_ids": ds_ids_sorted}


def build_learner_onehot_for_curve(
    curve_record: LocalCurveRecord,
    *,
    active_learner_ids: list[int],
    active_learner_names: list[str],
) -> np.ndarray:
    learner_pos = None
    if curve_record.learner_id != "":
        learner_ids = [int(part) for part in curve_record.learner_id.split(";") if part != ""]
        if len(set(learner_ids)) != 1:
            raise ValueError(
                f"Expected one learner_id for {curve_record.label_suffix}, got {learner_ids}."
            )
        learner_id = int(learner_ids[0])
        if learner_id in active_learner_ids:
            learner_pos = active_learner_ids.index(learner_id)
    if learner_pos is None and curve_record.learner != "":
        if curve_record.learner in active_learner_names:
            learner_pos = active_learner_names.index(curve_record.learner)
    if learner_pos is None:
        raise ValueError(
            "Cannot build the learner token for curve "
            f"{curve_record.label_suffix}. Known learner ids: {active_learner_ids}."
        )

    onehot = np.zeros(len(active_learner_ids), dtype=np.float32)
    onehot[int(learner_pos)] = 1.0
    return onehot


def build_model_context(
    *,
    spec_model: str,
    curve_record: LocalCurveRecord,
    active_learner_ids: list[int],
    active_learner_names: list[str],
    train_curve: np.ndarray | None = None,   # [max_t] training accuracy of this curve (see main())
    h5_t_indices: np.ndarray | None = None,  # 0-based anchor-grid indices of the curve's sizes
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Context of one curve: (training performance at its anchors for z_T, learner one-hot for
    z_L); None for a token the model does not have."""
    train_info_values: np.ndarray | None = None
    if spec_model in TRAININFO_MODELS:
        if train_curve is None or h5_t_indices is None:
            raise ValueError(
                f"{spec_model} needs training performance curves; pass --lcdb11_dataset_path."
            )
        train_info_values = np.asarray(train_curve, dtype=np.float32)[h5_t_indices]

    learner_onehot: np.ndarray | None = None
    if spec_model in LEARNER_MODELS:
        learner_onehot = build_learner_onehot_for_curve(
            curve_record,
            active_learner_ids=active_learner_ids,
            active_learner_names=active_learner_names,
        )
    return train_info_values, learner_onehot


def make_model_x_input(
    model_x_positions: np.ndarray,
    train_info_values: np.ndarray | None,
) -> np.ndarray:
    x = np.asarray(model_x_positions, dtype=np.float32).reshape(-1, 1)
    if train_info_values is None:
        return x
    train_info = np.asarray(train_info_values, dtype=np.float32).reshape(-1, 1)
    if train_info.shape[0] != x.shape[0]:
        raise ValueError(
            f"train_info length {train_info.shape[0]} does not match x length {x.shape[0]}."
        )
    return np.concatenate([x, train_info], axis=1)


def build_model_input_tuple(x: torch.Tensor, learner_onehot: np.ndarray | None) -> torch.Tensor | tuple:
    """First input element of the model: x alone, or (x, learner one-hot) for models with z_L."""
    if learner_onehot is None:
        return x
    learner = (
        torch.from_numpy(np.asarray(learner_onehot, dtype=np.float32)).to(x.device).reshape(1, -1)
    )
    return (x, learner)


@torch.no_grad()
def exact_local_bar_requirement_pmf(
    *,
    model,
    curve: np.ndarray,
    anchor_sizes: np.ndarray,
    model_x_input: np.ndarray,
    learner_onehot: np.ndarray | None,
    current_cutoff: int,
    target_value: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form requirement distribution of the upper bound of Eq. 2 (Sec. 4.3).

    One forward pass gives p_t = Pr(y_t >= target) for every future anchor from the binned
    predictive distribution (piecewise-linear CDF at the target). Treating the anchors as
    independent, Pr(x* = x_t) = p_t * prod_{s<t} (1 - p_s), whose cumulative sum is
    F(x_j) = 1 - prod_{i<=j} (1 - p_i). Returns (future sizes, that pmf, the mass
    prod_t (1 - p_t) of never reaching the target). No sampling.
    """
    device = next(model.parameters()).device
    criterion = getattr(model, "criterion", None)
    if criterion is None:
        raise AttributeError("Loaded model must expose a `.criterion` distribution.")

    values = np.asarray(curve, dtype=np.float32)
    valid_length = int(values.shape[0])
    cutoff = int(current_cutoff)
    if not (1 <= cutoff < valid_length):
        raise ValueError(f"current_cutoff must be in [1, {valid_length - 1}], got {cutoff}.")

    x_features = np.asarray(model_x_input, dtype=np.float32)
    if x_features.ndim != 2 or x_features.shape[0] != valid_length:
        raise ValueError(
            f"model_x_input must be [T,F] with T={valid_length}, got {x_features.shape}."
        )
    x = torch.from_numpy(x_features).to(device).unsqueeze(1)
    y = torch.from_numpy(values.reshape(valid_length, 1)).to(device)
    y_input = y[:cutoff].unsqueeze(1)
    x_raw = build_model_input_tuple(x, learner_onehot)
    logits = model((x_raw, y_input), single_eval_pos=cutoff)

    future_sizes = np.asarray(anchor_sizes[cutoff:valid_length], dtype=np.float64)
    if future_sizes.size == 0:
        return future_sizes, np.zeros(0, dtype=np.float64), 1.0

    probs = logits[:, 0, :].float().softmax(-1)  # [future, num_bars]
    borders = criterion.borders.to(device=probs.device, dtype=probs.dtype)  # [num_bars+1]
    num_bars = int(probs.shape[-1])
    target = float(target_value)
    if target <= float(borders[0]):
        cdf_at_target = torch.zeros(probs.shape[0], dtype=probs.dtype, device=probs.device)
    elif target >= float(borders[-1]):
        cdf_at_target = torch.ones(probs.shape[0], dtype=probs.dtype, device=probs.device)
    else:
        # right=True: a target exactly on a border falls in the bucket it opens (frac = 0),
        # so P(y >= target) counts that bucket's full mass — the continuous-CDF convention.
        bucket = int(
            torch.searchsorted(
                borders,
                torch.tensor(target, dtype=borders.dtype, device=borders.device),
                right=True,
            ).item()
        ) - 1
        bucket = min(max(bucket, 0), num_bars - 1)
        left = float(borders[bucket])
        right = float(borders[bucket + 1])
        frac = (target - left) / (right - left) if right > left else 0.0
        cumulative = torch.cumsum(probs, dim=-1)
        below_bucket = cumulative[:, bucket] - probs[:, bucket]
        cdf_at_target = below_bucket + float(frac) * probs[:, bucket]

    p_hit = (1.0 - cdf_at_target).clamp(0.0, 1.0).double().cpu().numpy()  # [future]
    survive_before = np.concatenate([[1.0], np.cumprod(1.0 - p_hit)[:-1]])
    hit_pmf = p_hit * survive_before
    miss_mass = float(np.prod(1.0 - p_hit))
    return future_sizes, hit_pmf, miss_mass
