"""Post-hoc temperature scaling fitted via golden-section search on NLL."""

from __future__ import annotations

import math
from collections.abc import Callable

from cal_ece.io import log_softmax, softmax
from cal_ece.metrics import evaluate_calibration
from cal_ece.models import (
    BinningStrategy,
    EvaluationMode,
    PredictionDataset,
    TemperatureScalingResult,
)

_INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887498949
_INV_PHI_SQ = (3.0 - math.sqrt(5.0)) / 2.0  # ~0.3819660112501051


def extract_effective_logits(
    dataset: PredictionDataset,
    *,
    eps: float = 1e-12,
) -> tuple[tuple[float, ...], ...]:
    """Return raw logits when present, or log-probabilities reconstructed from probabilities.

    Because softmax(z + c) == softmax(z), log(p) differs from the original logits only
    by an additive per-sample constant that cancels identically under temperature scaling
    softmax(z / T), up to probability clamping at eps.
    """
    if dataset.logits is not None:
        return dataset.logits

    reconstructed: list[tuple[float, ...]] = []
    for probs in dataset.probabilities:
        clamped = [max(eps, min(1.0 - eps, p)) for p in probs]
        reconstructed.append(tuple(math.log(p) for p in clamped))
    return tuple(reconstructed)


def apply_temperature(
    dataset: PredictionDataset,
    temperature: float,
    *,
    eps: float = 1e-12,
) -> PredictionDataset:
    """Scale logits by 1 / temperature and return a calibrated PredictionDataset."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    inv_t = 1.0 / temperature
    effective_logits = extract_effective_logits(dataset, eps=eps)
    scaled_logits = tuple(tuple(z * inv_t for z in row) for row in effective_logits)
    scaled_probs = tuple(softmax(row) for row in scaled_logits)

    return PredictionDataset(
        mode=dataset.mode,
        input_type=dataset.input_type,
        class_names=dataset.class_names,
        labels=dataset.labels,
        probabilities=scaled_probs,
        logits=scaled_logits if dataset.logits is not None else None,
    )


def golden_section_minimize(
    objective: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    tol: float = 1e-6,
    max_iter: int = 128,
) -> tuple[float, float, int, bool]:
    """Minimize a unimodal 1D function on [lower, upper] using golden-section search.

    Returns ``(x_best, f_best, iterations, converged)``.
    """
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower >= upper:
        raise ValueError(f"Invalid search bracket [{lower}, {upper}]")
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    a = lower
    b = upper
    h = b - a
    c = a + _INV_PHI_SQ * h
    d = a + _INV_PHI * h
    fc = objective(c)
    fd = objective(d)

    converged = False
    iterations = 0
    for step in range(1, max_iter + 1):
        iterations = step
        if abs(b - a) <= tol:
            converged = True
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            h = b - a
            c = a + _INV_PHI_SQ * h
            fc = objective(c)
        else:
            a = c
            c = d
            fc = fd
            h = b - a
            d = a + _INV_PHI * h
            fd = objective(d)
    else:
        converged = abs(b - a) <= tol

    # Compare endpoints and final midpoint to ensure boundary optima are not missed.
    candidates = [
        (a, objective(a)),
        (c, fc),
        (d, fd),
        (b, objective(b)),
        (0.5 * (a + b), objective(0.5 * (a + b))),
    ]
    best_x, best_f = min(candidates, key=lambda pair: pair[1])
    return best_x, best_f, iterations, converged


def fit_temperature_scaling(
    dataset: PredictionDataset,
    *,
    t_min: float = 0.05,
    t_max: float = 20.0,
    tol: float = 1e-6,
    max_iter: int = 128,
    n_bins: int = 10,
    binning: BinningStrategy = "equal-width",
    evaluation_mode: EvaluationMode | None = None,
    eps: float = 1e-12,
) -> TemperatureScalingResult:
    """Fit post-hoc temperature scaling T > 0 by minimizing NLL via golden-section search.

    Search is performed in log-temperature space (tau = ln(T)) so that overconfident
    (T > 1) and underconfident (T < 1) regimes receive symmetric relative precision.
    """
    if not (math.isfinite(t_min) and math.isfinite(t_max)) or t_min <= 0.0 or t_min >= t_max:
        raise ValueError(
            f"Invalid temperature bracket [{t_min}, {t_max}]; require 0 < t_min < t_max"
        )

    effective_logits = extract_effective_logits(dataset, eps=eps)
    labels = dataset.labels
    n_samples = dataset.n_samples

    def nll_at_log_t(log_t: float) -> float:
        inv_t = math.exp(-log_t)
        total = 0.0
        for z_vec, y in zip(effective_logits, labels, strict=True):
            scaled = [z * inv_t for z in z_vec]
            total -= log_softmax(scaled)[y]
        return total / n_samples

    best_log_t, _, iterations, converged = golden_section_minimize(
        nll_at_log_t,
        math.log(t_min),
        math.log(t_max),
        tol=tol,
        max_iter=max_iter,
    )
    optimal_t = math.exp(best_log_t)

    # Also verify against T=1.0 so we never degrade NLL due to clamping edge cases.
    if nll_at_log_t(0.0) < nll_at_log_t(best_log_t):
        optimal_t = 1.0

    before_report = evaluate_calibration(
        dataset,
        n_bins=n_bins,
        binning=binning,
        evaluation_mode=evaluation_mode,
    )
    scaled_dataset = apply_temperature(dataset, optimal_t, eps=eps)
    after_report = evaluate_calibration(
        scaled_dataset,
        n_bins=n_bins,
        binning=binning,
        evaluation_mode=evaluation_mode,
    )

    return TemperatureScalingResult(
        temperature=optimal_t,
        before_log_loss=before_report.log_loss,
        after_log_loss=after_report.log_loss,
        before_ece=before_report.ece,
        after_ece=after_report.ece,
        before_mce=before_report.mce,
        after_mce=after_report.mce,
        before_brier=before_report.brier.brier_score,
        after_brier=after_report.brier.brier_score,
        iterations=iterations,
        converged=converged,
        bracket=(t_min, t_max),
        before_report=before_report,
        after_report=after_report,
        scaled_dataset=scaled_dataset,
    )
