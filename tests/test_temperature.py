"""Tests for golden-section search and post-hoc temperature scaling."""

from __future__ import annotations

import random

import pytest

from cal_ece.io import sigmoid, softmax
from cal_ece.models import PredictionDataset
from cal_ece.temperature import (
    apply_temperature,
    fit_temperature_scaling,
    golden_section_minimize,
)


def _generate_binary_logit_dataset(
    *,
    n: int,
    logit_scale: float,
    seed: int,
) -> PredictionDataset:
    """Generate binary samples whose true probabilities follow sigmoid(z_true),
    while the uncalibrated model outputs z_pred = logit_scale * z_true.
    Optimal post-hoc temperature is therefore approximately logit_scale.
    """
    rng = random.Random(seed)
    labels: list[int] = []
    probs: list[tuple[float, float]] = []
    logits: list[tuple[float, float]] = []
    for _ in range(n):
        z_true = rng.gauss(0.0, 1.5)
        p_true = sigmoid(z_true)
        y = 1 if rng.random() < p_true else 0
        z_pred = logit_scale * z_true
        p_pred = sigmoid(z_pred)
        labels.append(y)
        probs.append((1.0 - p_pred, p_pred))
        logits.append((0.0, z_pred))
    return PredictionDataset(
        mode="binary",
        input_type="logits",
        class_names=("0", "1"),
        labels=tuple(labels),
        probabilities=tuple(probs),
        logits=tuple(logits),
    )


def _generate_multiclass_logit_dataset(
    *,
    n: int,
    n_classes: int,
    logit_scale: float,
    seed: int,
) -> PredictionDataset:
    rng = random.Random(seed)
    labels: list[int] = []
    probs: list[tuple[float, ...]] = []
    logits: list[tuple[float, ...]] = []
    for _ in range(n):
        z_true = [rng.gauss(0.0, 1.4) for _ in range(n_classes)]
        p_true = softmax(z_true)
        u = rng.random()
        cdf = 0.0
        y = n_classes - 1
        for k, pk in enumerate(p_true):
            cdf += pk
            if u <= cdf:
                y = k
                break
        z_pred = tuple(logit_scale * v for v in z_true)
        labels.append(y)
        logits.append(z_pred)
        probs.append(softmax(z_pred))
    return PredictionDataset(
        mode="multiclass",
        input_type="logits",
        class_names=tuple(f"c{i}" for i in range(n_classes)),
        labels=tuple(labels),
        probabilities=tuple(probs),
        logits=tuple(logits),
    )


def test_golden_section_minimize_recovers_analytic_minimum() -> None:
    x_best, f_best, iters, converged = golden_section_minimize(
        lambda x: (x - 1.73) ** 2 + 2.5,
        -5.0,
        10.0,
        tol=1e-7,
    )
    assert converged is True
    assert iters > 0
    assert x_best == pytest.approx(1.73, abs=1e-6)
    assert f_best == pytest.approx(2.5, abs=1e-10)


def test_temperature_scaling_fixes_overconfident_binary_classifier() -> None:
    ds = _generate_binary_logit_dataset(n=800, logit_scale=2.5, seed=42)
    res = fit_temperature_scaling(ds, n_bins=10)

    assert res.converged is True
    assert 2.0 < res.temperature < 3.2
    assert res.after_log_loss < res.before_log_loss
    assert res.after_ece < res.before_ece
    assert res.after_brier < res.before_brier
    assert res.after_report.accuracy == pytest.approx(res.before_report.accuracy)


def test_temperature_scaling_fixes_underconfident_binary_classifier() -> None:
    ds = _generate_binary_logit_dataset(n=800, logit_scale=0.35, seed=7)
    res = fit_temperature_scaling(ds, n_bins=10)

    assert res.converged is True
    assert 0.2 < res.temperature < 0.55
    assert res.after_log_loss < res.before_log_loss
    assert res.after_ece < res.before_ece


def test_temperature_scaling_fixes_overconfident_multiclass_classifier() -> None:
    ds = _generate_multiclass_logit_dataset(n=900, n_classes=4, logit_scale=2.8, seed=123)
    res = fit_temperature_scaling(ds, n_bins=10)

    assert res.converged is True
    assert 2.2 < res.temperature < 3.5
    assert res.after_log_loss < res.before_log_loss
    assert res.after_ece < res.before_ece
    assert res.after_brier < res.before_brier
    # Temperature scaling is strictly rank-preserving on logits.
    assert res.after_report.accuracy == pytest.approx(res.before_report.accuracy)


def test_temperature_scaling_works_when_only_probabilities_are_given() -> None:
    ds_logits = _generate_multiclass_logit_dataset(n=600, n_classes=3, logit_scale=2.2, seed=99)
    ds_probs_only = PredictionDataset(
        mode=ds_logits.mode,
        input_type="probabilities",
        class_names=ds_logits.class_names,
        labels=ds_logits.labels,
        probabilities=ds_logits.probabilities,
        logits=None,
    )
    res_logits = fit_temperature_scaling(ds_logits)
    res_probs = fit_temperature_scaling(ds_probs_only)

    assert res_probs.temperature == pytest.approx(res_logits.temperature, rel=1e-2)
    assert res_probs.after_log_loss < res_probs.before_log_loss


def test_invalid_temperature_and_bracket_raise_value_error() -> None:
    ds = _generate_binary_logit_dataset(n=20, logit_scale=1.5, seed=1)
    with pytest.raises(ValueError, match="temperature"):
        apply_temperature(ds, 0.0)
    with pytest.raises(ValueError, match="bracket"):
        fit_temperature_scaling(ds, t_min=2.0, t_max=1.0)
