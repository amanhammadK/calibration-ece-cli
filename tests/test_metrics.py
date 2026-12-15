"""Tests for ECE, MCE, RMSCE, Brier Murphy decomposition, and log-loss."""

from __future__ import annotations

import math

import pytest

from cal_ece.io import softmax
from cal_ece.metrics import (
    compute_bins,
    compute_brier_decomposition,
    compute_log_loss,
    evaluate_calibration,
)
from cal_ece.models import PredictionDataset


def _make_binary(labels: list[int], probs: list[float]) -> PredictionDataset:
    return PredictionDataset(
        mode="binary",
        input_type="probabilities",
        class_names=("0", "1"),
        labels=tuple(labels),
        probabilities=tuple((1.0 - p, p) for p in probs),
    )


def test_perfectly_calibrated_binary_has_zero_ece_mce_and_reliability() -> None:
    # 10 samples at p=0.2 (2 positives) and 10 samples at p=0.8 (8 positives).
    labels = [1, 1] + [0] * 8 + [1] * 8 + [0, 0]
    probs = [0.2] * 10 + [0.8] * 10
    ds = _make_binary(labels, probs)

    report = evaluate_calibration(ds, n_bins=10, binning="equal-width")
    assert report.ece == pytest.approx(0.0, abs=1e-12)
    assert report.mce == pytest.approx(0.0, abs=1e-12)
    assert report.rmsce == pytest.approx(0.0, abs=1e-12)
    assert report.brier.reliability == pytest.approx(0.0, abs=1e-12)
    assert report.brier.within_bin_term == pytest.approx(0.0, abs=1e-12)
    assert report.brier.brier_score == pytest.approx(0.16, abs=1e-12)
    assert report.brier.uncertainty == pytest.approx(0.25, abs=1e-12)
    assert report.brier.resolution == pytest.approx(0.09, abs=1e-12)


def test_hand_calculated_binary_metrics() -> None:
    # Bin [0.2, 0.3): p=0.25, labels=[0, 1] -> acc=0.5, gap=0.25
    # Bin [0.8, 0.9): p=0.85, labels=[1, 0] -> acc=0.5, gap=0.35
    ds = _make_binary([0, 1, 1, 0], [0.25, 0.25, 0.85, 0.85])
    report = evaluate_calibration(ds, n_bins=10, binning="equal-width")

    assert report.ece == pytest.approx(0.5 * 0.25 + 0.5 * 0.35)
    assert report.mce == pytest.approx(0.35)
    assert report.rmsce == pytest.approx(math.sqrt(0.5 * 0.25**2 + 0.5 * 0.35**2))

    expected_brier = ((0.25 - 0) ** 2 + (0.25 - 1) ** 2 + (0.85 - 1) ** 2 + (0.85 - 0) ** 2) / 4
    assert report.brier.brier_score == pytest.approx(expected_brier)

    expected_nll = -(math.log(0.75) + math.log(0.25) + math.log(0.85) + math.log(0.15)) / 4
    assert report.log_loss == pytest.approx(expected_nll)


@pytest.mark.parametrize("binning", ["equal-width", "equal-mass"])
def test_murphy_brier_decomposition_exact_identity_binary_and_multiclass(binning: str) -> None:
    # Binary with varying probabilities inside bins (tests within-bin refinement term).
    probs = [0.02, 0.08, 0.14, 0.23, 0.31, 0.48, 0.55, 0.67, 0.72, 0.81, 0.93, 0.99]
    labels = [0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]
    ds_bin = _make_binary(labels, probs)
    decomp_bin = compute_brier_decomposition(ds_bin, n_bins=4, binning=binning)  # type: ignore[arg-type]
    reconstructed_bin = (
        decomp_bin.reliability
        - decomp_bin.resolution
        + decomp_bin.uncertainty
        + decomp_bin.within_bin_term
    )
    assert reconstructed_bin == pytest.approx(decomp_bin.brier_score, abs=1e-12)
    assert decomp_bin.reliability >= 0.0
    assert decomp_bin.resolution >= 0.0
    assert 0.0 <= decomp_bin.uncertainty <= 0.25

    # Multiclass (3 classes).
    raw_logits = [
        (2.1, 0.3, -0.4),
        (0.2, 1.8, 0.1),
        (-0.5, 0.4, 2.5),
        (1.2, 1.1, -0.2),
        (0.1, 0.9, 0.8),
        (-0.1, -0.2, 1.6),
        (2.8, -0.5, -1.0),
        (0.4, 2.2, -0.1),
        (-1.2, 0.5, 0.9),
    ]
    mc_labels = (0, 1, 2, 1, 2, 2, 0, 1, 0)
    ds_mc = PredictionDataset(
        mode="multiclass",
        input_type="logits",
        class_names=("a", "b", "c"),
        labels=mc_labels,
        probabilities=tuple(softmax(z) for z in raw_logits),
        logits=tuple(raw_logits),
    )
    decomp_mc = compute_brier_decomposition(ds_mc, n_bins=3, binning=binning)  # type: ignore[arg-type]
    reconstructed_mc = (
        decomp_mc.reliability
        - decomp_mc.resolution
        + decomp_mc.uncertainty
        + decomp_mc.within_bin_term
    )
    assert reconstructed_mc == pytest.approx(decomp_mc.brier_score, abs=1e-12)
    assert decomp_mc.uncertainty == pytest.approx(1.0 - 3 * (1 / 3) ** 2, abs=1e-12)


def test_equal_mass_binning_balances_counts_and_handles_small_n() -> None:
    confs = [i / 20.0 for i in range(20)]
    outcomes = [1.0 if i >= 10 else 0.0 for i in range(20)]
    bins = compute_bins(confs, outcomes, n_bins=5, binning="equal-mass")
    assert len(bins) == 5
    assert [b.count for b in bins] == [4, 4, 4, 4, 4]
    assert bins[0].lower == pytest.approx(0.0)
    assert bins[-1].upper == pytest.approx(19 / 20.0)

    # Fewer samples than bins should still succeed without empty slices.
    small_bins = compute_bins([0.2, 0.8], [0.0, 1.0], n_bins=10, binning="equal-mass")
    assert len(small_bins) == 2
    assert sum(b.count for b in small_bins) == 2


def test_multiclass_top_label_and_classwise_ece() -> None:
    probs = (
        (0.8, 0.1, 0.1),
        (0.7, 0.2, 0.1),
        (0.1, 0.8, 0.1),
        (0.1, 0.1, 0.8),
        (0.2, 0.2, 0.6),
        (0.6, 0.3, 0.1),
    )
    labels = (0, 0, 1, 2, 2, 1)
    ds = PredictionDataset(
        mode="multiclass",
        input_type="probabilities",
        class_names=("cat", "dog", "bird"),
        labels=labels,
        probabilities=probs,
    )
    rep = evaluate_calibration(ds, n_bins=5)
    assert rep.evaluation_mode == "top-label"
    assert rep.accuracy == pytest.approx(5 / 6)
    assert set(rep.class_ece.keys()) == {"cat", "dog", "bird"}
    assert rep.classwise_ece == pytest.approx(sum(rep.class_ece.values()) / 3.0)


def test_binary_top_label_evaluation_mode_and_extreme_logit_nll() -> None:
    ds = PredictionDataset(
        mode="binary",
        input_type="logits",
        class_names=("0", "1"),
        labels=(1, 0),
        probabilities=((0.0, 1.0), (1.0, 0.0)),
        logits=((0.0, 500.0), (0.0, -500.0)),
    )
    # Logit-based log-loss stays finite and exact (~0.0) even at |z| = 500.
    assert compute_log_loss(ds) == pytest.approx(0.0, abs=1e-12)

    rep = evaluate_calibration(ds, n_bins=5, evaluation_mode="top-label")
    assert rep.evaluation_mode == "top-label"
    assert rep.accuracy == pytest.approx(1.0)
    assert rep.ece == pytest.approx(0.0)
