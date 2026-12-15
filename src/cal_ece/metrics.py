"""Probability calibration metrics: ECE, MCE, RMSCE, Brier decomposition, and log-loss."""

from __future__ import annotations

import math
from collections.abc import Sequence

from cal_ece.io import log_softmax
from cal_ece.models import (
    BinningStrategy,
    BinStats,
    BrierDecomposition,
    CalibrationReport,
    EvaluationMode,
    PredictionDataset,
)


def _argmax(values: Sequence[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for idx in range(1, len(values)):
        if values[idx] > best_val:
            best_val = values[idx]
            best_idx = idx
    return best_idx


def _partition_samples(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    *,
    n_bins: int,
    binning: BinningStrategy,
) -> list[tuple[float, float, list[tuple[float, float]]]]:
    """Partition (confidence, outcome) pairs into equal-width or equal-mass bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n = len(confidences)
    if n == 0 or len(outcomes) != n:
        raise ValueError("confidences and outcomes must be non-empty and equal length")

    if binning == "equal-width":
        buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
        for conf, out in zip(confidences, outcomes, strict=True):
            idx = int(conf * n_bins)
            if idx >= n_bins:
                idx = n_bins - 1
            elif idx < 0:
                idx = 0
            buckets[idx].append((conf, out))
        return [(i / n_bins, (i + 1) / n_bins, buckets[i]) for i in range(n_bins)]

    if binning == "equal-mass":
        paired = sorted(zip(confidences, outcomes, strict=True), key=lambda item: item[0])
        result: list[tuple[float, float, list[tuple[float, float]]]] = []
        for b in range(n_bins):
            start = (b * n) // n_bins
            end = ((b + 1) * n) // n_bins
            chunk = paired[start:end]
            if not chunk:
                continue
            lower = chunk[0][0]
            upper = chunk[-1][0]
            result.append((lower, upper, chunk))
        return result

    raise ValueError(
        f"Unsupported binning strategy {binning!r}; expected 'equal-width' or 'equal-mass'"
    )


def compute_bins(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    *,
    n_bins: int = 10,
    binning: BinningStrategy = "equal-width",
) -> tuple[BinStats, ...]:
    """Compute per-bin confidence, empirical accuracy, and calibration gap."""
    partitioned = _partition_samples(confidences, outcomes, n_bins=n_bins, binning=binning)
    stats: list[BinStats] = []
    for idx, (lower, upper, chunk) in enumerate(partitioned):
        count = len(chunk)
        if count == 0:
            stats.append(
                BinStats(
                    index=idx,
                    lower=lower,
                    upper=upper,
                    count=0,
                    mean_confidence=0.0,
                    accuracy=0.0,
                    gap=0.0,
                    signed_gap=0.0,
                )
            )
            continue
        mean_conf = sum(c for c, _ in chunk) / count
        acc = sum(o for _, o in chunk) / count
        signed_gap = acc - mean_conf
        stats.append(
            BinStats(
                index=idx,
                lower=lower,
                upper=upper,
                count=count,
                mean_confidence=mean_conf,
                accuracy=acc,
                gap=abs(signed_gap),
                signed_gap=signed_gap,
            )
        )
    return tuple(stats)


def compute_ece_mce_rmsce(bins: Sequence[BinStats], n_samples: int) -> tuple[float, float, float]:
    """Compute Expected Calibration Error, Maximum Calibration Error, and RMSCE."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    ece = 0.0
    mce = 0.0
    sq_sum = 0.0
    for b in bins:
        if b.count <= 0:
            continue
        weight = b.count / n_samples
        ece += weight * b.gap
        sq_sum += weight * (b.gap * b.gap)
        if b.gap > mce:
            mce = b.gap
    return ece, mce, math.sqrt(sq_sum)


def _binary_brier_decomposition(
    probs: Sequence[float],
    outcomes: Sequence[float],
    *,
    n_bins: int,
    binning: BinningStrategy,
) -> BrierDecomposition:
    """Compute binary Brier score and Murphy (1973) decomposition with within-bin term."""
    n = len(probs)
    brier_score = sum((p - y) ** 2 for p, y in zip(probs, outcomes, strict=True)) / n
    base_rate = sum(outcomes) / n
    uncertainty = base_rate * (1.0 - base_rate)

    partitioned = _partition_samples(probs, outcomes, n_bins=n_bins, binning=binning)
    reliability = 0.0
    resolution = 0.0
    within_bin = 0.0

    for _, _, chunk in partitioned:
        count = len(chunk)
        if count == 0:
            continue
        p_bar = sum(p for p, _ in chunk) / count
        o_bar = sum(y for _, y in chunk) / count
        reliability += count * ((p_bar - o_bar) ** 2)
        resolution += count * ((o_bar - base_rate) ** 2)
        for p, y in chunk:
            dp = p - p_bar
            within_bin += dp * dp - 2.0 * dp * (y - o_bar)

    reliability /= n
    resolution /= n
    within_bin /= n
    binned_brier = reliability - resolution + uncertainty

    return BrierDecomposition(
        brier_score=brier_score,
        binned_brier_score=binned_brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        within_bin_term=within_bin,
    )


def compute_brier_decomposition(
    dataset: PredictionDataset,
    *,
    n_bins: int = 10,
    binning: BinningStrategy = "equal-width",
) -> BrierDecomposition:
    """Compute Brier score and reliability/resolution/uncertainty decomposition.

    For binary datasets, uses standard single-probability Brier score in [0, 1].
    For multiclass datasets, sums the per-class Murphy decompositions to produce
    the exact multiclass Brier score in [0, 2] and matching reliability, resolution,
    uncertainty (1 - sum_k pi_k^2), and within-bin refinement term.
    """
    if dataset.mode == "binary":
        probs = [row[1] for row in dataset.probabilities]
        outcomes = [1.0 if y == 1 else 0.0 for y in dataset.labels]
        return _binary_brier_decomposition(probs, outcomes, n_bins=n_bins, binning=binning)

    total_brier = 0.0
    total_binned = 0.0
    total_rel = 0.0
    total_res = 0.0
    total_unc = 0.0
    total_wbv = 0.0

    for k in range(dataset.n_classes):
        probs_k = [row[k] for row in dataset.probabilities]
        outcomes_k = [1.0 if y == k else 0.0 for y in dataset.labels]
        decomp = _binary_brier_decomposition(probs_k, outcomes_k, n_bins=n_bins, binning=binning)
        total_brier += decomp.brier_score
        total_binned += decomp.binned_brier_score
        total_rel += decomp.reliability
        total_res += decomp.resolution
        total_unc += decomp.uncertainty
        total_wbv += decomp.within_bin_term

    return BrierDecomposition(
        brier_score=total_brier,
        binned_brier_score=total_binned,
        reliability=total_rel,
        resolution=total_res,
        uncertainty=total_unc,
        within_bin_term=total_wbv,
    )


def compute_log_loss(dataset: PredictionDataset, *, eps: float = 1e-15) -> float:
    """Compute mean negative log-likelihood (cross-entropy loss) in nats."""
    if dataset.n_samples == 0:
        raise ValueError("dataset must be non-empty")
    total = 0.0
    if dataset.logits is not None:
        for z_vec, y in zip(dataset.logits, dataset.labels, strict=True):
            log_probs = log_softmax(z_vec)
            total -= log_probs[y]
        return total / dataset.n_samples

    for probs, y in zip(dataset.probabilities, dataset.labels, strict=True):
        p = min(1.0 - eps, max(eps, probs[y]))
        total -= math.log(p)
    return total / dataset.n_samples


def evaluate_calibration(
    dataset: PredictionDataset,
    *,
    n_bins: int = 10,
    binning: BinningStrategy = "equal-width",
    evaluation_mode: EvaluationMode | None = None,
    eps: float = 1e-15,
) -> CalibrationReport:
    """Run a full calibration audit on a binary or multiclass dataset."""
    resolved_eval: EvaluationMode
    if evaluation_mode is None:
        resolved_eval = "positive-class" if dataset.mode == "binary" else "top-label"
    else:
        if evaluation_mode == "positive-class" and dataset.mode != "binary":
            raise ValueError("evaluation_mode='positive-class' is only valid for binary datasets")
        resolved_eval = evaluation_mode

    correct_count = 0
    for probs, y in zip(dataset.probabilities, dataset.labels, strict=True):
        if _argmax(probs) == y:
            correct_count += 1
    top1_accuracy = correct_count / dataset.n_samples

    if resolved_eval == "positive-class":
        confidences = [row[1] for row in dataset.probabilities]
        outcomes = [1.0 if y == 1 else 0.0 for y in dataset.labels]
    else:
        confidences = []
        outcomes = []
        for probs, y in zip(dataset.probabilities, dataset.labels, strict=True):
            pred = _argmax(probs)
            confidences.append(probs[pred])
            outcomes.append(1.0 if pred == y else 0.0)

    bins = compute_bins(confidences, outcomes, n_bins=n_bins, binning=binning)
    ece, mce, rmsce = compute_ece_mce_rmsce(bins, dataset.n_samples)
    mean_confidence = sum(confidences) / dataset.n_samples

    class_ece: dict[str, float] = {}
    if dataset.mode == "binary":
        pos_probs = [row[1] for row in dataset.probabilities]
        pos_outcomes = [1.0 if y == 1 else 0.0 for y in dataset.labels]
        pos_bins = compute_bins(pos_probs, pos_outcomes, n_bins=n_bins, binning=binning)
        pos_ece, _, _ = compute_ece_mce_rmsce(pos_bins, dataset.n_samples)
        class_ece[dataset.class_names[1]] = pos_ece
        classwise_ece = pos_ece
    else:
        for k, name in enumerate(dataset.class_names):
            probs_k = [row[k] for row in dataset.probabilities]
            outcomes_k = [1.0 if y == k else 0.0 for y in dataset.labels]
            bins_k = compute_bins(probs_k, outcomes_k, n_bins=n_bins, binning=binning)
            ece_k, _, _ = compute_ece_mce_rmsce(bins_k, dataset.n_samples)
            class_ece[name] = ece_k
        classwise_ece = sum(class_ece.values()) / len(class_ece)

    brier = compute_brier_decomposition(dataset, n_bins=n_bins, binning=binning)
    nll = compute_log_loss(dataset, eps=eps)

    return CalibrationReport(
        n_samples=dataset.n_samples,
        n_classes=dataset.n_classes,
        mode=dataset.mode,
        evaluation_mode=resolved_eval,
        binning=binning,
        n_bins=n_bins,
        accuracy=top1_accuracy,
        mean_confidence=mean_confidence,
        ece=ece,
        mce=mce,
        rmsce=rmsce,
        classwise_ece=classwise_ece,
        log_loss=nll,
        brier=brier,
        bins=bins,
        class_ece=class_ece,
    )
