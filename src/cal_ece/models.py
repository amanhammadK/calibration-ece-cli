"""Data models and exception types for calibration auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Mode = Literal["binary", "multiclass"]
InputType = Literal["probabilities", "logits"]
BinningStrategy = Literal["equal-width", "equal-mass"]
EvaluationMode = Literal["positive-class", "top-label"]


class DatasetError(ValueError):
    """Raised when an input prediction dataset is missing, malformed, or invalid."""


@dataclass(frozen=True)
class PredictionDataset:
    """Validated classifier predictions and ground-truth labels.

    Probabilities are always stored as a K-class simplex tuple per sample.
    For binary datasets, K == 2 and each probability row is ``(1 - p, p)``.
    When raw logits were supplied, ``logits`` stores a K-tuple per sample (for single-logit
    binary inputs, ``(0.0, z)`` so ``softmax((0.0, z)) == (1 - sigmoid(z), sigmoid(z))``).
    """

    mode: Mode
    input_type: InputType
    class_names: tuple[str, ...]
    labels: tuple[int, ...]
    probabilities: tuple[tuple[float, ...], ...]
    logits: tuple[tuple[float, ...], ...] | None = None

    @property
    def n_samples(self) -> int:
        return len(self.labels)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def positive_probabilities(self) -> tuple[float, ...]:
        if self.n_classes != 2:
            raise ValueError("positive_probabilities is only defined for binary datasets")
        return tuple(row[1] for row in self.probabilities)


@dataclass(frozen=True)
class BinStats:
    """Calibration statistics for a single confidence bin."""

    index: int
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float
    gap: float
    signed_gap: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "count": self.count,
            "mean_confidence": round(self.mean_confidence, 6),
            "accuracy": round(self.accuracy, 6),
            "gap": round(self.gap, 6),
            "signed_gap": round(self.signed_gap, 6),
        }


@dataclass(frozen=True)
class BrierDecomposition:
    """Brier score and Murphy (1973) reliability/resolution/uncertainty decomposition.

    Satisfies ``brier_score == reliability - resolution + uncertainty + within_bin_term``.
    ``binned_brier_score`` equals ``reliability - resolution + uncertainty``.
    """

    brier_score: float
    binned_brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_term: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "brier_score": round(self.brier_score, 6),
            "binned_brier_score": round(self.binned_brier_score, 6),
            "reliability": round(self.reliability, 6),
            "resolution": round(self.resolution, 6),
            "uncertainty": round(self.uncertainty, 6),
            "within_bin_term": round(self.within_bin_term, 6),
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Complete probability calibration audit report."""

    n_samples: int
    n_classes: int
    mode: Mode
    evaluation_mode: EvaluationMode
    binning: BinningStrategy
    n_bins: int
    accuracy: float
    mean_confidence: float
    ece: float
    mce: float
    rmsce: float
    classwise_ece: float
    log_loss: float
    brier: BrierDecomposition
    bins: tuple[BinStats, ...]
    class_ece: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "mode": self.mode,
            "evaluation_mode": self.evaluation_mode,
            "binning": self.binning,
            "n_bins": self.n_bins,
            "accuracy": round(self.accuracy, 6),
            "mean_confidence": round(self.mean_confidence, 6),
            "ece": round(self.ece, 6),
            "mce": round(self.mce, 6),
            "rmsce": round(self.rmsce, 6),
            "classwise_ece": round(self.classwise_ece, 6),
            "log_loss": round(self.log_loss, 6),
            "brier": self.brier.to_dict(),
            "class_ece": {k: round(v, 6) for k, v in self.class_ece.items()},
            "bins": [b.to_dict() for b in self.bins],
        }


@dataclass(frozen=True)
class TemperatureScalingResult:
    """Result of fitting post-hoc temperature scaling via golden-section search."""

    temperature: float
    before_log_loss: float
    after_log_loss: float
    before_ece: float
    after_ece: float
    before_mce: float
    after_mce: float
    before_brier: float
    after_brier: float
    iterations: int
    converged: bool
    bracket: tuple[float, float]
    before_report: CalibrationReport
    after_report: CalibrationReport
    scaled_dataset: PredictionDataset

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "iterations": self.iterations,
            "converged": self.converged,
            "bracket": [round(self.bracket[0], 6), round(self.bracket[1], 6)],
            "before": {
                "log_loss": round(self.before_log_loss, 6),
                "ece": round(self.before_ece, 6),
                "mce": round(self.before_mce, 6),
                "brier_score": round(self.before_brier, 6),
            },
            "after": {
                "log_loss": round(self.after_log_loss, 6),
                "ece": round(self.after_ece, 6),
                "mce": round(self.after_mce, 6),
                "brier_score": round(self.after_brier, 6),
            },
            "delta": {
                "log_loss": round(self.after_log_loss - self.before_log_loss, 6),
                "ece": round(self.after_ece - self.before_ece, 6),
                "mce": round(self.after_mce - self.before_mce, 6),
                "brier_score": round(self.after_brier - self.before_brier, 6),
            },
            "before_report": self.before_report.to_dict(),
            "after_report": self.after_report.to_dict(),
        }
