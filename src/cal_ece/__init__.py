"""Pure-Python classifier probability calibration auditor and temperature scaling toolkit."""

from __future__ import annotations

__version__ = "0.1.0"

from cal_ece.diagrams import (
    render_ascii_reliability_diagram,
    render_svg_reliability_diagram,
)
from cal_ece.io import load_dataset, log_softmax, sigmoid, softmax, write_dataset
from cal_ece.metrics import (
    compute_bins,
    compute_brier_decomposition,
    compute_ece_mce_rmsce,
    compute_log_loss,
    evaluate_calibration,
)
from cal_ece.models import (
    BinningStrategy,
    BinStats,
    BrierDecomposition,
    CalibrationReport,
    DatasetError,
    EvaluationMode,
    InputType,
    Mode,
    PredictionDataset,
    TemperatureScalingResult,
)
from cal_ece.temperature import (
    apply_temperature,
    extract_effective_logits,
    fit_temperature_scaling,
    golden_section_minimize,
)

__all__ = [
    "__version__",
    "BinningStrategy",
    "BinStats",
    "BrierDecomposition",
    "CalibrationReport",
    "DatasetError",
    "EvaluationMode",
    "InputType",
    "Mode",
    "PredictionDataset",
    "TemperatureScalingResult",
    "apply_temperature",
    "compute_bins",
    "compute_brier_decomposition",
    "compute_ece_mce_rmsce",
    "compute_log_loss",
    "evaluate_calibration",
    "extract_effective_logits",
    "fit_temperature_scaling",
    "golden_section_minimize",
    "load_dataset",
    "log_softmax",
    "render_ascii_reliability_diagram",
    "render_svg_reliability_diagram",
    "sigmoid",
    "softmax",
    "write_dataset",
]
