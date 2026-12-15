"""Tests for ASCII and SVG reliability diagram renderers."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from cal_ece.diagrams import (
    render_ascii_reliability_diagram,
    render_svg_reliability_diagram,
)
from cal_ece.metrics import evaluate_calibration
from cal_ece.models import PredictionDataset
from cal_ece.temperature import fit_temperature_scaling


def _sample_dataset() -> PredictionDataset:
    probs = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95] * 4
    labels = [0, 0, 0, 1, 0, 1, 1, 0, 1, 1] * 4
    return PredictionDataset(
        mode="binary",
        input_type="probabilities",
        class_names=("0", "1"),
        labels=tuple(labels),
        probabilities=tuple((1.0 - p, p) for p in probs),
    )


def test_ascii_reliability_diagram_is_pure_ascii_and_contains_sections() -> None:
    rep = evaluate_calibration(_sample_dataset(), n_bins=5)
    rendered = render_ascii_reliability_diagram(rep, width=40, height=12)

    assert rendered.isascii()
    assert "Reliability Diagram" in rendered
    assert "ECE=" in rendered
    assert "Legend:" in rendered
    assert "Sample Distribution" in rendered
    assert "#" in rendered

    no_hist = render_ascii_reliability_diagram(rep, width=40, height=12, include_histogram=False)
    assert "Sample Distribution" not in no_hist


def test_svg_reliability_diagram_single_and_comparison_are_valid_xml() -> None:
    ds = _sample_dataset()
    res = fit_temperature_scaling(ds, n_bins=5)

    svg_single = render_svg_reliability_diagram(
        res.before_report,
        title="Model A <v1> & Calibration",
    )
    root_single = ET.fromstring(svg_single)
    assert root_single.tag.endswith("svg")
    assert "Model A &lt;v1&gt; &amp; Calibration" in svg_single

    svg_compare = render_svg_reliability_diagram(
        res.before_report,
        comparison=res.after_report,
        title="Before vs After",
        label_primary="Raw",
        label_comparison="Scaled",
    )
    root_compare = ET.fromstring(svg_compare)
    assert root_compare.tag.endswith("svg")
    assert "Raw" in svg_compare
    assert "Scaled" in svg_compare


def test_diagram_rejects_too_small_dimensions() -> None:
    rep = evaluate_calibration(_sample_dataset(), n_bins=5)
    with pytest.raises(ValueError, match="width"):
        render_ascii_reliability_diagram(rep, width=10)
    with pytest.raises(ValueError, match="SVG dimensions"):
        render_svg_reliability_diagram(rep, width=200, height=200)
