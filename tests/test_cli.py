"""End-to-end CLI tests for cal-ece subcommands and exit codes."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from cal_ece.cli import main
from cal_ece.io import load_dataset


def _write_overconfident_csv(path: Path) -> None:
    rows = ["label,logit"]
    # Overconfident binary logits: high magnitude relative to empirical accuracy.
    pairs = [
        (1, 3.5),
        (1, 3.0),
        (0, 2.8),
        (1, 2.4),
        (0, 2.0),
        (1, 1.5),
        (0, -1.5),
        (1, -2.0),
        (0, -2.5),
        (0, -3.2),
        (1, 3.1),
        (0, -3.0),
        (1, 2.2),
        (0, -2.1),
        (0, 1.8),
        (1, -1.7),
    ]
    for label, logit in pairs:
        rows.append(f"{label},{logit}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_cli_audit_text_json_diagram_and_svg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "preds.csv"
    svg_path = tmp_path / "reliability.svg"
    _write_overconfident_csv(csv_path)

    code = main(["audit", str(csv_path), "--bins", "5", "--diagram", "--svg", str(svg_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Calibration Audit" in out
    assert "Brier Score Decomposition" in out
    assert "Reliability Diagram" in out
    assert svg_path.exists()
    ET.fromstring(svg_path.read_text(encoding="utf-8"))

    code_json = main(["audit", str(csv_path), "--bins", "5", "--binning", "equal-mass", "--json"])
    assert code_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["binning"] == "equal-mass"
    assert payload["passed"] is True
    assert "ece" in payload
    assert "brier" in payload
    assert len(payload["bins"]) == 5


def test_cli_audit_threshold_gate_returns_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "preds.csv"
    _write_overconfident_csv(csv_path)

    # Tight threshold should fail with exit code 2.
    code_fail = main(["audit", str(csv_path), "--max-ece", "0.001", "--json"])
    assert code_fail == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["threshold_failures"]

    # Loose threshold should pass with exit code 0.
    code_pass = main(["audit", str(csv_path), "--max-ece", "0.99"])
    assert code_pass == 0
    capsys.readouterr()


def test_cli_scale_outputs_calibrated_file_and_svg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "preds.csv"
    out_csv = tmp_path / "calibrated.csv"
    svg_path = tmp_path / "scaled.svg"
    _write_overconfident_csv(csv_path)

    code = main(
        [
            "scale",
            str(csv_path),
            "--bins",
            "5",
            "--output",
            str(out_csv),
            "--svg",
            str(svg_path),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["temperature"] > 1.0
    assert payload["after"]["log_loss"] < payload["before"]["log_loss"]
    assert out_csv.exists()
    assert svg_path.exists()
    ET.fromstring(svg_path.read_text(encoding="utf-8"))

    calibrated = load_dataset(out_csv)
    assert calibrated.n_samples == 16


def test_cli_diagram_and_compare_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_csv = tmp_path / "raw.csv"
    cal_csv = tmp_path / "cal.csv"
    cmp_svg = tmp_path / "compare.svg"
    _write_overconfident_csv(raw_csv)

    # Produce calibrated predictions first.
    assert main(["scale", str(raw_csv), "-o", str(cal_csv)]) == 0
    capsys.readouterr()

    # Diagram subcommand prints ASCII diagram by default.
    assert main(["diagram", str(raw_csv), "--bins", "5", "--width", "36", "--height", "10"]) == 0
    diag_out = capsys.readouterr().out
    assert "Reliability Diagram" in diag_out

    # Compare subcommand renders table and overlay SVG.
    assert main(["compare", str(raw_csv), str(cal_csv), "--bins", "5", "--svg", str(cmp_svg)]) == 0
    cmp_out = capsys.readouterr().out
    assert "Calibration Comparison" in cmp_out
    assert "raw.csv" in cmp_out
    assert "cal.csv" in cmp_out
    assert cmp_svg.exists()
    ET.fromstring(cmp_svg.read_text(encoding="utf-8"))


def test_cli_stdin_and_error_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    jsonl_stdin = '{"label": 1, "prob": 0.9}\n{"label": 0, "prob": 0.1}\n'
    monkeypatch.setattr("sys.stdin", io.StringIO(jsonl_stdin))

    code = main(["audit", "-", "--bins", "2", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_samples"] == 2

    err_code = main(["audit", "nonexistent_file_xyz.csv"])
    assert err_code == 1
    assert "error:" in capsys.readouterr().err
