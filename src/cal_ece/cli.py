"""Command-line interface for calibration-ece-cli (cal-ece)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cal_ece import __version__
from cal_ece.diagrams import render_ascii_reliability_diagram, render_svg_reliability_diagram
from cal_ece.io import load_dataset, write_dataset
from cal_ece.metrics import evaluate_calibration
from cal_ece.models import CalibrationReport, DatasetError
from cal_ece.report import (
    format_audit_report,
    format_comparison_table,
    format_temperature_report,
)
from cal_ece.temperature import fit_temperature_scaling


def _parse_col_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    cols = [part.strip() for part in raw.split(",") if part.strip()]
    if not cols:
        raise DatasetError("Column list cannot be empty")
    return cols


def _add_common_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("csv", "jsonl"),
        default=None,
        help="Input file format (auto-detected from extension or content by default)",
    )
    parser.add_argument(
        "--label-col",
        default=None,
        help="Explicit label column/field name (auto-detected by default)",
    )
    parser.add_argument(
        "--prob-cols",
        default=None,
        help="Comma-separated CSV probability column names",
    )
    parser.add_argument(
        "--logit-cols",
        default=None,
        help="Comma-separated CSV logit column names",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Renormalize multiclass probability rows to sum to 1.0",
    )


def _add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of calibration bins (default: 10)",
    )
    parser.add_argument(
        "--binning",
        choices=("equal-width", "equal-mass"),
        default="equal-width",
        help="Binning strategy: equal-width or equal-mass (default: equal-width)",
    )
    parser.add_argument(
        "--eval-mode",
        choices=("positive-class", "top-label"),
        default=None,
        help=(
            "Calibration curve mode (default: positive-class for binary, top-label for multiclass)"
        ),
    )


def _check_thresholds(report: CalibrationReport, args: argparse.Namespace) -> list[str]:
    failures: list[str] = []
    if args.max_ece is not None and report.ece > args.max_ece:
        failures.append(f"ECE {report.ece:.6f} exceeds --max-ece {args.max_ece:.6f}")
    if args.max_mce is not None and report.mce > args.max_mce:
        failures.append(f"MCE {report.mce:.6f} exceeds --max-mce {args.max_mce:.6f}")
    if args.max_brier is not None and report.brier.brier_score > args.max_brier:
        failures.append(
            f"Brier {report.brier.brier_score:.6f} exceeds --max-brier {args.max_brier:.6f}"
        )
    if args.max_log_loss is not None and report.log_loss > args.max_log_loss:
        failures.append(
            f"Log-loss {report.log_loss:.6f} exceeds --max-log-loss {args.max_log_loss:.6f}"
        )
    return failures


def _write_svg(svg_text: str, svg_path: str) -> None:
    target = Path(svg_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(svg_text, encoding="utf-8")


def _cmd_audit(args: argparse.Namespace) -> int:
    dataset = load_dataset(
        args.input,
        fmt=args.fmt,
        label_col=args.label_col,
        prob_cols=_parse_col_list(args.prob_cols),
        logit_cols=_parse_col_list(args.logit_cols),
        normalize=args.normalize,
    )
    report = evaluate_calibration(
        dataset,
        n_bins=args.bins,
        binning=args.binning,
        evaluation_mode=args.eval_mode,
    )

    if args.svg:
        svg_text = render_svg_reliability_diagram(report, title=args.title)
        _write_svg(svg_text, args.svg)

    failures = _check_thresholds(report, args)

    if args.json:
        payload: dict[str, Any] = report.to_dict()
        payload["passed"] = len(failures) == 0
        payload["threshold_failures"] = failures
        if args.svg:
            payload["svg_path"] = args.svg
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        source_label = "stdin" if args.input == "-" else args.input
        sys.stdout.write(
            format_audit_report(report, source_name=source_label, show_bins=not args.no_bins) + "\n"
        )
        if args.diagram:
            sys.stdout.write("\n")
            sys.stdout.write(
                render_ascii_reliability_diagram(
                    report,
                    width=args.width,
                    height=args.height,
                    title=args.title,
                )
                + "\n"
            )
        if args.svg:
            sys.stdout.write(f"\nSaved SVG reliability diagram to {args.svg}\n")
        if failures:
            sys.stderr.write("Threshold check failed:\n")
            for msg in failures:
                sys.stderr.write(f"  - {msg}\n")

    return 2 if failures else 0


def _cmd_scale(args: argparse.Namespace) -> int:
    dataset = load_dataset(
        args.input,
        fmt=args.fmt,
        label_col=args.label_col,
        prob_cols=_parse_col_list(args.prob_cols),
        logit_cols=_parse_col_list(args.logit_cols),
        normalize=args.normalize,
    )
    result = fit_temperature_scaling(
        dataset,
        t_min=args.t_min,
        t_max=args.t_max,
        tol=args.tol,
        max_iter=args.max_iter,
        n_bins=args.bins,
        binning=args.binning,
        evaluation_mode=args.eval_mode,
    )

    if args.output:
        write_dataset(result.scaled_dataset, args.output, fmt=args.output_format)

    if args.svg:
        svg_text = render_svg_reliability_diagram(
            result.before_report,
            comparison=result.after_report,
            title=args.title or f"Temperature Scaling (T = {result.temperature:.4f})",
            label_primary="Uncalibrated",
            label_comparison=f"Scaled (T={result.temperature:.3f})",
        )
        _write_svg(svg_text, args.svg)

    if args.json:
        payload = result.to_dict()
        if args.output:
            payload["output_path"] = args.output
        if args.svg:
            payload["svg_path"] = args.svg
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        source_label = "stdin" if args.input == "-" else args.input
        sys.stdout.write(format_temperature_report(result, source_name=source_label) + "\n")
        if args.diagram:
            sys.stdout.write("\n")
            sys.stdout.write(
                render_ascii_reliability_diagram(
                    result.after_report,
                    title=f"Post-Scaling Reliability Diagram (T={result.temperature:.4f})",
                )
                + "\n"
            )
        if args.output:
            sys.stdout.write(f"\nWrote calibrated predictions to {args.output}\n")
        if args.svg:
            sys.stdout.write(f"Saved before/after SVG reliability diagram to {args.svg}\n")

    return 0


def _cmd_diagram(args: argparse.Namespace) -> int:
    dataset = load_dataset(
        args.input,
        fmt=args.fmt,
        label_col=args.label_col,
        prob_cols=_parse_col_list(args.prob_cols),
        logit_cols=_parse_col_list(args.logit_cols),
        normalize=args.normalize,
    )
    report = evaluate_calibration(
        dataset,
        n_bins=args.bins,
        binning=args.binning,
        evaluation_mode=args.eval_mode,
    )

    if args.svg:
        svg_text = render_svg_reliability_diagram(report, title=args.title)
        _write_svg(svg_text, args.svg)

    if not args.svg or args.ascii:
        sys.stdout.write(
            render_ascii_reliability_diagram(
                report,
                width=args.width,
                height=args.height,
                title=args.title,
                include_histogram=not args.no_histogram,
            )
            + "\n"
        )
    else:
        sys.stdout.write(f"Saved SVG reliability diagram to {args.svg}\n")

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if len(args.inputs) < 2:
        raise DatasetError("compare requires at least 2 input prediction files")

    items: list[tuple[str, CalibrationReport]] = []
    for path in args.inputs:
        dataset = load_dataset(
            path,
            fmt=args.fmt,
            label_col=args.label_col,
            prob_cols=_parse_col_list(args.prob_cols),
            logit_cols=_parse_col_list(args.logit_cols),
            normalize=args.normalize,
        )
        rep = evaluate_calibration(
            dataset,
            n_bins=args.bins,
            binning=args.binning,
            evaluation_mode=args.eval_mode,
        )
        items.append((Path(path).name, rep))

    if args.svg:
        svg_text = render_svg_reliability_diagram(
            items[0][1],
            comparison=items[1][1],
            title=args.title or f"Calibration Comparison: {items[0][0]} vs {items[1][0]}",
            label_primary=items[0][0],
            label_comparison=items[1][0],
        )
        _write_svg(svg_text, args.svg)

    if args.json:
        payload = {
            "models": [{"name": name, "report": rep.to_dict()} for name, rep in items],
        }
        if args.svg:
            payload["svg_path"] = args.svg
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(format_comparison_table(items) + "\n")
        if args.svg:
            sys.stdout.write(f"\nSaved comparison SVG diagram to {args.svg}\n")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ArgumentParser for cal-ece."""
    parser = argparse.ArgumentParser(
        prog="cal-ece",
        description=(
            "Classifier probability calibration auditor computing ECE, MCE, "
            "Brier score decomposition, log-loss, reliability diagrams, and temperature scaling."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # audit subcommand
    p_audit = subparsers.add_parser(
        "audit",
        help="Audit calibration metrics (ECE, MCE, Brier decomposition, log-loss)",
    )
    p_audit.add_argument("input", help="Path to CSV or JSONL predictions file (or '-' for stdin)")
    _add_common_input_args(p_audit)
    _add_common_eval_args(p_audit)
    p_audit.add_argument("--json", action="store_true", help="Emit structured JSON report")
    p_audit.add_argument("--no-bins", action="store_true", help="Omit per-bin table in text output")
    p_audit.add_argument(
        "--diagram",
        action="store_true",
        help="Append an ASCII reliability diagram to text output",
    )
    p_audit.add_argument("--width", type=int, default=50, help="ASCII diagram width (default: 50)")
    p_audit.add_argument(
        "--height", type=int, default=16, help="ASCII diagram height (default: 16)"
    )
    p_audit.add_argument("--svg", default=None, help="Write SVG reliability diagram to PATH")
    p_audit.add_argument("--title", default=None, help="Custom diagram title")
    p_audit.add_argument(
        "--max-ece", type=float, default=None, help="Fail with exit code 2 if ECE exceeds threshold"
    )
    p_audit.add_argument(
        "--max-mce", type=float, default=None, help="Fail with exit code 2 if MCE exceeds threshold"
    )
    p_audit.add_argument(
        "--max-brier",
        type=float,
        default=None,
        help="Fail with exit code 2 if Brier score exceeds threshold",
    )
    p_audit.add_argument(
        "--max-log-loss",
        type=float,
        default=None,
        help="Fail with exit code 2 if log-loss exceeds threshold",
    )
    p_audit.set_defaults(handler=_cmd_audit)

    # scale subcommand
    p_scale = subparsers.add_parser(
        "scale",
        help="Fit optimal post-hoc temperature scaling via golden-section search",
    )
    p_scale.add_argument("input", help="Path to CSV or JSONL predictions file (or '-' for stdin)")
    _add_common_input_args(p_scale)
    _add_common_eval_args(p_scale)
    p_scale.add_argument(
        "--t-min",
        type=float,
        default=0.05,
        help="Lower bound for temperature search (default: 0.05)",
    )
    p_scale.add_argument(
        "--t-max",
        type=float,
        default=20.0,
        help="Upper bound for temperature search (default: 20.0)",
    )
    p_scale.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="Golden-section convergence tolerance in log-T space (default: 1e-6)",
    )
    p_scale.add_argument(
        "--max-iter", type=int, default=128, help="Maximum search iterations (default: 128)"
    )
    p_scale.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write temperature-scaled predictions to CSV or JSONL file",
    )
    p_scale.add_argument(
        "--output-format",
        choices=("csv", "jsonl"),
        default=None,
        help="Output format for --output (auto-detected from extension by default)",
    )
    p_scale.add_argument("--json", action="store_true", help="Emit structured JSON result")
    p_scale.add_argument(
        "--diagram", action="store_true", help="Append post-scaling ASCII reliability diagram"
    )
    p_scale.add_argument("--svg", default=None, help="Write before/after SVG overlay to PATH")
    p_scale.add_argument("--title", default=None, help="Custom diagram title")
    p_scale.set_defaults(handler=_cmd_scale)

    # diagram subcommand
    p_diag = subparsers.add_parser(
        "diagram",
        help="Render an ASCII and/or SVG reliability diagram",
    )
    p_diag.add_argument("input", help="Path to CSV or JSONL predictions file (or '-' for stdin)")
    _add_common_input_args(p_diag)
    _add_common_eval_args(p_diag)
    p_diag.add_argument("--width", type=int, default=50, help="ASCII diagram width (default: 50)")
    p_diag.add_argument("--height", type=int, default=16, help="ASCII diagram height (default: 16)")
    p_diag.add_argument(
        "--no-histogram",
        action="store_true",
        help="Omit sample distribution histogram below ASCII diagram",
    )
    p_diag.add_argument("--svg", default=None, help="Write SVG reliability diagram to PATH")
    p_diag.add_argument(
        "--ascii",
        action="store_true",
        help="Also print ASCII diagram to stdout when --svg is set",
    )
    p_diag.add_argument("--title", default=None, help="Custom diagram title")
    p_diag.set_defaults(handler=_cmd_diagram)

    # compare subcommand
    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare calibration metrics across two or more prediction files",
    )
    p_cmp.add_argument("inputs", nargs="+", help="Two or more CSV/JSONL prediction files")
    _add_common_input_args(p_cmp)
    _add_common_eval_args(p_cmp)
    p_cmp.add_argument("--json", action="store_true", help="Emit structured JSON comparison")
    p_cmp.add_argument(
        "--svg",
        default=None,
        help="Write overlay SVG reliability diagram comparing the first two inputs",
    )
    p_cmp.add_argument("--title", default=None, help="Custom diagram title")
    p_cmp.set_defaults(handler=_cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (DatasetError, ValueError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
