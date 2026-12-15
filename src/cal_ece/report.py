"""Human-readable text report formatters for CLI output."""

from __future__ import annotations

from collections.abc import Sequence

from cal_ece.models import CalibrationReport, TemperatureScalingResult


def format_audit_report(
    report: CalibrationReport,
    *,
    source_name: str | None = None,
    show_bins: bool = True,
) -> str:
    """Format a CalibrationReport as an aligned plain-text audit table."""
    lines: list[str] = []
    header = f"Calibration Audit: {source_name}" if source_name else "Calibration Audit"
    lines.append(header)
    lines.append("=" * len(header))
    lines.append(
        f"Samples: {report.n_samples} | Classes: {report.n_classes} ({report.mode}) | "
        f"Eval: {report.evaluation_mode} | Binning: {report.binning} ({report.n_bins} bins)"
    )
    lines.append("")
    lines.append("Core Metrics")
    lines.append("------------")
    lines.append(f"  Accuracy (top-1):   {report.accuracy:.6f}")
    lines.append(f"  Mean confidence:    {report.mean_confidence:.6f}")
    lines.append(f"  ECE:                {report.ece:.6f}")
    lines.append(f"  MCE:                {report.mce:.6f}")
    lines.append(f"  RMSCE:              {report.rmsce:.6f}")
    if report.mode == "multiclass":
        lines.append(f"  Classwise ECE:      {report.classwise_ece:.6f}")
    lines.append(f"  Log-loss (NLL):     {report.log_loss:.6f}")
    lines.append("")
    lines.append("Brier Score Decomposition (Murphy 1973)")
    lines.append("---------------------------------------")
    lines.append(f"  Brier score:        {report.brier.brier_score:.6f}")
    lines.append(f"  Reliability:        {report.brier.reliability:.6f}  (lower is better)")
    lines.append(f"  Resolution:         {report.brier.resolution:.6f}  (higher is better)")
    lines.append(f"  Uncertainty:        {report.brier.uncertainty:.6f}")
    lines.append(f"  Within-bin term:    {report.brier.within_bin_term:+.6f}")

    if report.mode == "multiclass" and report.class_ece:
        lines.append("")
        lines.append("Per-Class One-vs-Rest ECE")
        lines.append("-------------------------")
        for name, val in report.class_ece.items():
            lines.append(f"  {name:<18s}  {val:.6f}")

    if show_bins:
        lines.append("")
        lines.append("Reliability Bins")
        lines.append("----------------")
        lines.append(
            f"  {'Bin':>3s}  {'Range':<15s}  {'Count':>6s}  {'Conf':>8s}  "
            f"{'Acc':>8s}  {'Gap':>8s}  {'Signed':>9s}"
        )
        lines.append("  " + "-" * 69)
        for b in report.bins:
            rng = f"[{b.lower:.3f}, {b.upper:.3f}]"
            if b.count == 0:
                lines.append(
                    f"  {b.index:>3d}  {rng:<15s}  {b.count:>6d}  {'-':>8s}  "
                    f"{'-':>8s}  {'-':>8s}  {'-':>9s}"
                )
            else:
                lines.append(
                    f"  {b.index:>3d}  {rng:<15s}  {b.count:>6d}  {b.mean_confidence:>8.4f}  "
                    f"{b.accuracy:>8.4f}  {b.gap:>8.4f}  {b.signed_gap:>+9.4f}"
                )

    return "\n".join(lines)


def format_temperature_report(
    result: TemperatureScalingResult,
    *,
    source_name: str | None = None,
) -> str:
    """Format a TemperatureScalingResult showing optimal T and before/after metrics."""
    lines: list[str] = []
    header = f"Temperature Scaling: {source_name}" if source_name else "Temperature Scaling"
    lines.append(header)
    lines.append("=" * len(header))
    status = "converged" if result.converged else "max-iter reached"
    lines.append(
        f"Optimal temperature T: {result.temperature:.6f} "
        f"(iterations={result.iterations}, {status}, "
        f"bracket=[{result.bracket[0]}, {result.bracket[1]}])"
    )
    lines.append("")
    lines.append(f"  {'Metric':<18s}  {'Before':>10s}  {'After':>10s}  {'Delta':>11s}")
    lines.append("  " + "-" * 55)
    rows = [
        ("Log-loss (NLL)", result.before_log_loss, result.after_log_loss),
        ("ECE", result.before_ece, result.after_ece),
        ("MCE", result.before_mce, result.after_mce),
        ("Brier score", result.before_brier, result.after_brier),
    ]
    for label, before, after in rows:
        delta = after - before
        lines.append(f"  {label:<18s}  {before:>10.6f}  {after:>10.6f}  {delta:>+11.6f}")

    return "\n".join(lines)


def format_comparison_table(items: Sequence[tuple[str, CalibrationReport]]) -> str:
    """Format side-by-side calibration comparison across two or more models."""
    lines: list[str] = []
    lines.append("Calibration Comparison")
    lines.append("======================")
    name_width = max(12, min(32, max(len(name) for name, _ in items)))
    lines.append(
        f"  {'Model':<{name_width}s}  {'N':>6s}  {'Acc':>7s}  {'ECE':>8s}  "
        f"{'MCE':>8s}  {'Brier':>8s}  {'Rel':>8s}  {'Res':>8s}  {'LogLoss':>8s}"
    )
    lines.append("  " + "-" * (name_width + 72))
    for name, rep in items:
        display = name if len(name) <= name_width else "..." + name[-(name_width - 3) :]
        lines.append(
            f"  {display:<{name_width}s}  {rep.n_samples:>6d}  {rep.accuracy:>7.4f}  "
            f"{rep.ece:>8.4f}  {rep.mce:>8.4f}  {rep.brier.brier_score:>8.4f}  "
            f"{rep.brier.reliability:>8.4f}  {rep.brier.resolution:>8.4f}  "
            f"{rep.log_loss:>8.4f}"
        )
    return "\n".join(lines)
