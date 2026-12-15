"""ASCII and SVG reliability diagram renderers."""

from __future__ import annotations

from xml.sax.saxutils import escape

from cal_ece.models import CalibrationReport


def render_ascii_reliability_diagram(
    report: CalibrationReport,
    *,
    width: int = 50,
    height: int = 16,
    title: str | None = None,
    include_histogram: bool = True,
) -> str:
    """Render a crisp 7-bit ASCII reliability diagram and optional confidence histogram."""
    if width < 20:
        raise ValueError("width must be >= 20")
    if height < 6:
        raise ValueError("height must be >= 6")

    canvas: list[list[str]] = [[" " for _ in range(width)] for _ in range(height)]

    def to_col(val: float) -> int:
        c = round(val * (width - 1))
        return max(0, min(width - 1, c))

    def to_row(val: float) -> int:
        r = round((1.0 - val) * (height - 1))
        return max(0, min(height - 1, r))

    # Draw ideal calibration diagonal (y = x).
    for col in range(width):
        frac = col / (width - 1)
        row = to_row(frac)
        canvas[row][col] = "."

    # Draw gap stems and bin accuracy points.
    for b in report.bins:
        if b.count <= 0:
            continue
        col = to_col(b.mean_confidence)
        acc_row = to_row(b.accuracy)
        diag_row = to_row(b.mean_confidence)
        if acc_row < diag_row:
            for r in range(acc_row + 1, diag_row):
                if canvas[r][col] == " ":
                    canvas[r][col] = "|"
        elif acc_row > diag_row:
            for r in range(diag_row + 1, acc_row):
                if canvas[r][col] == " ":
                    canvas[r][col] = ":"
        canvas[acc_row][col] = "*" if acc_row == diag_row else "O"

    header_title = title or (
        f"Reliability Diagram ({report.mode}, {report.evaluation_mode}, "
        f"{report.binning}, {report.n_bins} bins)"
    )
    lines: list[str] = [header_title]
    lines.append(
        f"ECE={report.ece:.4f}  MCE={report.mce:.4f}  "
        f"Brier={report.brier.brier_score:.4f}  LogLoss={report.log_loss:.4f}  "
        f"N={report.n_samples}"
    )

    y_tick_rows = {
        0: "1.00",
        height // 4: "0.75",
        height // 2: "0.50",
        (3 * height) // 4: "0.25",
        height - 1: "0.00",
    }

    lines.append("      +" + "-" * width + "+")
    for r in range(height):
        label = y_tick_rows.get(r, "    ")
        lines.append(f" {label} |{''.join(canvas[r])}|")
    lines.append("      +" + "-" * width + "+")

    # Build aligned X-axis tick labels.
    axis_chars = [" " for _ in range(width + 4)]
    for tick_val, tick_text in (
        (0.0, "0.00"),
        (0.25, "0.25"),
        (0.5, "0.50"),
        (0.75, "0.75"),
        (1.0, "1.00"),
    ):
        pos = to_col(tick_val)
        start = max(0, min(width - len(tick_text) + 1, pos - len(tick_text) // 2))
        for offset, ch in enumerate(tick_text):
            if start + offset < len(axis_chars):
                axis_chars[start + offset] = ch
    lines.append("       " + "".join(axis_chars).rstrip())
    x_caption = (
        "Mean Predicted Probability"
        if report.evaluation_mode == "positive-class"
        else "Mean Predicted Confidence"
    )
    pad = max(0, (width - len(x_caption)) // 2)
    lines.append("       " + " " * pad + x_caption)
    lines.append(
        "Legend: . ideal (y=x)  O bin accuracy  * on-diagonal  : overconfident  | underconfident"
    )

    if include_histogram:
        hist_height = 5
        hist_canvas: list[list[str]] = [[" " for _ in range(width)] for _ in range(hist_height)]
        max_count = max((b.count for b in report.bins), default=1) or 1
        for b in report.bins:
            if b.count <= 0:
                continue
            c_start = to_col(b.lower)
            c_end = to_col(b.upper)
            if c_end <= c_start:
                c_end = min(width - 1, c_start)
            bar_h = max(1, round((b.count / max_count) * hist_height))
            for r in range(hist_height - bar_h, hist_height):
                for c in range(c_start, c_end + 1):
                    hist_canvas[r][c] = "#"

        lines.append("")
        lines.append(f"Sample Distribution (max bin count = {max_count})")
        lines.append("      +" + "-" * width + "+")
        for r in range(hist_height):
            lbl = f"{max_count:4d}" if r == 0 else ("   0" if r == hist_height - 1 else "    ")
            lines.append(f" {lbl} |{''.join(hist_canvas[r])}|")
        lines.append("      +" + "-" * width + "+")

    return "\n".join(lines)


def render_svg_reliability_diagram(
    report: CalibrationReport,
    *,
    comparison: CalibrationReport | None = None,
    title: str | None = None,
    label_primary: str = "Model",
    label_comparison: str = "Calibrated",
    width: int = 720,
    height: int = 580,
) -> str:
    """Render a self-contained publication-quality SVG reliability diagram."""
    if width < 400 or height < 360:
        raise ValueError("SVG dimensions must be at least 400x360")

    margin_left = 74
    margin_right = 32
    plot_width = width - margin_left - margin_right

    top_plot_y = 92
    top_plot_h = int((height - 170) * 0.68)
    hist_plot_y = top_plot_y + top_plot_h + 52
    hist_plot_h = max(72, height - hist_plot_y - 48)

    def x_px(val: float) -> float:
        return margin_left + max(0.0, min(1.0, val)) * plot_width

    def y_px(val: float) -> float:
        return top_plot_y + (1.0 - max(0.0, min(1.0, val))) * top_plot_h

    header_title = title or (
        f"Reliability Diagram ({report.mode}, {report.binning}, {report.n_bins} bins)"
    )
    y_axis_label = (
        "Fraction of Positives"
        if report.evaluation_mode == "positive-class"
        else "Empirical Accuracy"
    )
    x_axis_label = (
        "Mean Predicted Probability"
        if report.evaluation_mode == "positive-class"
        else "Mean Predicted Confidence"
    )

    subtitle = (
        f"N={report.n_samples} | ECE={report.ece:.4f} | MCE={report.mce:.4f} | "
        f"Brier={report.brier.brier_score:.4f} | LogLoss={report.log_loss:.4f}"
    )
    if comparison is not None:
        subtitle = (
            f"{label_primary}: ECE={report.ece:.4f}, LogLoss={report.log_loss:.4f}  |  "
            f"{label_comparison}: ECE={comparison.ece:.4f}, LogLoss={comparison.log_loss:.4f}  "
            f"(N={report.n_samples})"
        )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(header_title)}">',
        "<defs>",
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .panel { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "  .diag { stroke: #64748b; stroke-width: 1.5; stroke-dasharray: 6 4; }",
        (
            "  .title { font: 700 17px -apple-system, BlinkMacSystemFont, "
            "'Segoe UI', sans-serif; fill: #0f172a; }"
        ),
        (
            "  .subtitle { font: 500 12px ui-monospace, SFMono-Regular, Menlo, "
            "monospace; fill: #475569; }"
        ),
        (
            "  .axis-label { font: 600 12px -apple-system, BlinkMacSystemFont, "
            "'Segoe UI', sans-serif; fill: #334155; }"
        ),
        "  .tick { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #475569; }",
        (
            "  .legend { font: 500 11px -apple-system, BlinkMacSystemFont, "
            "'Segoe UI', sans-serif; fill: #1e293b; }"
        ),
        "</style>",
        "</defs>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="6"/>',
        f'<text class="title" x="{margin_left}" y="34">{escape(header_title)}</text>',
        f'<text class="subtitle" x="{margin_left}" y="56">{escape(subtitle)}</text>',
        # Reliability plot panel
        (
            f'<rect class="panel" x="{margin_left}" y="{top_plot_y}" '
            f'width="{plot_width}" height="{top_plot_h}"/>'
        ),
    ]

    # Grid lines and axis ticks for reliability panel.
    for i in range(6):
        val = i * 0.2
        gx = x_px(val)
        gy = y_px(val)
        parts.append(
            f'<line class="grid" x1="{gx:.1f}" y1="{top_plot_y}" '
            f'x2="{gx:.1f}" y2="{top_plot_y + top_plot_h}"/>'
        )
        parts.append(
            f'<line class="grid" x1="{margin_left}" y1="{gy:.1f}" '
            f'x2="{margin_left + plot_width}" y2="{gy:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{margin_left - 10}" y="{gy + 4:.1f}" '
            f'text-anchor="end">{val:.1f}</text>'
        )
        parts.append(
            f'<text class="tick" x="{gx:.1f}" y="{top_plot_y + top_plot_h + 16}" '
            f'text-anchor="middle">{val:.1f}</text>'
        )

    # Perfect calibration diagonal.
    parts.append(
        f'<line class="diag" x1="{x_px(0.0):.1f}" y1="{y_px(0.0):.1f}" '
        f'x2="{x_px(1.0):.1f}" y2="{y_px(1.0):.1f}"/>'
    )

    if comparison is None:
        # Shaded calibration gap bars per non-empty bin.
        for b in report.bins:
            if b.count <= 0:
                continue
            bx0 = x_px(b.lower)
            bx1 = x_px(b.upper)
            bw = max(4.0, bx1 - bx0)
            if bx1 - bx0 < 4.0:
                cx = x_px(b.mean_confidence)
                bx0 = max(margin_left, cx - 2.0)
            y_acc = y_px(b.accuracy)
            y_conf = y_px(b.mean_confidence)
            rect_y = min(y_acc, y_conf)
            rect_h = max(1.0, abs(y_acc - y_conf))
            is_over = b.mean_confidence > b.accuracy
            fill = "#fecaca" if is_over else "#bfdbfe"
            stroke = "#dc2626" if is_over else "#2563eb"
            tip = (
                f"Bin {b.index} [{b.lower:.2f}, {b.upper:.2f}]: "
                f"n={b.count}, conf={b.mean_confidence:.3f}, acc={b.accuracy:.3f}, "
                f"gap={b.gap:.3f}"
            )
            parts.append(
                f'<rect x="{bx0:.1f}" y="{rect_y:.1f}" width="{bw:.1f}" height="{rect_h:.1f}" '
                f'fill="{fill}" fill-opacity="0.55" stroke="{stroke}" stroke-width="1">'
                f"<title>{escape(tip)}</title></rect>"
            )

        # Calibration curve polyline and point markers.
        pts = [
            f"{x_px(b.mean_confidence):.1f},{y_px(b.accuracy):.1f}"
            for b in report.bins
            if b.count > 0
        ]
        if len(pts) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="#0f172a" stroke-width="2.2" '
                f'points="{" ".join(pts)}"/>'
            )
        for b in report.bins:
            if b.count <= 0:
                continue
            cx = x_px(b.mean_confidence)
            cy = y_px(b.accuracy)
            tip = f"Bin {b.index}: conf={b.mean_confidence:.4f}, acc={b.accuracy:.4f}, n={b.count}"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="#0f172a" '
                f'stroke="#ffffff" stroke-width="1.5"><title>{escape(tip)}</title></circle>'
            )

        # Single-model legend box.
        lx = margin_left + 12
        ly = top_plot_y + 12
        parts.extend(
            [
                f'<rect x="{lx}" y="{ly}" width="186" height="66" rx="4" '
                'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1"/>',
                f'<line x1="{lx + 10}" y1="{ly + 16}" x2="{lx + 32}" y2="{ly + 16}" '
                'stroke="#0f172a" stroke-width="2.2"/>',
                f'<circle cx="{lx + 21}" cy="{ly + 16}" r="3.2" fill="#0f172a"/>',
                f'<text class="legend" x="{lx + 40}" y="{ly + 20}">{escape(label_primary)}</text>',
                f'<rect x="{lx + 10}" y="{ly + 28}" width="22" height="10" '
                'fill="#fecaca" stroke="#dc2626" stroke-width="1"/>',
                f'<text class="legend" x="{lx + 40}" y="{ly + 37}">Overconfident gap</text>',
                f'<rect x="{lx + 10}" y="{ly + 45}" width="22" height="10" '
                'fill="#bfdbfe" stroke="#2563eb" stroke-width="1"/>',
                f'<text class="legend" x="{lx + 40}" y="{ly + 54}">Underconfident gap</text>',
            ]
        )
    else:
        # Comparison overlay mode: primary (crimson) vs comparison (blue).
        series = [
            (report, "#dc2626", "5 3", label_primary),
            (comparison, "#0284c7", "", label_comparison),
        ]
        for rep, color, dash, name in series:
            pts = [
                f"{x_px(b.mean_confidence):.1f},{y_px(b.accuracy):.1f}"
                for b in rep.bins
                if b.count > 0
            ]
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            if len(pts) >= 2:
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash_attr} '
                    f'points="{" ".join(pts)}"/>'
                )
            for b in rep.bins:
                if b.count <= 0:
                    continue
                cx = x_px(b.mean_confidence)
                cy = y_px(b.accuracy)
                tip = (
                    f"{name} bin {b.index}: conf={b.mean_confidence:.4f}, "
                    f"acc={b.accuracy:.4f}, n={b.count}"
                )
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.4"><title>{escape(tip)}</title></circle>'
                )

        lx = margin_left + 12
        ly = top_plot_y + 12
        parts.extend(
            [
                f'<rect x="{lx}" y="{ly}" width="210" height="58" rx="4" '
                'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1"/>',
                f'<line x1="{lx + 10}" y1="{ly + 18}" x2="{lx + 34}" y2="{ly + 18}" '
                'stroke="#dc2626" stroke-width="2.4" stroke-dasharray="5 3"/>',
                f'<text class="legend" x="{lx + 42}" y="{ly + 22}">'
                f"{escape(label_primary)} (ECE {report.ece:.4f})</text>",
                f'<line x1="{lx + 10}" y1="{ly + 40}" x2="{lx + 34}" y2="{ly + 40}" '
                'stroke="#0284c7" stroke-width="2.4"/>',
                f'<text class="legend" x="{lx + 42}" y="{ly + 44}">'
                f"{escape(label_comparison)} (ECE {comparison.ece:.4f})</text>",
            ]
        )

    # Y-axis label for top panel.
    top_mid_y = top_plot_y + top_plot_h / 2
    parts.append(
        f'<text class="axis-label" x="22" y="{top_mid_y:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 22 {top_mid_y:.1f})">{escape(y_axis_label)}</text>'
    )

    # Bottom panel: confidence histogram.
    parts.append(
        f'<rect class="panel" x="{margin_left}" y="{hist_plot_y}" '
        f'width="{plot_width}" height="{hist_plot_h}"/>'
    )
    active_report = comparison if comparison is not None else report
    max_frac = max((b.count / active_report.n_samples for b in active_report.bins), default=1.0)
    if max_frac <= 0.0:
        max_frac = 1.0

    for frac_tick in (0.0, 0.5, 1.0):
        hy = hist_plot_y + (1.0 - frac_tick) * hist_plot_h
        parts.append(
            f'<line class="grid" x1="{margin_left}" y1="{hy:.1f}" '
            f'x2="{margin_left + plot_width}" y2="{hy:.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{margin_left - 10}" y="{hy + 4:.1f}" '
            f'text-anchor="end">{(frac_tick * max_frac) * 100:.0f}%</text>'
        )

    for i in range(6):
        val = i * 0.2
        gx = x_px(val)
        parts.append(
            f'<text class="tick" x="{gx:.1f}" y="{hist_plot_y + hist_plot_h + 16}" '
            f'text-anchor="middle">{val:.1f}</text>'
        )

    for b in active_report.bins:
        if b.count <= 0:
            continue
        bx0 = x_px(b.lower) + 1.0
        bx1 = x_px(b.upper) - 1.0
        bw = max(3.0, bx1 - bx0)
        if bx1 <= bx0:
            bx0 = max(margin_left + 1.0, x_px(b.mean_confidence) - 1.5)
        frac = b.count / active_report.n_samples
        bar_h = (frac / max_frac) * (hist_plot_h - 4)
        by = hist_plot_y + hist_plot_h - bar_h
        tip = f"Bin {b.index} [{b.lower:.2f}, {b.upper:.2f}]: {b.count} samples ({frac * 100:.1f}%)"
        parts.append(
            f'<rect x="{bx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'fill="#334155" fill-opacity="0.78" rx="1.5"><title>{escape(tip)}</title></rect>'
        )

    hist_mid_y = hist_plot_y + hist_plot_h / 2
    parts.append(
        f'<text class="axis-label" x="22" y="{hist_mid_y:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 22 {hist_mid_y:.1f})">Density</text>'
    )
    parts.append(
        f'<text class="axis-label" x="{margin_left + plot_width / 2:.1f}" '
        f'y="{hist_plot_y + hist_plot_h + 36}" text-anchor="middle">{escape(x_axis_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
