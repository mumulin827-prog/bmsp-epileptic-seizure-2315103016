"""Dependency-free SVG visualizations for the repository and report assets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def bar_chart_svg(
    path: Path,
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    ylabel: str,
    width: int = 820,
    height: int = 430,
    color: str = "#0F766E",
    value_fmt: str = "{:.1f}",
) -> None:
    margin_left, margin_right, margin_top, margin_bottom = 72, 28, 52, 76
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_value = max(values) if max(values) > 0 else 1.0
    y_max = max_value * 1.15
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial, sans-serif" font-size="18" font-weight="700" fill="#183A62">{_escape(title)}</text>',
    ]
    for tick in np.linspace(0, y_max, 5):
        y = margin_top + plot_h * (1 - tick / y_max)
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width-margin_right}" y2="{y:.1f}" stroke="#DCE3EA" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#586575">{tick:.1f}</text>'
        )
    bar_gap = 12
    bar_w = (plot_w - bar_gap * (len(values) - 1)) / max(len(values), 1)
    for i, (label, value) in enumerate(zip(labels, values)):
        bar_h = plot_h * value / y_max
        x = margin_left + i * (bar_w + bar_gap)
        y = margin_top + plot_h - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x+bar_w/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-family="Arial" font-size="11" font-weight="700" fill="#183A62">{_escape(value_fmt.format(value))}</text>'
        )
        parts.append(
            f'<text x="{x+bar_w/2:.1f}" y="{height-40}" text-anchor="middle" font-family="Arial" font-size="11" fill="#25384B">{_escape(label)}</text>'
        )
    parts.append(
        f'<text x="18" y="{margin_top+plot_h/2}" transform="rotate(-90 18 {margin_top+plot_h/2})" text-anchor="middle" font-family="Arial" font-size="12" fill="#25384B">{_escape(ylabel)}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def confusion_matrix_svg(
    path: Path,
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    title: str,
    cell: int = 96,
) -> None:
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    left, top, bottom, right = 112, 62, 76, 28
    width = left + n * cell + right
    height = top + n * cell + bottom
    max_value = max(int(matrix.max()), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700" fill="#183A62">{_escape(title)}</text>',
    ]
    for i in range(n):
        for j in range(n):
            value = int(matrix[i, j])
            intensity = value / max_value
            red = int(255 - 175 * intensity)
            green = int(255 - 95 * intensity)
            blue = int(255 - 55 * intensity)
            fill = f"rgb({red},{green},{blue})"
            x = left + j * cell
            y = top + i * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#FFFFFF" stroke-width="2"/>'
            )
            text_color = "#FFFFFF" if intensity > 0.55 else "#14293D"
            parts.append(
                f'<text x="{x+cell/2}" y="{y+cell/2+6}" text-anchor="middle" font-family="Arial" font-size="16" font-weight="700" fill="{text_color}">{value}</text>'
            )
    for i, label in enumerate(labels):
        y = top + i * cell + cell / 2 + 4
        parts.append(
            f'<text x="{left-10}" y="{y}" text-anchor="end" font-family="Arial" font-size="11" fill="#25384B">{_escape(label)}</text>'
        )
        x = left + i * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top+n*cell+20}" text-anchor="middle" font-family="Arial" font-size="11" fill="#25384B">{_escape(label)}</text>'
        )
    parts.append(
        f'<text x="{left+n*cell/2}" y="{height-18}" text-anchor="middle" font-family="Arial" font-size="12" fill="#25384B">Predicted label</text>'
    )
    parts.append(
        f'<text x="20" y="{top+n*cell/2}" transform="rotate(-90 20 {top+n*cell/2})" text-anchor="middle" font-family="Arial" font-size="12" fill="#25384B">True label</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def waveform_grid_svg(
    path: Path,
    signals: np.ndarray,
    labels: Sequence[int],
    label_names: Dict[int, str],
    sampling_hz: float,
) -> None:
    unique_labels = sorted(set(int(label) for label in labels))
    width, height = 900, 720
    left, right, top, bottom, gap = 78, 28, 42, 42, 20
    panel_h = (height - top - bottom - gap * (len(unique_labels) - 1)) / len(unique_labels)
    plot_w = width - left - right
    duration = signals.shape[1] / sampling_hz
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700" fill="#183A62">Representative EEG Segments by Class</text>',
    ]
    colors = ["#B91C1C", "#C2410C", "#0F766E", "#1D4ED8", "#6D28D9"]
    for row, label in enumerate(unique_labels):
        indices = np.flatnonzero(np.asarray(labels) == label)
        value = signals[indices[0]]
        value = (value - value.mean()) / (value.std() + 1e-12)
        y0 = top + row * (panel_h + gap)
        mid = y0 + panel_h / 2
        amp = panel_h * 0.36
        parts.append(
            f'<rect x="{left}" y="{y0:.1f}" width="{plot_w}" height="{panel_h:.1f}" fill="#F8FAFC" stroke="#DCE3EA"/>'
        )
        points = []
        for i, sample in enumerate(value):
            x = left + plot_w * i / (len(value) - 1)
            y = mid - amp * sample
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[row % len(colors)]}" stroke-width="1.6"/>'
        )
        parts.append(
            f'<text x="{left-8}" y="{mid+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" font-weight="700" fill="#25384B">{_escape(label_names.get(label, str(label)))}</text>'
        )
        parts.append(
            f'<text x="{left+plot_w-5}" y="{y0+15:.1f}" text-anchor="end" font-family="Arial" font-size="10" fill="#64748B">0–{duration:.2f} s</text>'
        )
    parts.append(
        f'<text x="{left+plot_w/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="12" fill="#25384B">Within-segment sample index (178 samples; displayed time = 1.025 s)</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def grouped_model_svg(
    path: Path,
    model_names: Sequence[str],
    binary_scores: Sequence[float],
    multiclass_scores: Sequence[float],
    title: str,
) -> None:
    width, height = 900, 460
    left, right, top, bottom = 70, 28, 58, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700" fill="#183A62">{_escape(title)}</text>',
        f'<rect x="{width-230}" y="48" width="12" height="12" fill="#0F766E"/><text x="{width-212}" y="59" font-family="Arial" font-size="11" fill="#25384B">Binary macro-F1</text>',
        f'<rect x="{width-104}" y="48" width="12" height="12" fill="#1D4ED8"/><text x="{width-86}" y="59" font-family="Arial" font-size="11" fill="#25384B">5-class macro-F1</text>',
    ]
    for tick in np.linspace(0, 1, 6):
        y = top + plot_h * (1 - tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#DCE3EA"/>'
        )
        parts.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#586575">{tick:.1f}</text>'
        )
    group_w = plot_w / len(model_names)
    bar_w = min(42, group_w * 0.26)
    for i, (name, b, m) in enumerate(zip(model_names, binary_scores, multiclass_scores)):
        center = left + group_w * (i + 0.5)
        for offset, value, color in [(-bar_w * 0.58, b, "#0F766E"), (bar_w * 0.58, m, "#1D4ED8")]:
            x = center + offset - bar_w / 2
            h = plot_h * value
            y = top + plot_h - h
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{x+bar_w/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="#25384B">{value:.3f}</text>'
            )
        parts.append(
            f'<text x="{center:.1f}" y="{height-42}" text-anchor="middle" font-family="Arial" font-size="11" fill="#25384B">{_escape(name)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
