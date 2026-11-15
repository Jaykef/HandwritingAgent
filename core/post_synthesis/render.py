"""Render handwriting documents, debug overlays, and output artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..synthesis.canvas import (
    canvas_grid_line_segments,
    canvas_grid_metrics,
    debug_guide_top_bottom,
    guide_line_segments,
    source_svg_guide_bands,
)
from ..synthesis.models import InkDocument
from ..utils.geometry import _as_bool, _prepare_render_strokes
from ..utils.tools import _safe_color, to_svg


def _line(segment: dict[str, Any], color: str, opacity: float, dash: str = "") -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{float(segment["x1"]):.2f}" y1="{float(segment["y1"]):.2f}" '
        f'x2="{float(segment["x2"]):.2f}" y2="{float(segment["y2"]):.2f}" '
        f'stroke="{color}" stroke-width="0.8" stroke-opacity="{opacity:.2f}"{dashed}/>'
    )


def _grid(style: dict[str, Any], width: float, height: float) -> tuple[dict[str, float], list[str]]:
    cols, rows = int(style.get("grid_cols", 0) or 0), int(style.get("grid_rows", 0) or 0)
    metrics = canvas_grid_metrics(
        canvas_width=width,
        canvas_height=height,
        grid_cols=cols,
        grid_rows=rows,
        mode=str(style.get("debug_grid_mode", "fill") or "fill"),
    )
    if cols < 2 or rows < 2:
        return metrics, []
    segments = canvas_grid_line_segments(
        metrics,
        grid_cols=cols,
        grid_rows=rows,
        square_tiles=_as_bool(style.get("debug_grid_square_tiles", False)),
        tile_px=float(style.get("debug_grid_tile_px", 12) or 12),
    )
    return metrics, [_line(segment, "#75a7bd", 0.22) for segment in segments]


def _guides(doc: InkDocument, style: dict[str, Any], metrics: dict[str, float]) -> list[str]:
    if not _as_bool(style.get("debug_guide_lines", True), True):
        return []
    origin_y = float(metrics.get("origin_y", 0) or 0)
    grid_h = float(metrics.get("grid_h", 0) or 0) or float(doc.canvas_height)
    slots = [item for item in style.get("char_slots", []) if isinstance(item, dict)]
    source = [item for item in style.get("source_svg_char_elements", []) if isinstance(item, dict)]
    bands = source_svg_guide_bands(source, slots, grid_h=grid_h, origin_y=origin_y)
    if not bands:
        top, bottom = debug_guide_top_bottom(doc, origin_y=origin_y, grid_h=grid_h, style=style)
        bands = [{"top_y": top, "mid_y": top + (bottom - top) / 2, "bottom_y": bottom}]
    x0 = float(metrics.get("origin_x", 0) or 0)
    x1 = x0 + (float(metrics.get("grid_w", 0) or 0) or float(doc.canvas_width))
    colors = {"top": "#d45555", "mid": "#d59b35", "bottom": "#3f78bd"}
    return [
        _line(item, colors.get(str(item.get("kind")), "#3f78bd"), 0.75, "5 4")
        for item in guide_line_segments(bands, x0=x0, x1=x1)
    ]


def _slots(style: dict[str, Any], metrics: dict[str, float]) -> list[str]:
    if not _as_bool(style.get("debug_slot_boxes", False)):
        return []
    cols, rows = max(1, int(style.get("grid_cols", 1) or 1)), max(1, int(style.get("grid_rows", 1) or 1))
    cell_w, cell_h = float(metrics.get("cell_w", 0) or 0), float(metrics.get("cell_h", 0) or 0)
    ox, oy, output = float(metrics.get("origin_x", 0) or 0), float(metrics.get("origin_y", 0) or 0), []
    for slot in (item for item in style.get("char_slots", []) if isinstance(item, dict)):
        try:
            x0, x1 = sorted((int(slot.get("x0", 1)), int(slot.get("x1", 1))))
            y0, y1 = sorted((int(slot.get("y0", 1)), int(slot.get("y1", 1))))
        except (TypeError, ValueError):
            continue
        x, y = ox + (max(1, x0) - 1) * cell_w, oy + (rows - min(rows, y1)) * cell_h
        width, height = (
            max(cell_w, (min(cols, x1) - max(1, x0) + 1) * cell_w),
            max(cell_h, (min(rows, y1) - max(1, y0) + 1) * cell_h),
        )
        output.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="none" stroke="#2b8f68" stroke-width="1" stroke-opacity="0.65"/>'
        )
    return output


def to_svg_debug_overlay(doc: InkDocument, bg: str = "white") -> str:
    svg = to_svg(doc, bg=bg)
    metrics, grid = _grid(dict(doc.style or {}), float(doc.canvas_width), float(doc.canvas_height))
    overlay = [*grid, *_guides(doc, doc.style, metrics), *_slots(doc.style, metrics)]
    return (
        svg
        if not overlay
        else svg.rsplit("</svg>", 1)[0]
        + '<g class="debug-overlay" pointer-events="none">'
        + "".join(overlay)
        + "</g></svg>"
    )


def _refresh(path: str | Path) -> None:
    try:
        if Path(path).exists():
            os.utime(path, None)
    except OSError:
        pass


def save_document_json(doc: InkDocument, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc.to_dict(), indent=2), encoding="utf-8")
    _refresh(path)


def save_svg_text(svg_text: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg_text, encoding="utf-8")
    _refresh(path)


def save_debug_svg(doc: InkDocument, path: str | Path, bg: str = "white") -> None:
    save_svg_text(to_svg_debug_overlay(doc, bg=bg), path)


def save_png(doc: InkDocument, png_path: str | Path) -> None:
    path = Path(png_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (doc.canvas_width, doc.canvas_height), "white")
    draw = ImageDraw.Draw(image)
    style = doc.style if isinstance(doc.style, dict) else {}
    default = _safe_color(str(style.get("text_color", "black")))
    for item in _prepare_render_strokes(list(doc.strokes), style):
        points = [(float(point.get("x", 0)), float(point.get("y", 0))) for point in item.get("points", [])]
        if len(points) < 2:
            continue
        color = _safe_color(str(item.get("color", "") or default), default)
        if _as_bool(style.get("solid_fill")) and len(points) >= 3:
            draw.polygon(points, fill=color)
        else:
            draw.line(points, fill=color, width=max(1, round(float(item.get("width", 1) or 1))), joint="curve")
    image.save(path)
    _refresh(path)


__all__ = [
    "save_debug_svg",
    "save_document_json",
    "save_png",
    "save_svg_text",
    "to_svg",
    "to_svg_debug_overlay",
]
