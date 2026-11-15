from __future__ import annotations

import math
import re
from typing import Any
from collections.abc import Iterable

from .models import InkDocument
from ..utils.geometry import _clamp, _median, _quantile_sorted


def canvas_grid_metrics(
    *,
    canvas_width: float,
    canvas_height: float,
    grid_cols: int,
    grid_rows: int,
    mode: str = "fill",
) -> dict[str, float]:
    """Resolve grid origin, size, and cell metrics for debug canvas overlays."""
    cols = int(max(0, grid_cols))
    rows = int(max(0, grid_rows))
    if cols <= 1 or rows <= 1:
        return {
            "origin_x": 0.0,
            "origin_y": 0.0,
            "grid_w": 0.0,
            "grid_h": 0.0,
            "cell_w": 0.0,
            "cell_h": 0.0,
        }
    width = float(max(1.0, canvas_width))
    height = float(max(1.0, canvas_height))
    if str(mode or "fill").strip().lower() == "fill":
        return {
            "origin_x": 0.0,
            "origin_y": 0.0,
            "grid_w": width,
            "grid_h": height,
            "cell_w": max(1.0, width / float(cols)),
            "cell_h": max(1.0, height / float(rows)),
        }
    cell = max(1.0, min(width / float(cols), height / float(rows)))
    grid_w = cell * float(cols)
    grid_h = cell * float(rows)
    return {
        "origin_x": (width - grid_w) * 0.5,
        "origin_y": (height - grid_h) * 0.5,
        "grid_w": grid_w,
        "grid_h": grid_h,
        "cell_w": cell,
        "cell_h": cell,
    }


def canvas_grid_line_segments(
    metrics: dict[str, float],
    *,
    grid_cols: int,
    grid_rows: int,
    square_tiles: bool = False,
    tile_px: float = 12.0,
) -> list[dict[str, float | str]]:
    """Return vertical/horizontal grid guide segments in canvas coordinates."""
    origin_x = float(metrics.get("origin_x", 0.0) or 0.0)
    origin_y = float(metrics.get("origin_y", 0.0) or 0.0)
    grid_w = float(metrics.get("grid_w", 0.0) or 0.0)
    grid_h = float(metrics.get("grid_h", 0.0) or 0.0)
    cell_w = float(metrics.get("cell_w", 0.0) or 0.0)
    cell_h = float(metrics.get("cell_h", 0.0) or 0.0)
    if grid_w <= 0.0 or grid_h <= 0.0:
        return []

    segments: list[dict[str, float | str]] = []
    if square_tiles:
        step = max(2.0, min(64.0, float(tile_px or 12.0)))
        x = origin_x
        while x <= origin_x + grid_w + 1e-6:
            segments.append({"axis": "x", "x1": x, "y1": origin_y, "x2": x, "y2": origin_y + grid_h})
            x += step
        y = origin_y
        while y <= origin_y + grid_h + 1e-6:
            segments.append({"axis": "y", "x1": origin_x, "y1": y, "x2": origin_x + grid_w, "y2": y})
            y += step
        return segments

    for gx in range(1, int(grid_cols) + 1):
        x = origin_x + (gx - 0.5) * cell_w
        segments.append({"axis": "x", "x1": x, "y1": origin_y, "x2": x, "y2": origin_y + grid_h})
    for gy in range(1, int(grid_rows) + 1):
        y = origin_y + (int(grid_rows) - gy + 0.5) * cell_h
        segments.append({"axis": "y", "x1": origin_x, "y1": y, "x2": origin_x + grid_w, "y2": y})
    return segments


def guide_line_segments(
    bands: Iterable[dict[str, float]],
    *,
    x0: float,
    x1: float,
) -> list[dict[str, float | str]]:
    """Expand guide bands into top, middle, and bottom horizontal guide lines."""
    lines: list[dict[str, float | str]] = []
    for band in bands:
        try:
            top_y = float(band.get("top_y", 0.0))
            bottom_y = float(band.get("bottom_y", 0.0))
        except Exception:
            continue
        if bottom_y < top_y:
            top_y, bottom_y = bottom_y, top_y
        mid_value = band.get("mid_y", None)
        try:
            mid_y = (
                float(mid_value)
                if mid_value is not None and math.isfinite(float(mid_value))
                else top_y + ((bottom_y - top_y) * 0.5)
            )
        except Exception:
            mid_y = top_y + ((bottom_y - top_y) * 0.5)
        lines.extend(
            [
                {"kind": "top", "x1": float(x0), "y1": top_y, "x2": float(x1), "y2": top_y},
                {"kind": "mid", "x1": float(x0), "y1": mid_y, "x2": float(x1), "y2": mid_y},
                {"kind": "bottom", "x1": float(x0), "y1": bottom_y, "x2": float(x1), "y2": bottom_y},
            ]
        )
    return lines


def debug_guide_top_bottom(
    doc: InkDocument,
    *,
    origin_y: float,
    grid_h: float,
    style: dict[str, Any],
) -> tuple[float, float]:
    """Derive top/bottom handwriting guide lines from slots or stroke geometry."""
    try:
        raw_slots = style.get("char_slots", []) if isinstance(style, dict) else []
        grid_rows = int(style.get("grid_rows", 0) or 0) if isinstance(style, dict) else 0
    except Exception:
        raw_slots = []
        grid_rows = 0
    if isinstance(raw_slots, list) and raw_slots and grid_h > 0.0 and grid_rows > 1:
        cell_h = max(1.0, float(grid_h) / float(grid_rows))
        tops: list[float] = []
        bottoms: list[float] = []
        heights: list[float] = []
        for entry in raw_slots:
            if not isinstance(entry, dict):
                continue
            try:
                y0 = int(entry.get("y0", 1))
                y1 = int(entry.get("y1", 1))
            except Exception:
                continue
            y0 = max(1, min(grid_rows, y0))
            y1 = max(1, min(grid_rows, y1))
            if y1 < y0:
                y0, y1 = y1, y0
            py_top = float(origin_y + (grid_rows - y1) * cell_h)
            py_bottom = float(origin_y + (grid_rows - y0 + 1) * cell_h)
            tops.append(py_top)
            bottoms.append(py_bottom)
            heights.append(max(1.0, py_bottom - py_top))
        if tops and bottoms:
            top = float(min(tops))
            core_bottoms = list(bottoms)
            if len(bottoms) >= 3 and len(heights) == len(bottoms):
                med_h = float(_quantile_sorted(sorted(float(v) for v in heights), 0.5))
                filtered = [float(b) for b, h in zip(bottoms, heights) if float(h) <= float(med_h * 1.35)]
                if len(filtered) >= 2:
                    core_bottoms = filtered
            bottom = float(
                _quantile_sorted(sorted(float(v) for v in core_bottoms), 0.68 if len(core_bottoms) >= 4 else 0.80)
            )
            min_y = float(origin_y + 2.0)
            max_y = float(origin_y + grid_h - 2.0)
            if bottom > max_y:
                overflow = float(bottom - max_y)
                bottom -= overflow
                top -= overflow
            if top < min_y:
                under = float(min_y - top)
                top += under
                bottom += under
            top = _clamp(top, min_y, max_y - 3.0)
            bottom = _clamp(bottom, top + 2.0, max_y)
            return float(top), float(bottom)

    y_mins: list[float] = []
    y_maxs: list[float] = []
    for stroke in doc.strokes:
        ys = [float(p.y) for p in stroke.points if math.isfinite(float(p.y))]
        if ys:
            y_mins.append(float(min(ys)))
            y_maxs.append(float(max(ys)))

    if y_mins and y_maxs:
        top = float(min(y_mins))
        y_max_core = float(max(y_maxs))
        if len(y_maxs) >= 4:
            sorted_y = sorted(float(v) for v in y_maxs)
            med = _median(sorted_y)
            abs_dev = sorted(abs(float(v) - med) for v in sorted_y)
            mad = _quantile_sorted(abs_dev, 0.5) if abs_dev else 0.0
            if mad > 1e-8:
                upper = float(med + (2.5 * mad))
                core = [v for v in sorted_y if v <= upper]
                y_max_core = float(core[-1]) if len(core) >= 2 else float(_quantile_sorted(sorted_y, 0.68))
            else:
                y_max_core = float(_quantile_sorted(sorted_y, 0.68))
        bottom = float(y_max_core)
    else:
        font_size = max(12.0, float(style.get("font_size", 60.0) or 60.0))
        area_h = float(grid_h if grid_h > 0.0 else doc.canvas_height)
        span = max(20.0, min(area_h * 0.58, font_size * 0.78))
        top_local = max(10.0, min(area_h - span - 8.0, font_size * 0.68))
        bottom_local = top_local + span
        top = float(origin_y + top_local) if grid_h > 0.0 else float(top_local)
        bottom = float(origin_y + bottom_local) if grid_h > 0.0 else float(bottom_local)

    min_y = float(origin_y + 2.0) if grid_h > 0.0 else 2.0
    max_y = float(origin_y + grid_h - 2.0) if grid_h > 0.0 else float(max(4, doc.canvas_height - 2))
    if bottom > max_y:
        overflow = float(bottom - max_y)
        bottom -= overflow
        top -= overflow
    if top < min_y:
        under = float(min_y - top)
        top += under
        bottom += under
    top = _clamp(top, min_y, max_y - 3.0)
    bottom = _clamp(bottom, top + 2.0, max_y)
    return float(top), float(bottom)


def source_svg_element_y_values(elem: dict[str, Any]) -> list[float]:
    elem_type = str(elem.get("type", "path") or "path").strip().lower()
    values: list[float] = []
    if elem_type == "path":
        nums = [float(token) for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(elem.get("d", "") or ""))]
        return [float(v) for v in nums[1::2] if math.isfinite(float(v))]
    if elem_type in {"circle", "ellipse"}:
        try:
            cy = float(elem.get("cy", 0.0) or 0.0)
            radius = float(elem.get("r", elem.get("ry", 0.0)) or 0.0)
        except Exception:
            return []
        return [cy - radius, cy + radius]
    if elem_type == "line":
        for key in ("y1", "y2"):
            try:
                values.append(float(elem.get(key, 0.0) or 0.0))
            except Exception:
                pass
        return values
    if elem_type == "rect":
        try:
            y = float(elem.get("y", 0.0) or 0.0)
            h = float(elem.get("height", 0.0) or 0.0)
        except Exception:
            return []
        return [y, y + h]
    if elem_type in {"polyline", "polygon"}:
        nums = [
            float(token) for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(elem.get("points", "") or ""))
        ]
        return [float(v) for v in nums[1::2] if math.isfinite(float(v))]
    return []


def source_svg_guide_bands(
    source_elements: list[dict[str, Any]],
    char_slots: list[dict[str, Any]],
    *,
    grid_h: float,
    origin_y: float,
) -> list[dict[str, float]]:
    """Derive guide bands from source SVG path geometry."""
    if not source_elements:
        return []
    line_by_index: dict[int, int] = {}
    for entry in list(char_slots or []):
        if not isinstance(entry, dict):
            continue
        try:
            line_by_index[int(entry.get("index", -1))] = int(entry.get("line", 0))
        except Exception:
            continue

    grouped: dict[int, list[tuple[float, float]]] = {}
    for char_data in source_elements:
        if not isinstance(char_data, dict):
            continue
        try:
            char_idx = int(char_data.get("char_index", -1))
        except Exception:
            char_idx = -1
        y_values: list[float] = []
        for elem in list(char_data.get("elements", []) or []):
            if isinstance(elem, dict):
                y_values.extend(source_svg_element_y_values(elem))
        y_values = [float(v) for v in y_values if math.isfinite(float(v))]
        if not y_values:
            continue
        grouped.setdefault(int(line_by_index.get(char_idx, 0)), []).append((float(min(y_values)), float(max(y_values))))

    min_y = float(origin_y + 2.0)
    max_y = float(origin_y + grid_h - 2.0) if grid_h > 0.0 else float("inf")
    bands: list[dict[str, float]] = []
    for line_idx in sorted(grouped.keys()):
        spans = grouped.get(line_idx, [])
        if not spans:
            continue
        tops = sorted(float(top) for top, _ in spans)
        bottoms = [float(bottom) for _, bottom in spans]
        heights = [max(1.0, float(bottom) - float(top)) for top, bottom in spans]
        top_y = float(_quantile_sorted(tops, 0.05 if len(tops) >= 4 else 0.0))
        core_bottoms = list(bottoms)
        if len(bottoms) >= 3 and len(heights) == len(bottoms):
            med_h = float(_quantile_sorted(sorted(float(v) for v in heights), 0.5))
            filtered = [
                float(bottom) for bottom, height in zip(bottoms, heights) if float(height) <= float(med_h * 1.55)
            ]
            if len(filtered) >= 2:
                core_bottoms = filtered
        bottom_y = float(_quantile_sorted(sorted(core_bottoms), 0.80 if len(core_bottoms) >= 4 else 0.85))
        if max_y < float("inf"):
            top_y = _clamp(top_y, min_y, max_y - 3.0)
            bottom_y = _clamp(bottom_y, top_y + 2.0, max_y)
        bands.append({"top_y": float(top_y), "bottom_y": float(bottom_y)})
    return bands


__all__ = [
    "canvas_grid_line_segments",
    "canvas_grid_metrics",
    "debug_guide_top_bottom",
    "guide_line_segments",
    "source_svg_element_y_values",
    "source_svg_guide_bands",
]
