"""Small geometry helpers shared by tracing, SVG export, and debug views."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any
from collections.abc import Iterable

from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from ..synthesis.models import Point


def _xml_tag(value: Any) -> str:
    return str(value or "").rsplit("}", 1)[-1].rsplit(":", 1)[-1].strip().lower()


def _svg_length(value: Any, default: float) -> float:
    match = re.match(r"\s*([-+]?[0-9]*\.?[0-9]+)", str(value or ""))
    return float(match.group(1)) if match else float(default)


def _as_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value or "").strip().lower()
    if token in {"1", "true", "yes", "on"}:
        return True
    if token in {"0", "false", "no", "off"}:
        return False
    return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _median(values: list[float]) -> float:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _quantile_sorted(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    index = (len(values) - 1) * _clamp(quantile, 0, 1)
    low, high = math.floor(index), math.ceil(index)
    return float(values[low] + (values[high] - values[low]) * (index - low))


def slot_prompt_values(slot: dict[str, Any]) -> dict[str, int]:
    x0, x1, y0, y1 = (int(slot[key]) for key in ("x0", "x1", "y0", "y1"))
    return {
        "slot_x0": x0,
        "slot_x1": x1,
        "slot_y0": y0,
        "slot_y1": y1,
        "guide_top_y": y1,
        "guide_mid_y": round((y0 + y1) / 2),
        "guide_bottom_y": y0,
    }


def _clamp_control_points(value: object, default: int = 4) -> int:
    try:
        return max(2, min(20, round(float(value))))
    except (TypeError, ValueError):
        return default


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _resample_polyline_xy(points: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    if len(points) < 2:
        return list(points)
    step, output, distance = max(0.5, float(step)), [points[0]], 0.0
    start = points[0]
    for end in points[1:]:
        length = _distance(start, end)
        while length and distance + length >= step:
            ratio = (step - distance) / length
            start = (start[0] + (end[0] - start[0]) * ratio, start[1] + (end[1] - start[1]) * ratio)
            output.append(start)
            length, distance = _distance(start, end), 0.0
        distance += length
        start = end
    if _distance(output[-1], points[-1]) > 0.25:
        output.append(points[-1])
    else:
        output[-1] = points[-1]
    return output


def _smooth_polyline_xy(points: list[tuple[float, float]], passes: int) -> list[tuple[float, float]]:
    current = list(points)
    for _ in range(max(0, int(passes))):
        if len(current) < 3:
            break
        current = [
            current[0],
            *[
                (
                    0.25 * current[i - 1][0] + 0.5 * current[i][0] + 0.25 * current[i + 1][0],
                    0.25 * current[i - 1][1] + 0.5 * current[i][1] + 0.25 * current[i + 1][1],
                )
                for i in range(1, len(current) - 1)
            ],
            current[-1],
        ]
    return current


def _catmull_path(points: list[tuple[float, float]], smoothness: float) -> str:
    if len(points) < 3:
        return " ".join([f"M {points[0][0]:.2f} {points[0][1]:.2f}", *[f"L {x:.2f} {y:.2f}" for x, y in points[1:]]])
    tension = _clamp(smoothness, 0, 1) / 6
    parts = [f"M {points[0][0]:.2f} {points[0][1]:.2f}"]
    for index in range(len(points) - 1):
        p0 = points[max(0, index - 1)]
        p1, p2 = points[index], points[index + 1]
        p3 = points[min(len(points) - 1, index + 2)]
        c1 = (p1[0] + (p2[0] - p0[0]) * tension, p1[1] + (p2[1] - p0[1]) * tension)
        c2 = (p2[0] - (p3[0] - p1[0]) * tension, p2[1] - (p3[1] - p1[1]) * tension)
        parts.append(f"C {c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {p2[0]:.2f} {p2[1]:.2f}")
    return " ".join(parts)


def _points_to_path(
    points: Iterable[Point],
    *,
    smooth: bool = False,
    smoothness: float = 0.85,
    stroke_width: float = 2.2,
    bezier_step_px: float | None = None,
    bezier_mode: str = "polyline",
    control_points: int | float | None = None,
) -> str:
    del control_points
    raw = [(float(point.x), float(point.y)) for point in points]
    if not raw:
        return ""
    if not smooth or len(raw) < 3:
        return " ".join([f"M {raw[0][0]:.2f} {raw[0][1]:.2f}", *[f"L {x:.2f} {y:.2f}" for x, y in raw[1:]]])
    step = bezier_step_px or max(0.6, min(2.0, float(stroke_width) * 0.45))
    sampled = _resample_polyline_xy(raw, step)
    sampled = _smooth_polyline_xy(sampled, max(1, round(_clamp(smoothness, 0, 1) * 3)))
    if str(bezier_mode).lower() in {"fit_cubic", "cubic", "fit", "catmull", "catmull_rom", "centripetal"}:
        return _catmull_path(sampled, smoothness)
    return " ".join([f"M {sampled[0][0]:.2f} {sampled[0][1]:.2f}", *[f"L {x:.2f} {y:.2f}" for x, y in sampled[1:]]])


def _prepare_render_strokes(strokes: list[Any], style: dict[str, Any]) -> list[dict[str, Any]]:
    """Serialize valid strokes without merging or changing their writing order."""
    ranges = {}
    metadata = {}
    stroke_metadata = {}
    for fallback, item in enumerate(style.get("char_ranges", []) or []):
        if not isinstance(item, dict):
            continue
        try:
            start, end = int(item.get("start", -1)), int(item.get("end", -1))
            char = int(item.get("index", fallback))
        except (TypeError, ValueError):
            continue
        metadata[char] = item
        ranges.update({stroke: char for stroke in range(start, end + 1)})
    for item in style.get("diagram_ranges", []) or []:
        if not isinstance(item, dict):
            continue
        try:
            start, end = int(item.get("start", -1)), int(item.get("end", -1))
        except (TypeError, ValueError):
            continue
        stroke_metadata.update({stroke: item for stroke in range(start, end + 1)})

    output = []
    for index, stroke in enumerate(strokes):
        points = [
            {"x": float(point.x), "y": float(point.y), "t": float(point.t), "p": _clamp(point.p, 0.2, 2.2)}
            for point in stroke.points
            if math.isfinite(float(point.x)) and math.isfinite(float(point.y))
        ]
        if len(points) < 2:
            continue
        char = ranges.get(index, -1)
        meta = {**metadata.get(char, {}), **stroke_metadata.get(index, {})}
        output.append(
            {
                "points": points,
                "xy": [(point["x"], point["y"]) for point in points],
                "width": max(0.1, float(meta.get("width") or stroke.width)),
                "char_idx": char,
                "stroke_idx": index,
                "color": str(meta.get("color", "") or ""),
                "kind": str(meta.get("kind", "") or ""),
                "dasharray": str(meta.get("dasharray", "") or ""),
                "dashoffset": str(meta.get("dashoffset", "") or ""),
            }
        )
    return output


Matrix = tuple[float, float, float, float, float, float]
SvgPoint = tuple[float, float]
IDENTITY: Matrix = (1, 0, 0, 1, 0, 0)


def _matrix(left: Matrix, right: Matrix) -> Matrix:
    a, b, c, d, e, f = left
    g, h, i, j, k, y = right
    return a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * y + e, b * k + d * y + f


def _point(matrix: Matrix, point: SvgPoint) -> SvgPoint:
    a, b, c, d, e, f = matrix
    return a * point[0] + c * point[1] + e, b * point[0] + d * point[1] + f


def _transform(value: str) -> Matrix:
    result = IDENTITY
    for name, body in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", value or ""):
        values = [float(item) for item in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", body, re.I)]
        kind = name.lower()
        if kind == "matrix" and len(values) >= 6:
            current: Matrix = tuple(values[:6])  # type: ignore[assignment]
        elif kind == "translate" and values:
            current = 1, 0, 0, 1, values[0], values[1] if len(values) > 1 else 0
        elif kind == "scale" and values:
            current = values[0], 0, 0, values[1] if len(values) > 1 else values[0], 0, 0
        elif kind == "rotate" and values:
            cosine, sine = math.cos(math.radians(values[0])), math.sin(math.radians(values[0]))
            current = cosine, sine, -sine, cosine, 0, 0
            if len(values) > 2:
                x, y = values[1:3]
                current = _matrix(_matrix((1, 0, 0, 1, x, y), current), (1, 0, 0, 1, -x, -y))
        elif kind == "skewx" and values:
            current = 1, 0, math.tan(math.radians(values[0])), 1, 0, 0
        elif kind == "skewy" and values:
            current = 1, math.tan(math.radians(values[0])), 0, 1, 0, 0
        else:
            continue
        result = _matrix(result, current)
    return result


def _styles(node: ET.Element, inherited: dict[str, str]) -> dict[str, str]:
    style = dict(inherited)
    style.update(
        {
            key.strip().lower(): value.strip()
            for part in str(node.get("style", "")).split(";")
            if ":" in part
            for key, value in [part.split(":", 1)]
        }
    )
    style.update(
        {
            key: str(node.get(key))
            for key in ("fill", "stroke", "stroke-width", "opacity", "display", "visibility")
            if node.get(key) is not None
        }
    )
    return style


def _curve(start: SvgPoint, controls: tuple[SvgPoint, ...], steps: int = 12) -> list[SvgPoint]:
    if len(controls) == 2:
        control, end = controls
        return [
            (
                (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t * t * end[0],
                (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t * t * end[1],
            )
            for t in (i / steps for i in range(1, steps + 1))
        ]
    first, second, end = controls
    return [
        (
            (1 - t) ** 3 * start[0] + 3 * (1 - t) ** 2 * t * first[0] + 3 * (1 - t) * t * t * second[0] + t**3 * end[0],
            (1 - t) ** 3 * start[1] + 3 * (1 - t) ** 2 * t * first[1] + 3 * (1 - t) * t * t * second[1] + t**3 * end[1],
        )
        for t in (i / steps for i in range(1, steps + 1))
    ]


def _path_contours(data: str) -> list[list[SvgPoint]]:
    pen = RecordingPen()
    try:
        parse_path(data, pen)
    except Exception:
        return []
    contours, current = [], []
    for operation, args in pen.value:
        if operation == "moveTo":
            if len(current) > 1:
                contours.append(current)
            current = [tuple(args[0])]
        elif operation == "lineTo" and current:
            current.append(tuple(args[0]))
        elif operation == "curveTo" and current:
            values = tuple(tuple(item) for item in args)
            for offset in range(0, len(values), 3):
                current.extend(_curve(current[-1], values[offset : offset + 3]))
        elif operation == "qCurveTo" and current:
            values = [tuple(item) for item in args if item is not None]
            for control, end in zip(values, values[1:]):
                current.extend(_curve(current[-1], (control, end)))
        elif operation in {"closePath", "endPath"}:
            if operation == "closePath" and current and current[-1] != current[0]:
                current.append(current[0])
            if len(current) > 1:
                contours.append(current)
            current = []
    return contours + ([current] if len(current) > 1 else [])


def _numbers(value: str) -> list[float]:
    return [float(item) for item in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", value or "", re.I)]


def _shape(node: ET.Element) -> list[list[SvgPoint]]:
    tag = _xml_tag(node.tag)
    number = lambda key, default=0.0: _svg_length(node.get(key), default)
    if tag == "path":
        return _path_contours(str(node.get("d", "")))
    if tag == "line":
        return [[(number("x1"), number("y1")), (number("x2"), number("y2"))]]
    if tag in {"polyline", "polygon"}:
        values = _numbers(str(node.get("points", "")))
        points = list(zip(values[::2], values[1::2]))
        return [points + ([points[0]] if tag == "polygon" and points else [])] if len(points) > 1 else []
    if tag == "rect":
        x, y, width, height = number("x"), number("y"), number("width"), number("height")
        return [[(x, y), (x + width, y), (x + width, y + height), (x, y + height), (x, y)]]
    if tag in {"circle", "ellipse"}:
        cx, cy = number("cx"), number("cy")
        rx = number("r") if tag == "circle" else number("rx")
        ry = number("r") if tag == "circle" else number("ry")
        return [[(cx + rx * math.cos(i * math.tau / 24), cy + ry * math.sin(i * math.tau / 24)) for i in range(25)]]
    return []


def _collect_svg_primitives(
    node: ET.Element,
    matrix: Matrix = IDENTITY,
    inherited_style: dict[str, str] | None = None,
    in_handwriting: bool = False,
    primitives: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    output = primitives if primitives is not None else []
    classes = set(str(node.get("class", "")).split())
    active = in_handwriting or bool(classes & {"handwriting", "ink", "char", "word", "diagram"})
    current, style = _matrix(matrix, _transform(str(node.get("transform", "")))), _styles(node, inherited_style or {})
    contours = [[_point(current, point) for point in contour] for contour in _shape(node)]
    if (
        contours
        and style.get("display") != "none"
        and style.get("visibility") != "hidden"
        and (active or _xml_tag(node.tag) in {"path", "line", "polyline", "polygon", "circle", "ellipse"})
    ):
        output.append({"strokes": contours, "style": style, "element": node})
    for child in node:
        if isinstance(child.tag, str):
            _collect_svg_primitives(child, current, style, active, output)
    return output


def _index(node: ET.Element) -> int | None:
    for key in ("data-char-index", "data-index", "data-i"):
        try:
            return int(float(str(node.get(key, ""))))
        except (TypeError, ValueError):
            pass
    return None


def _collect_svg_char_groups(
    node: ET.Element,
    matrix: Matrix,
    current_group: int | None,
    groups: dict[
        int,
        dict[str, Any],
    ],
    target_text: str,
) -> None:
    index = _index(node)
    if index is not None and 0 <= index < len(target_text):
        current_group = index
        fallback = target_text[index : index + 1]
        groups.setdefault(
            index,
            {
                "index": index,
                "ch": node.get("data-char", fallback),
                "label": node.get("data-label", fallback),
                "strokes": [],
            },
        )
    current = _matrix(matrix, _transform(str(node.get("transform", ""))))
    if current_group is not None:
        groups[current_group]["strokes"].extend(
            {"canvas_points": [_point(current, point) for point in contour]} for contour in _shape(node)
        )
    for child in node:
        if isinstance(child.tag, str):
            _collect_svg_char_groups(child, current, current_group, groups, target_text)


def _infer_groups(root: ET.Element, target_text: str) -> dict[int, dict[str, Any]]:
    chars = [(index, char) for index, char in enumerate(target_text) if not char.isspace()]
    contours = [stroke for item in _collect_svg_primitives(root) for stroke in item["strokes"]]
    contours.sort(key=lambda points: min(point[0] for point in points))
    groups = {index: {"index": index, "ch": char, "label": char, "strokes": []} for index, char in chars}
    if len(contours) >= len(chars) and chars:
        for position, contour in enumerate(contours):
            groups[chars[min(len(chars) - 1, position * len(chars) // len(contours))][0]]["strokes"].append(
                {"canvas_points": contour}
            )
    elif contours and chars:
        groups[chars[0][0]]["strokes"] = [{"canvas_points": contour} for contour in contours]
    return groups


def _parse_viewbox(root: ET.Element, width: float, height: float) -> tuple[float, float, float, float]:
    values = _numbers(str(root.get("viewBox", "")))
    return tuple(values[:4]) if len(values) >= 4 else (0.0, 0.0, width, height)  # type: ignore[return-value]


def _map_svg_points_to_canvas(
    points: list[SvgPoint], *, viewbox: tuple[float, float, float, float], canvas_width: float, canvas_height: float
) -> list[SvgPoint]:
    x, y, width, height = viewbox
    return [
        ((px - x) * canvas_width / max(width, 1e-6), (py - y) * canvas_height / max(height, 1e-6)) for px, py in points
    ]


def _canvas_points_to_grid(
    points: list[SvgPoint], *, canvas_width: float, canvas_height: float, grid_cols: int, grid_rows: int
) -> tuple[list[SvgPoint], list[SvgPoint]]:
    grid = [
        (
            max(1, min(grid_cols, round(1 + x / max(canvas_width, 1) * (grid_cols - 1)))),
            max(1, min(grid_rows, round(1 + (canvas_height - y) / max(canvas_height, 1) * (grid_rows - 1)))),
        )
        for x, y in points
    ]
    return grid, list(points)


def _bbox_from_points(points: list[SvgPoint]) -> tuple[float, float, float, float]:
    return (
        (
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        )
        if points
        else (0, 0, 0, 0)
    )


def _char_bbox_from_strokes(strokes: list[list[SvgPoint]]) -> tuple[float, float, float, float]:
    return _bbox_from_points([point for stroke in strokes for point in stroke])


def _times(points: list[SvgPoint]) -> list[float]:
    distances = [0.0]
    for first, second in zip(points, points[1:]):
        distances.append(distances[-1] + math.dist(first, second))
    return [value / distances[-1] for value in distances] if distances[-1] else [0.0] * len(points)


def _xml_escape(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


__all__ = [name for name in globals() if name.startswith("_") or name == "slot_prompt_values"]
