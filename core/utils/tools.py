"""SVG serialization tools"""

from __future__ import annotations

import base64
import io
import math
import re
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageFont
from ..synthesis.models import InkDocument, Point, normalize_style
from .geometry import _as_bool, _clamp_control_points, _points_to_path, _prepare_render_strokes

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_FONT_SPECS = {
    "gauntly": ("GauntlyRegular-nRoOJ.ttf", 60, 0.7, 2, 0.74, -2.6),
    "einstein": ("Einstein.ttf", 60, 0.7, 2, 0.74, -2.6),
    "plain_sans": (
        next(
            (
                str(p)
                for p in (
                    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
                    Path("/System/Library/Fonts/Helvetica.ttc"),
                )
                if p.exists()
            ),
            "GauntlyRegular-nRoOJ.ttf",
        ),
        60,
        0.7,
        2,
        0.76,
        0,
    ),
    "yrdzst_extralight": ("YRDZST-Extralight.ttf", 58, 2, 5, 0.92, 0),
    "fzkai_z03_regular": ("FZKai-Z03-Regular.ttf", 50, 2, 5, 0.92, 0),
    "hanyi_senty_garden": ("HanyiSentyGarden.ttf", 60, 2, 6, 0.92, 0),
    "pecita_book": ("Pecita.otf", 60, 1.5, 5, 0.90, 0),
    "brotherland_signature": ("BrotherlandSignatureBold.otf", 60, 1, 2, 0.90, 0),
    "darlington_demo": ("DarlingtonDemo.ttf", 58, 1, 3, 0.88, 0),
    "halimun": ("Halimun.ttf", 36, 0.7, 2.5, 0.82, 0),
    "skeetch": ("emerald/fonts/type1/emerald/fskmw.pfb", 60, 1.2, 2, 0.90, 0),
    "tall_paul": ("emerald/fonts/type1/emerald/ftpmw.pfb", 60, 1.1, 2, 0.88, 0),
    "sujie": ("Sujie.otf", 60, 2, 4, 0.92, 0),
    "hanyi_senty_snow_mountain": ("HanyiSentySnowMountain.ttf", 60, 2, 5, 0.92, 0),
    "my_handwriting": ("MyHandwriting.ttf", 60, 1, 4, 0.92, 0),
}


def resolve_style_preset(glyph_style: str) -> dict[str, Any]:
    key = str(glyph_style or "").strip().lower()
    if key not in _FONT_SPECS:
        raise ValueError(f"Unsupported glyph_style: {glyph_style!r}")
    filename, size, spacing, width, spacing_mul, slant = _FONT_SPECS[key]
    path = Path(filename) if Path(filename).is_absolute() else FONT_DIR / filename
    return {
        "source": "font",
        "font_path": str(path),
        "solid_fill": True,
        "font_size": float(size),
        "letter_spacing": float(spacing),
        "trace_width": float(width),
        "speed": 10.0,
        "variant_scale": 1.0,
        "entry_pull": 0.016 if slant else 0.0,
        "exit_pull": 0.022 if slant else 0.0,
        "slant_delta": float(slant),
        "spacing_mul": float(spacing_mul),
    }


def wrap_font_source_text(text: str, _style: dict[str, Any], **_: Any) -> str:
    return "\n".join(line.rstrip() for line in str(text or "").split("\n"))


def render_font_sample(text: str, style: dict[str, Any]) -> dict[str, str] | None:
    value = str(text or "").strip()
    if not value:
        return None
    preset = resolve_style_preset(str(style.get("sample_font") or style.get("glyph_style") or "einstein"))
    size = max(8, round(float(style.get("font_size") or preset["font_size"])))
    try:
        font = ImageFont.truetype(preset["font_path"], size)
    except OSError:
        font = ImageFont.load_default()
    box = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), value, font=font)
    pad = max(8, size // 3)
    image = Image.new("RGB", (max(1, box[2] - box[0] + 2 * pad), max(1, box[3] - box[1] + 2 * pad)), "white")
    try:
        color = ImageColor.getrgb(str(style.get("stroke_color") or style.get("text_color") or "#000000"))
    except ValueError:
        color = (0, 0, 0)
    ImageDraw.Draw(image).text((pad - box[0], pad - box[1]), value, fill=color, font=font)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "type": "image/png"}


def _num(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_color(color: str | None, fallback: str = "black") -> str:
    value = (color or "").strip()
    return value if re.fullmatch(r"#[\da-fA-F]{3}(?:[\da-fA-F]{3})?|[a-zA-Z]{3,20}", value) else fallback


def _attrs(values: dict[str, Any], skip: tuple[str, ...] = ("type",)) -> str:
    return " ".join(
        f'{key}="{escape(str(value), quote=True)}"'
        for key, value in values.items()
        if key not in skip and value is not None and str(value).strip()
    )


def _classes(elem: dict[str, Any]) -> set[str]:
    return {token.lower() for token in str(elem.get("class", "")).split() if token}


def _has_stroke(attrs: dict[str, Any]) -> bool:
    style = str(attrs.get("style", "")).lower()
    if re.search(r"(?:^|;)\s*stroke\s*:\s*(?!none\b)[^;]+", style):
        return True
    classes = _classes(attrs)
    ink_classes = {"handwriting", "char", "diagram-ink", "guideline", "margin-line", "page-column-divider"}
    return bool(classes & ink_classes) or any(token.startswith("ink-") for token in classes)


def _set_style(style: str, prop: str, value: str) -> str:
    raw = str(style or "").strip()
    pattern = re.compile(rf"(^|;)\s*{re.escape(prop)}\s*:\s*[^;]*", re.I)
    if pattern.search(raw):
        return pattern.sub(lambda match: f"{match.group(1)} {prop}: {value}", raw).strip()
    return f"{raw}{'' if not raw or raw.endswith(';') else ';'} {prop}: {value}".strip()


def _emit_element(
    lines: list[str],
    char: int,
    elem: dict[str, Any],
    count: int,
    color: str,
    width: str,
    force_color: bool = False,
    force_width: bool = False,
) -> int:
    if _classes(elem) & {"paper-fill", "background-fill", "paper"}:
        return count
    kind = str(elem.get("type", "path") or "path").lower()
    allowed = {"path", "circle", "ellipse", "line", "rect", "polyline", "polygon", "image"}
    if kind not in allowed or (kind == "path" and not str(elem.get("d", "")).strip()):
        return count

    attrs = dict(elem)
    styled = bool(str(attrs.get("class", "")).strip() or str(attrs.get("style", "")).strip())
    line_shape = kind in {"path", "line", "polyline"} or (char < 0 and kind in {"circle", "ellipse", "rect"})
    if line_shape and not styled and not attrs.get("stroke") and not attrs.get("fill"):
        attrs.update({"stroke": color, "stroke-width": attrs.get("stroke-width") or width})
    stroke = str(attrs.get("stroke", "")).strip().lower()
    effective_stroke = bool((stroke and stroke != "none") or (not stroke and _has_stroke(attrs)))
    if line_shape and "fill" not in attrs and (not styled or effective_stroke):
        attrs["fill"] = "none"
    if kind == "path" and effective_stroke:
        attrs.setdefault("stroke-linecap", "round")
        attrs.setdefault("stroke-linejoin", "round")
    if force_color and effective_stroke:
        attrs["stroke"] = color
        attrs["style"] = _set_style(str(attrs.get("style", "")), "stroke", color)
    if force_width and effective_stroke:
        attrs["stroke-width"] = width
        attrs["style"] = _set_style(str(attrs.get("style", "")), "stroke-width", width)

    count += 1
    common = f'id="s{count}_1" data-char-index="{char}" data-stroke-index="{count - 1}" data-run-index="0"'
    lines.append(f"<{kind} {common} {_attrs(attrs)}/>")
    return count


def _skew(angle: float, cx: float, cy: float) -> list[str]:
    if abs(angle) <= 0.01:
        return []
    return [f"translate({cx:.2f},{cy:.2f})", f"skewX({angle:.2f})", f"translate({-cx:.2f},{-cy:.2f})"]


def _images(style: dict[str, Any]) -> list[str]:
    output = []
    for index, item in enumerate(style.get("embedded_images", []) or [], 1):
        if not isinstance(item, dict) or not item.get("href"):
            continue
        attrs = {
            "id": f"embedded-image-{index}",
            "x": item.get("x", 0),
            "y": item.get("y", 0),
            "width": item.get("width", 0),
            "height": item.get("height", 0),
            "preserveAspectRatio": item.get("preserveAspectRatio", "none"),
            "xlink:href": item["href"],
        }
        for source, target in (("char_index", "data-char-index"), ("order", "data-embed-order")):
            if str(item.get(source, "")).strip():
                attrs[target] = item[source]
        for name in ("transform", "opacity"):
            if str(item.get(name, "")).strip():
                attrs[name] = item[name]
        output.append(f"<image {_attrs(attrs, ())}/>")
    return output


def _defs(text: str) -> str:
    return re.sub(
        r"\.(?:paper-fill|background-fill|paper)(?![\w-])\s*\{[\s\S]*?\}\s*",
        "",
        str(text or "").strip(),
        flags=re.I,
    )


def _pressure_runs(points: list[Point], base: float) -> list[tuple[list[Point], float]]:
    if len(points) < 2:
        return []
    pressure = [max(0.35, min(2.1, point.p)) for point in points]
    if max(pressure) - min(pressure) > 0.12:
        # SVG strokes have one width each. Split only pressure-changing spans so a
        # brush taper remains visible instead of averaging into a uniform stroke.
        output: list[tuple[list[Point], float]] = []
        for start, end, a, b in zip(points, points[1:], pressure, pressure[1:]):
            steps = max(1, min(6, round(abs(b - a) * 4)))
            for index in range(steps):
                left, right = index / steps, (index + 1) / steps
                def point_at(ratio: float) -> Point:
                    return Point(
                        start.x + (end.x - start.x) * ratio,
                        start.y + (end.y - start.y) * ratio,
                        start.t + (end.t - start.t) * ratio,
                        a + (b - a) * ratio,
                    )
                run = [point_at(left), point_at(right)]
                output.append((run, base * (run[0].p + run[1].p) / 2))
        return output
    widths = [
        max(0.1, base * 0.5 * (a + b)) for a, b in zip(pressure, pressure[1:])
    ]
    tolerance = max(0.35, base * 0.14)
    if max(widths) - min(widths) <= tolerance:
        return [(points, sum(widths) / len(widths))]
    runs, run_points, run_widths = [], points[:2], widths[:1]
    for index, width in enumerate(widths[1:], 1):
        if abs(width - sum(run_widths) / len(run_widths)) <= tolerance:
            run_points.append(points[index + 1])
            run_widths.append(width)
        else:
            runs.append((run_points, sum(run_widths) / len(run_widths)))
            run_points, run_widths = [run_points[-1], points[index + 1]], [width]
    runs.append((run_points, sum(run_widths) / len(run_widths)))
    merged: list[tuple[list[Point], float]] = []
    for run_points, width in runs:
        if merged and (len(run_points) <= 3 or abs(width - merged[-1][1]) <= tolerance * 0.7):
            previous, old_width = merged[-1]
            merged[-1] = (previous + run_points[1:], (old_width + width) / 2)
        else:
            merged.append((run_points, width))
    return merged or [(points, base)]


def _options(style: dict[str, Any]) -> dict[str, Any]:
    step = style.get("bezier_step_px")
    try:
        step = None if step is None else float(step)
    except (TypeError, ValueError):
        step = None
    return {
        "smooth": _as_bool(style.get("bezier_enabled")),
        "smoothness": _num(style.get("bezier_smoothness"), 0.92),
        "bezier_step_px": step,
        "bezier_mode": str(style.get("bezier_mode", "polyline") or "polyline"),
        "control_points": _clamp_control_points(style.get("control_points", 4), default=4),
    }


def _stroke_markup(item: dict[str, Any], path_id: int, color: str, solid: bool, options: dict[str, Any]) -> list[str]:
    raw = list(item.get("points", []))
    if len(raw) < 2:
        return []
    points = [Point(_num(p.get("x"), 0), _num(p.get("y"), 0), _num(p.get("t"), 0), _num(p.get("p"), 1)) for p in raw]
    char, stroke, base = (
        int(item.get("char_idx", -1)),
        int(item.get("stroke_idx", path_id - 1)),
        _num(item.get("width"), 1),
    )
    dash = f' stroke-dasharray="{escape(str(item.get("dasharray") or ""), quote=True)}"' if item.get("dasharray") else ""
    offset = f' stroke-dashoffset="{escape(str(item.get("dashoffset") or ""), quote=True)}"' if item.get("dashoffset") else ""
    variable_pressure = max(point.p for point in points) - min(point.p for point in points) > 0.12
    if solid:
        path = _points_to_path(points, stroke_width=base, **options)
        return (
            [
                f'<path id="s{path_id}_1" data-char-index="{char}" data-stroke-index="{stroke}" data-run-index="0" d="{path}" fill="{color}" stroke="none"/>'
            ]
            if path
            else []
        )
    output = []
    for run, (run_points, width) in enumerate(_pressure_runs(points, base), 1):
        path = _points_to_path(run_points, stroke_width=width, **options)
        if path:
            pressure = width / max(base, 0.1)
            output.append(
                f'<path id="s{path_id}_{run}" data-char-index="{char}" data-stroke-index="{stroke}" data-run-index="{run - 1}" data-pressure-scale="{pressure:.4f}" data-pressure-variable="{int(variable_pressure)}" d="{path}" stroke="{color}" stroke-width="{width:.2f}" fill="none" stroke-linecap="round" stroke-linejoin="round"{dash}{offset}/>'
            )
    return output


def _left_trim(elements: list[dict[str, Any]], viewbox: list[Any]) -> float:
    if len(viewbox) != 4:
        return 0.0
    xs = []
    for group in elements:
        for elem in group.get("elements", []) or []:
            xs.extend(
                _num(value, float("inf")) for value in re.findall(r"[ML]\s*([-+]?\d*\.?\d+)", str(elem.get("d", "")))
            )
            if elem.get("cx") is not None:
                xs.append(_num(elem["cx"], float("inf")))
    margin = (min(xs) if xs else _num(viewbox[0], 0)) - _num(viewbox[0], 0)
    return margin * 0.7 if margin > 10 else 0.0


def _boxes(style: dict[str, Any]) -> dict[int, tuple[float, float, float, float]]:
    output = {}
    for item in style.get("debug_char_boxes_px", []) or []:
        if not isinstance(item, dict):
            continue
        index = int(_num(item.get("index"), -1))
        box = tuple(_num(item.get(key), 0) for key in ("x0", "x1", "y0", "y1"))
        if index >= 0 and box[1] > box[0] and box[3] > box[2]:
            output[index] = box
    return output


def _source_markup(
    doc: InkDocument,
    style: dict[str, Any],
    lines: list[str],
    elements: list[dict[str, Any]],
    extras: list[dict[str, Any]],
    viewbox: list[Any],
    exact: bool,
    color: str,
    solid: bool,
    options: dict[str, Any],
) -> None:
    skew, width = _num(style.get("skew_x"), 0), f"{_num(style.get('stroke_width'), 2.2):.2f}"
    force_width = _num(style.get("stroke_width_user_set"), 0) >= 0.5
    force_color = _num(style.get("text_color_user_set"), 0) >= 0.5
    font, original_font = max(1, _num(style.get("font_size"), 60)), _num(style.get("source_original_font_size"), 0)
    text_only = exact and (_as_bool(style.get("diagram_mode")) or bool(extras))
    char_scale = font / original_font if text_only and original_font > 1 and abs(font - original_font) > 0.5 else 1.0
    letter_delta = (
        0.0 if exact else _num(style.get("letter_spacing"), 0) - _num(style.get("source_original_letter_spacing"), 0)
    )
    font_scale = font / original_font if not exact and original_font > 1 and abs(font - original_font) > 0.5 else 1.0
    trim = 0.0 if exact else _left_trim(elements, viewbox)
    if len(viewbox) == 4:
        x, y, width_value, height_value = (_num(value, 0) for value in viewbox)
        cx, cy = x + width_value / 2, y + height_value / 2
    else:
        cx, cy = doc.canvas_width / 2, doc.canvas_height / 2
    transforms = (
        []
        if exact
        else ([f"translate({-trim:.2f},0)"] if trim > 0.5 else [])
        + ([f"scale({font_scale:.4f})"] if abs(font_scale - 1) > 0.005 else [])
    ) + _skew(skew, cx, cy)
    if transforms:
        lines.append(f'<g transform="{" ".join(transforms)}">')

    counter = 0

    def emit(char: int, elem: dict[str, Any], allow_color: bool = True) -> None:
        nonlocal counter
        counter = _emit_element(lines, char, elem, counter, color, width, force_color and allow_color, force_width)

    for elem in extras:
        if isinstance(elem, dict):
            emit(-1, elem, not text_only)

    if exact:
        groups: dict[int, list[dict[str, Any]]] = {}
        for group in elements:
            index = int(group.get("char_index", -1))
            if index >= 0:
                groups.setdefault(index, []).extend(group.get("elements", []) or [])
        boxes, emitted = _boxes(style), set()

        def emit_char(index: int) -> None:
            box = boxes.get(index)
            scaled = abs(char_scale - 1) > 0.005 and box is not None
            if scaled:
                center, baseline = (box[0] + box[1]) / 2, box[3]
                lines.append(
                    f'<g transform="translate({center:.2f},{baseline:.2f}) scale({char_scale:.4f}) translate({-center:.2f},{-baseline:.2f})">'
                )
            for elem in groups.get(index, []):
                emit(index, elem)
            if scaled:
                lines.append("</g>")

        for item in _prepare_render_strokes(list(doc.strokes), style):
            index = int(item.get("char_idx", -1))
            if index in groups:
                if index not in emitted:
                    emit_char(index)
                    emitted.add(index)
                continue
            markup = _stroke_markup(item, counter + 1, color, solid, options)
            if markup:
                counter += 1
                lines.extend(markup)
        for index in sorted(set(groups) - emitted):
            emit_char(index)
    else:
        shift, previous = 0.0, -1
        for group in sorted(elements, key=lambda value: int(value.get("char_index", 0))):
            index = int(group.get("char_index", -1))
            if previous >= 0:
                shift += letter_delta * font * 0.15
            previous = index
            if abs(shift) > 0.1:
                lines.append(f'<g transform="translate({shift:.2f},0)">')
            for elem in group.get("elements", []) or []:
                emit(index, elem)
            if abs(shift) > 0.1:
                lines.append("</g>")
    if transforms:
        lines.append("</g>")


def to_svg(doc: InkDocument, bg: str = "white") -> str:
    style = normalize_style(doc.style)
    source_svg = str(style.get("source_svg_text", "") or "").strip()
    if source_svg:
        return source_svg
    color, solid, options = (
        _safe_color(str(style.get("text_color", "black"))),
        _as_bool(style.get("solid_fill")),
        _options(style),
    )
    elements = list(style.get("source_svg_char_elements", []) or [])
    extras = list(style.get("source_svg_extra_elements", []) or [])
    backgrounds = list(style.get("source_svg_background_elements", []) or [])
    viewbox = list(style.get("source_svg_viewbox", []) or [])
    exact, images = _as_bool(style.get("source_svg_exact_geometry")), _images(style)
    source = bool(elements or extras or backgrounds)
    width, height = float(doc.canvas_width), float(doc.canvas_height)
    attrs = [f'width="{doc.canvas_width}"', f'height="{doc.canvas_height}"']
    if source and len(viewbox) == 4:
        x, y, width, height = map(float, viewbox)
        attrs = [
            f'width="{width:.4g}"',
            f'height="{height:.4g}"',
            f'viewBox="{x:.4g} {y:.4g} {width:.4g} {height:.4g}"',
        ]
    skew = _num(style.get("skew_x"), 0) if not source else 0.0
    tangent = math.tan(math.radians(skew)) if abs(skew) > 0.01 else 0.0
    pad = max(1.0, _num(style.get("stroke_width"), 2.2) * 1.1) if tangent else 0.0
    skew_shift = max(0.0, -tangent * height) + pad
    if tangent:
        width += abs(tangent) * height + 2 * pad
        height += 2 * pad
        attrs = [f'width="{width:.4g}"', f'height="{height:.4g}"', f'viewBox="0 0 {width:.4g} {height:.4g}"']
    attrs.extend((f'data-source-base-width="{doc.canvas_width}"', f'data-source-base-height="{doc.canvas_height}"', f'data-source-base-stroke-width="{_num(style.get("stroke_width"), 2.2):.4g}"'))
    attrs.append('xmlns="http://www.w3.org/2000/svg"')
    if images:
        attrs.append('xmlns:xlink="http://www.w3.org/1999/xlink"')
    lines = [f"<svg {' '.join(attrs)}>", f'<rect x="0" y="0" width="{width}" height="{height}" fill="{bg}"/>']
    definitions = _defs(str(style.get("source_svg_defs", "")))
    if definitions:
        lines.insert(1, definitions)
    count = -100000
    for elem in backgrounds:
        if isinstance(elem, dict):
            count = _emit_element(lines, -2, elem, count, color, f"{_num(style.get('stroke_width'), 2.2):.2f}")
    lines.extend(images)
    if elements or extras:
        _source_markup(doc, style, lines, elements, extras, viewbox, exact, color, solid, options)
    else:
        transform = ([f"translate({skew_shift:.2f},{pad:.2f})", f"skewX({skew:.2f})"] if tangent else [])
        if transform:
            lines.append(f'<g data-source-skew-container="1" transform="{" ".join(transform)}">')
        for index, item in enumerate(_prepare_render_strokes(list(doc.strokes), style), 1):
            item_color = _safe_color(str(item.get("color", "") or color), color)
            lines.extend(_stroke_markup(item, index, item_color, solid, options))
        if transform:
            lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines)
