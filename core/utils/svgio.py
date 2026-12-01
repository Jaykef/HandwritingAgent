from __future__ import annotations

import html
import math
from statistics import median
import re
import xml.etree.ElementTree as ET
from typing import Any, Optional

from ..synthesis.models import InkDocument, Point, Stroke, WordInk
from .geometry import (
    IDENTITY,
    _canvas_points_to_grid,
    _char_bbox_from_strokes,
    _collect_svg_char_groups,
    _collect_svg_primitives,
    _infer_groups,
    _map_svg_points_to_canvas,
    _parse_viewbox,
    _times,
)


def strip_namespaces(svg: str) -> str:
    svg = str(svg or "")
    svg = re.sub(r'\s+xmlns:ns\d+="[^"]+"', "", svg)
    svg = re.sub(r"(<\/?)(?:ns\d+:|svg:)", r"\1", svg)
    return re.sub(r"\s+(?:ns\d+:|svg:)([\w.-]+)=", r" \1=", svg)


def xml_tag(tag: Any) -> str:
    name = str(tag or "").rsplit("}", 1)[-1].rsplit(":", 1)[-1]
    return name.strip().lower()


def _styles(value: str) -> dict[str, str]:
    out = {}
    for item in str(value or "").split(";"):
        if ":" not in item:
            continue
        key, value = (part.strip() for part in item.split(":", 1))
        if key and value:
            out[key.lower()] = value
    return out


def inline_attrs(svg: str) -> str:
    """Apply CSS class paint attributes directly to SVG elements."""
    raw = strip_namespaces(str(svg or "").strip())
    if not raw:
        return raw
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return raw
    css = "\n".join(str(node.text or "") for node in root.iter() if xml_tag(node.tag) == "style")
    attrs = {
        "fill",
        "stroke",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-opacity",
        "fill-opacity",
        "opacity",
    }
    classes = {
        match[1]: {key: value for key, value in _styles(match[2]).items() if key in attrs}
        for match in re.finditer(r"\.([a-zA-Z0-9_-]+)\s*\{([\s\S]*?)\}", css)
    }
    if not classes:
        return raw

    def walk(node: ET.Element, inherited: dict[str, str]) -> None:
        style = dict(inherited)
        for token in str(node.get("class") or "").replace(",", " ").split():
            style.update(classes.get(token, {}))
        style.update({key: value for key, value in _styles(node.get("style") or "").items() if key in attrs})
        style.update({key: node.get(key) for key in attrs if node.get(key)})
        if xml_tag(node.tag) in {"path", "circle", "ellipse", "line", "rect", "polyline", "polygon"}:
            for key, value in style.items():
                if value and not node.get(key):
                    node.set(key, value)
        for child in node:
            if isinstance(child.tag, str):
                walk(child, style)

    walk(root, {})
    return strip_namespaces(ET.tostring(root, encoding="unicode"))


def extract_svg(raw: str) -> tuple[str, str]:
    """Extract thinking and the standalone SVG from a provider response."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty model output.")
    if text.startswith("```"):
        lines = text.splitlines()
        end = next(
            (index for index in range(len(lines) - 1, 0, -1) if lines[index].strip().startswith("```")),
            len(lines),
        )
        text = "\n".join(lines[1:end]).strip()
    if "&lt;svg" in text.lower() and "<svg" not in text.lower():
        text = html.unescape(text)
    match = re.search(r"<thinking\b[^>]*>([\s\S]*?)</thinking>", text, re.I)
    thinking = str(match.group(1) or "").strip() if match else ""
    match = re.search(r"<svg\b[\s\S]*?</svg>", text, re.I)
    if not match:
        raise ValueError(f"Model output did not include a standalone <svg> document. Full response: {text}")
    return thinking, str(match.group(0) or "").strip()


def fit_svg_canvas(svg_text: str, width: int, height: int, background: str = "") -> str:
    """Keep formal diagram geometry while giving it the source image's canvas."""
    root = ET.fromstring(str(svg_text or "").strip())
    forbidden = {"text", "tspan", "image", "use", "foreignobject"}
    if any(xml_tag(node.tag) in forbidden for node in root.iter()):
        raise ValueError("Diagram SVG must use hand-drawn geometry, not text, fonts, images, or reused glyphs.")
    old_width, old_height = svg_length(root.get("width"), width), svg_length(root.get("height"), height)
    if not root.get("viewBox"):
        root.set("viewBox", f"0 0 {old_width:g} {old_height:g}")
    root.set("width", str(int(width)))
    root.set("height", str(int(height)))
    has_paper = any("paper-fill" in str(node.get("class", "")).split() for node in root)
    if background and not has_paper:
        root.insert(0, ET.fromstring(f'<rect class="paper-fill" x="0" y="0" width="100%" height="100%" fill="{background}"/>'))
    return strip_namespaces(ET.tostring(root, encoding="unicode"))


def extract_grid_answer(raw: str) -> tuple[str, str]:
    """Extract the model's reasoning and compact grid answer XML."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty model output.")
    if "&lt;answer" in text.lower() and "<answer" not in text.lower():
        text = html.unescape(text)
    thinking = re.search(r"<thinking\b[^>]*>([\s\S]*?)</thinking>", text, re.I)
    answer = re.search(r"<answer\b[^>]*>[\s\S]*?</answer>", text, re.I)
    if not answer:
        raise ValueError("Model output did not include an <answer> grid document.")
    answer_xml = answer.group(0)

    def escape_content(match: re.Match[str]) -> str:
        return f"{match.group(1)}{html.escape(html.unescape(match.group(2)), quote=False)}{match.group(3)}"

    # Conversational prompts may contain comparison symbols or ampersands. They
    # are data inside these fields, not XML markup, so recover them safely.
    answer_xml = re.sub(
        r"(<(?:text|prompt)\b[^>]*>)([\s\S]*?)(</(?:text|prompt)>)",
        escape_content,
        answer_xml,
        flags=re.I,
    )
    try:
        root = ET.fromstring(answer_xml)
    except ET.ParseError as exc:
        raise ValueError(f"Model grid XML is invalid: {exc}") from exc
    if xml_tag(root.tag) != "answer":
        raise ValueError("Model grid response must use <answer> as its root element.")
    return str(thinking.group(1) or "").strip() if thinking else "", answer_xml.strip()


def svg_text(svg: str) -> str:
    """Infer text from indexed SVG character groups."""
    try:
        root = ET.fromstring(str(svg or "").strip())
    except (ET.ParseError, TypeError, ValueError):
        return ""
    if xml_tag(root.tag) != "svg":
        return ""
    chars = {}
    for node in root.iter():
        if xml_tag(node.tag) != "g":
            continue
        raw = str(node.get("data-char-index", node.get("data-index", node.get("data-i", ""))) or "").strip()
        try:
            index = int(float(raw))
        except (TypeError, ValueError):
            continue
        char = str(node.get("data-char", node.get("data-label", "")) or "")[:1]
        if index >= 0 and char:
            chars[index] = char
    return "".join(chars.get(index, "") for index in range(max(chars, default=-1) + 1)).strip()


def _color(value: str) -> str | None:
    raw = str(value or "").replace("!important", "").strip().rstrip(";")
    if not raw or raw.lower() == "none" or raw.lower().startswith("url("):
        return None
    if raw.startswith("#"):
        return raw.split()[0]
    match = re.match(r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", raw, re.I)
    if match:
        rgb = [int(max(0, min(255, round(float(value))))) for value in match.groups()]
        return "#{:02x}{:02x}{:02x}".format(*rgb)
    token = raw.split()[0]
    return token if re.match(r"^[a-zA-Z][a-zA-Z0-9_-]*$", token) else None


def svg_length(value: Any, default: float) -> float:
    text = str(value or "").strip()
    try:
        return float(text)
    except (TypeError, ValueError):
        match = re.match(r"^\s*([-+]?[0-9]*\.?[0-9]+)", text)
        return float(match.group(1)) if match else float(default)


def style_hints(svg: str) -> dict[str, Any]:
    """Read editable typography and paint values from SVG."""
    text = strip_namespaces(str(svg or "").strip())
    if not text:
        return {}
    match = re.search(r"\.handwriting\s*\{([\s\S]*?)\}", text, re.I)
    block = match.group(1) if match else text

    def number(name: str) -> float | None:
        match = re.search(rf"{re.escape(name)}\s*:\s*([-+]?(?:\d*\.\d+|\d+))", block, re.I)
        return float(match.group(1)) if match else None

    out = {}
    for css, key, positive in (
        ("--font-size", "font_size", True),
        ("--letter-spacing", "letter_spacing", False),
        ("--word-spacing", "word_spacing", False),
        ("--line-height", "line_height", True),
        ("stroke-width", "stroke_width", True),
    ):
        value = number(css)
        if value is not None and (not positive or value > 0):
            out[key] = value
    skew = re.search(r"skewX\s*\(\s*([-+]?(?:\d*\.\d+|\d+))", block, re.I)
    if skew:
        out["skew_x"] = float(skew.group(1))

    try:
        root = ET.fromstring(inline_attrs(text))
    except ET.ParseError:
        return out
    if xml_tag(root.tag) != "svg":
        return out

    def data(name: str) -> str | None:
        current = root.get(f"data-source-{name}")
        if current is not None:
            return current
        suffix = f"-{name}"
        return next(
            (value for key, value in root.attrib.items() if key.startswith("data-") and key.endswith(suffix)), None
        )

    for name, key in (
        ("letter-spacing", "letter_spacing"),
        ("word-spacing", "word_spacing"),
        ("line-height", "line_height"),
        ("skew-x", "skew_x"),
        ("stroke-width", "stroke_width"),
    ):
        try:
            out[key] = float(data(name) or "")
        except (TypeError, ValueError):
            pass
    try:
        base = float(data("base-font-size") or "")
        if base > 0:
            out["font_size"] = base * float(data("font-scale") or "")
    except (TypeError, ValueError):
        pass

    ink = data("text-color") or next(
        (node.get("data-ink-color") for node in root.iter() if node.get("data-ink-color")), None
    )
    if not ink:
        for node in root.iter():
            if xml_tag(node.tag) not in {"path", "circle", "ellipse", "line", "polyline", "polygon"}:
                continue
            style = _styles(node.get("style", ""))
            ink = node.get("stroke") or style.get("stroke") or node.get("fill") or style.get("fill")
            if _color(ink or ""):
                break
    color = _color(ink or "")
    if color:
        out["text_color"] = color

    root_style = _styles(root.get("style", ""))
    paper = _color(data("paper-bg") or "") or _color(
        root_style.get("background-color") or root_style.get("background") or ""
    )
    if not paper:
        width, height = svg_length(root.get("width"), 800), svg_length(root.get("height"), 250)
        candidates = []
        for node in root.iter():
            if xml_tag(node.tag) != "rect":
                continue
            style = _styles(node.get("style", ""))
            fill = _color(node.get("fill") or style.get("fill") or "")
            if not fill:
                continue
            node_width = abs(svg_length(node.get("width"), 0))
            node_height = abs(svg_length(node.get("height"), 0))
            coverage = min(1.0, node_width / max(1, width)) * min(1.0, node_height / max(1, height))
            classes = str(node.get("class") or "").lower()
            priority = 100 if any(token in classes for token in ("paper-fill", "background-fill", "paper")) else 0
            candidates.append((priority, coverage, node_width * node_height, fill))
        if candidates:
            paper = max(candidates)[3]
    if paper:
        out["paper_bg"] = paper
    return out


def _svg_element_from_raw_text(svg: str) -> ET.Element | None:
    try:
        root = ET.fromstring(strip_namespaces(str(svg or "").strip()))
    except ET.ParseError:
        return None
    for node in root.iter():
        node.tag = xml_tag(node.tag)
        attrs = {xml_tag(key): value for key, value in node.attrib.items()}
        node.attrib.clear()
        node.attrib.update(attrs)
    if xml_tag(root.tag) == "svg" and "xmlns" not in root.attrib:
        root.set("xmlns", "http://www.w3.org/2000/svg")
    return root


def _path_values(svg: str) -> set[str]:
    root = _svg_element_from_raw_text(svg)
    if root is not None:
        values = (str(node.get("d") or "").strip() for node in root.iter() if xml_tag(node.tag) == "path")
    else:
        values = (match.group(2).strip() for match in re.finditer(r"\bd\s*=\s*(['\"])(.*?)\1", svg or "", re.I | re.S))
    return {re.sub(r"\s+", " ", value) for value in values if value}


def _reference_trace_copy_ratio(generated_svg: str, reference_svg: str) -> float:
    generated = {value for value in _path_values(generated_svg) if len(value) >= 48}
    reference = {value for value in _path_values(reference_svg) if len(value) >= 48}
    copied = generated & reference
    return sum(map(len, copied)) / max(1, sum(map(len, generated))) if generated and reference else 0.0


def _grid(style: dict[str, Any], fallback: dict[str, Any] | None, width: int, height: int) -> dict[str, int]:
    source = dict(fallback or {})
    cols = int(
        source.get("cols")
        or source.get("grid_cols")
        or style.get("context_cols")
        or style.get("grid_cols")
        or max(2, width // 8)
    )
    rows = int(
        source.get("rows")
        or source.get("grid_rows")
        or style.get("context_rows")
        or style.get("grid_rows")
        or max(2, height // 8)
    )
    return {"cols": max(2, cols), "rows": max(2, rows)}


def _slots(entries: list[dict[str, Any]], width: int, height: int, grid: dict[str, int]) -> dict[int, dict[str, int]]:
    return {
        entry["index"]: {
            "x0": max(1, round(1 + entry["bbox"][0] / max(width, 1) * (grid["cols"] - 1))),
            "x1": max(1, round(1 + entry["bbox"][2] / max(width, 1) * (grid["cols"] - 1))),
            "y0": max(1, round(1 + (height - entry["bbox"][3]) / max(height, 1) * (grid["rows"] - 1))),
            "y1": max(1, round(1 + (height - entry["bbox"][1]) / max(height, 1) * (grid["rows"] - 1))),
            "line": entry["line"],
        }
        for entry in entries
    }


def _words(text: str, strokes: list[Stroke], ranges: list[dict[str, Any]]) -> list[WordInk]:
    by_char = {int(item["index"]): range(int(item["start"]), int(item["end"]) + 1) for item in ranges}
    words, start = [], 0
    for token in text.split():
        index = text.find(token, start)
        selected = sorted({stroke for char in range(index, index + len(token)) for stroke in by_char.get(char, [])})
        points = [point for stroke in selected for point in strokes[stroke].points]
        if points:
            words.append(
                WordInk(
                    token,
                    selected,
                    (
                        min(p.x for p in points),
                        min(p.y for p in points),
                        max(p.x for p in points),
                        max(p.y for p in points),
                    ),
                )
            )
        start = max(start, index + len(token))
    return words


def _number(source: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(source.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _values(value: Any) -> list[float]:
    return [float(item) for item in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", str(value or ""))]


def _grid_points(value: Any, *, cols: int, rows: int, width: int, height: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    cells = [(float(x), float(y)) for x, y in re.findall(r"x\s*(-?\d+(?:\.\d+)?)\s*y\s*(-?\d+(?:\.\d+)?)", str(value or ""), re.I)]
    cells = [(max(1.0, min(float(cols), x)), max(1.0, min(float(rows), y))) for x, y in cells]
    canvas = [((x - 1) / max(1, cols - 1) * width, height - (y - 1) / max(1, rows - 1) * height) for x, y in cells]
    return cells, canvas


def _node_text(node: ET.Element, name: str) -> str:
    child = next((item for item in node if xml_tag(item.tag) == name), None)
    return str(child.text or "") if child is not None else ""


def _times_or_default(value: Any, count: int) -> list[float]:
    values = _values(value)
    if len(values) != count or count < 2 or any(b < a for a, b in zip(values, values[1:])):
        return [index / max(1, count - 1) for index in range(count)]
    low, high = values[0], values[-1]
    return [(item - low) / (high - low) for item in values] if high > low else [index / max(1, count - 1) for index in range(count)]


def convert_grid_to_document(
    *, answer_xml: str, text: str, style: dict[str, Any], smooth_overrides: dict[str, Any],
    canvas: Optional[dict[str, int]] = None, grid: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], InkDocument, str]:
    try:
        root = ET.fromstring(str(answer_xml or "").strip())
    except ET.ParseError as exc:
        raise ValueError(f"Model grid XML is invalid: {exc}") from exc
    if xml_tag(root.tag) != "answer":
        raise ValueError("Grid response must have <answer> as the root element.")
    width, height = max(1, int((canvas or {}).get("width", 800))), max(1, int((canvas or {}).get("height", 250)))
    resolved_grid = _grid(style, grid, width, height)
    resolved_text = str(text or _node_text(root, "text") or "")
    expected = {index: char for index, char in enumerate(resolved_text) if not char.isspace()}
    parsed = {}
    for node in (node for node in root if xml_tag(node.tag) == "char"):
        try:
            index = int(node.get("i", ""))
        except ValueError as exc:
            raise ValueError("Each <char> requires an integer i attribute.") from exc
        if index not in expected or index in parsed:
            raise ValueError(f"Unexpected or duplicate character index {index}.")
        char = expected[index]
        if str(node.get("ch") or "") not in {"", char}:
            raise ValueError(f"Character {index} must be {char!r}.")
        paths = []
        strokes_node = next((item for item in node if xml_tag(item.tag) == "strokes"), None)
        for stroke in list(strokes_node or []):
            cells, points = _grid_points(_node_text(stroke, "points"), cols=resolved_grid["cols"], rows=resolved_grid["rows"], width=width, height=height)
            if len(points) < 2:
                continue
            times = _times_or_default(_node_text(stroke, "t_values"), len(points))
            pressure = _values(_node_text(stroke, "p_values"))
            pressure = [max(0.35, min(2.1, value)) for value in pressure] if len(pressure) == len(points) else [1.0] * len(points)
            paths.append((cells, points, times, pressure))
        if not paths:
            raise ValueError(f"Character {index} has no usable strokes.")
        parsed[index] = char, str(node.get("label") or char), paths
    missing = [str(index) for index in expected if index not in parsed]
    if missing:
        raise ValueError(f"Missing character groups: {', '.join(missing)}.")

    # Keep the source's left ink margin when a model starts every line too far right.
    margin = max(1.0, _number(style, "sample_left_margin_ratio", 0.0) * width)
    line_min: dict[int, float] = {}
    for index, (_, _, paths) in parsed.items():
        values = [x for _, points, _, _ in paths for x, _ in points]
        if values:
            line = resolved_text[:index].count("\n")
            line_min[line] = min(line_min.get(line, min(values)), min(values))
    for index, (char, label, paths) in list(parsed.items()):
        dx = min(0.0, margin - line_min.get(resolved_text[:index].count("\n"), margin))
        if dx:
            parsed[index] = char, label, [
                (cells, [(x + dx, y) for x, y in points], times, pressure)
                for cells, points, times, pressure in paths
            ]

    stroke_width = max(0.1, _number(style, "stroke_width", 2.2))
    strokes, entries, ranges, accepted, diagram_ranges = [], [], [], [], []
    diagram = next((node for node in root if xml_tag(node.tag) == "diagram"), None)
    for item in list(diagram or []):
        if xml_tag(item.tag) not in {"stroke", "s"}:
            continue
        cells, points = _grid_points(
            _node_text(item, "points"), cols=resolved_grid["cols"], rows=resolved_grid["rows"], width=width, height=height
        )
        if len(points) < 2:
            continue
        times = _times_or_default(_node_text(item, "t_values"), len(points))
        pressure = _values(_node_text(item, "p_values"))
        pressure = [max(0.35, min(2.1, value)) for value in pressure] if len(pressure) == len(points) else [1.0] * len(points)
        start = len(strokes)
        strokes.append(Stroke([Point(x, y, time, value) for (x, y), time, value in zip(points, times, pressure)], stroke_width))
        diagram_ranges.append({
            "start": start, "end": start, "index": -1,
            "color": str(item.get("color") or ""), "kind": str(item.get("kind") or "diagram"),
        })
    for index, char in expected.items():
        char, label, paths = parsed[index]
        start, context = len(strokes), []
        for cells, points, times, pressure in paths:
            strokes.append(Stroke([Point(x, y, time, value) for (x, y), time, value in zip(points, times, pressure)], stroke_width))
            context.append({"points": cells, "canvas_points": points, "t_values": times, "p_values": pressure})
        entry = {"index": index, "ch": char, "label": label, "color": next(
            (node.get("color") for node in root if xml_tag(node.tag) == "char" and node.get("i") == str(index)), ""
        ), "canvas_strokes": [item[1] for item in paths],
                 "bbox": _char_bbox_from_strokes([item[1] for item in paths]), "line": resolved_text[:index].count("\n")}
        entries.append(entry)
        ranges.append({"index": index, "ch": char, "label": label, "line": entry["line"], "color": entry["color"], "start": start, "end": len(strokes) - 1})
        accepted.append({**ranges[-1], "strokes": context, "context_strokes": context})
    font_size = _number(style, "font_size", 60)
    if not style.get("font_size_user_set"):
        heights = [entry["bbox"][3] - entry["bbox"][1] for entry in entries if entry["ch"].isalnum()]
        if heights and median(heights) >= 1:
            font_size = round(median(heights), 2)
    output_style = {
        **dict(style or {}), **dict(smooth_overrides or {}), **dict(extra or {}), "char_ranges": ranges,
        "char_slots": [{"index": index, **slot} for index, slot in sorted(_slots(entries, width, height, resolved_grid).items())],
        "diagram_ranges": diagram_ranges,
        "grid_cols": resolved_grid["cols"], "grid_rows": resolved_grid["rows"],
        "font_size": font_size, "source_original_font_size": font_size,
        "source_original_letter_spacing": _number(style, "letter_spacing", 0),
    }
    return accepted, InkDocument(resolved_text, strokes, _words(resolved_text, strokes, ranges), output_style, width, height), resolved_text


def convert_svg_to_document(
    *,
    svg_text: str,
    text: str,
    style: dict[str, Any],
    smooth_overrides: dict[str, Any],
    canvas: dict[str, int] | None = None,
    grid: dict[str, Any] | None = None,
    slots: dict[int, dict[str, int]] | None = None,
    grid_cols: int = 0,
    grid_rows: int = 0,
    extra: dict[str, Any] | None = None,
    base_style: dict[str, Any] | None = None,
    diagram: bool = False,
) -> tuple[list[dict[str, Any]], InkDocument, str]:
    del slots, grid_cols, grid_rows
    source = str(svg_text or "").strip()
    root = ET.fromstring(source)
    if xml_tag(root.tag) != "svg":
        raise ValueError("Source SVG response must have <svg> as the root element.")
    hint = dict(canvas or {})
    width, height = (
        max(1, round(svg_length(root.get("width"), hint.get("width", 800)))),
        max(1, round(svg_length(root.get("height"), hint.get("height", 250)))),
    )
    viewbox = _parse_viewbox(root, width, height)
    resolved_grid = _grid(style, grid, width, height)
    if diagram:
        strokes, ranges = [], []
        for primitive in _collect_svg_primitives(root):
            element, paint = primitive["element"], primitive["style"]
            if "paper-fill" in str(element.get("class", "")).split():
                continue
            color = str(paint.get("stroke") or element.get("stroke") or paint.get("fill") or element.get("fill") or "")
            if not color or color.lower() == "none":
                continue
            width_hint = svg_length(paint.get("stroke-width") or element.get("stroke-width"), _number(style, "stroke_width", 2.2))
            for contour in primitive["strokes"]:
                points = _map_svg_points_to_canvas(contour, viewbox=viewbox, canvas_width=width, canvas_height=height)
                if len(points) < 2:
                    continue
                start = len(strokes)
                strokes.append(Stroke([Point(x, y, time, 1.0) for (x, y), time in zip(points, _times(points))], max(.1, width_hint)))
                ranges.append({
                    "index": -1, "kind": "diagram", "color": color, "width": width_hint,
                    "dasharray": str(paint.get("stroke-dasharray") or element.get("stroke-dasharray") or ""),
                    "dashoffset": str(paint.get("stroke-dashoffset") or element.get("stroke-dashoffset") or ""),
                    "start": start, "end": start,
                })
        if not strokes:
            raise ValueError("Diagram SVG contains no visible strokes.")
        output_style = {
            **dict(style or {}), **dict(smooth_overrides or {}), **dict(extra or {}),
            "char_ranges": [], "diagram_ranges": ranges, "grid_cols": resolved_grid["cols"], "grid_rows": resolved_grid["rows"],
            "source_svg_text": source, "source_svg_viewbox": list(viewbox), "source_svg_exact_geometry": True,
        }
        label_size = _number(root.attrib, "data-font-size-px", 0)
        if not style.get("font_size_user_set") and math.isfinite(label_size) and 0 < label_size <= height:
            output_style["font_size"] = label_size
        output_style["source_original_font_size"] = output_style.get("font_size", height)
        return [], InkDocument(text, strokes, [], output_style, width, height), text
    groups: dict[int, dict[str, Any]] = {}
    _collect_svg_char_groups(root, IDENTITY, None, groups, text)
    groups = groups or _infer_groups(root, text)
    entries = []
    for index, char in ((index, char) for index, char in enumerate(text) if not char.isspace()):
        group = groups.get(index, {})
        contours = [
            _map_svg_points_to_canvas(
                list(stroke.get("canvas_points", [])), viewbox=viewbox, canvas_width=width, canvas_height=height
            )
            for stroke in group.get("strokes", []) or []
        ]
        contours = [contour for contour in contours if len(contour) > 1] or [
            [(1.0 + index * 0.01, 1.0), (1.01 + index * 0.01, 1.0)]
        ]
        entries.append(
            {
                "index": index,
                "ch": char,
                "label": str(group.get("label") or char),
                "canvas_strokes": contours,
                "bbox": _char_bbox_from_strokes(contours),
                "line": text[:index].count("\n"),
            }
        )
    if not entries:
        raise ValueError("No target characters were provided for source SVG conversion.")
    strokes: list[Stroke] = []
    ranges, accepted = [], []
    stroke_width = max(0.1, _number(style, "stroke_width", style_hints(source).get("stroke_width", 2.2)))
    for entry in entries:
        start = len(strokes)
        context_strokes = []
        for contour in entry["canvas_strokes"]:
            times = _times(contour)
            strokes.append(Stroke([Point(x, y, time, 1.0) for (x, y), time in zip(contour, times)], stroke_width))
            points, kept = _canvas_points_to_grid(
                contour,
                canvas_width=width,
                canvas_height=height,
                grid_cols=resolved_grid["cols"],
                grid_rows=resolved_grid["rows"],
            )
            context_strokes.append({"points": points, "canvas_points": kept, "t_values": times})
        ranges.append(
            {
                "index": entry["index"],
                "ch": entry["ch"],
                "label": entry["label"],
                "line": entry["line"],
                "start": start,
                "end": len(strokes) - 1,
            }
        )
        accepted.append({**ranges[-1], "strokes": context_strokes, "context_strokes": context_strokes})
    output_style = {
        **dict(style or {}),
        **dict(smooth_overrides or {}),
        **dict(extra or {}),
        "char_ranges": ranges,
        "char_slots": [
            {"index": index, **slot} for index, slot in sorted(_slots(entries, width, height, resolved_grid).items())
        ],
        "grid_cols": resolved_grid["cols"],
        "grid_rows": resolved_grid["rows"],
        "source_svg_text": source,
        "source_svg_viewbox": list(viewbox),
        "source_svg_exact_geometry": True,
        "source_original_font_size": _number(
            base_style or style_hints(source), "font_size", _number(style, "font_size", 60)
        ),
        "source_original_letter_spacing": _number(base_style or style_hints(source), "letter_spacing", 0),
    }
    return accepted, InkDocument(text, strokes, _words(text, strokes, ranges), output_style, width, height), text
