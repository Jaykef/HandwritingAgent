from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Any

from ..synthesis.models import InkDocument, Point, Stroke, WordInk
from .geometry import (
    IDENTITY,
    _canvas_points_to_grid,
    _char_bbox_from_strokes,
    _collect_svg_char_groups,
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
    resolved_grid = _grid(style, grid, width, height)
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
