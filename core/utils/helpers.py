"""Shared XML, SVG editing, and rasterization helpers."""

from __future__ import annotations

import math
import os
import re
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor

from experiments.ablations.ablation import NO_THINKING_PROMPT

from ..synthesis.models import normalize_style
from ..synthesis.prompts import CONVERSATIONAL_PROMPT, NON_CONVERSATION_PROMPT
from .geometry import IDENTITY, _bbox_from_points, _collect_svg_primitives, _xml_escape
from .svgio import (
    _reference_trace_copy_ratio,
    inline_attrs,
    strip_namespaces,
    style_hints,
    svg_length,
    xml_tag,
)


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _thinking_xml(value: Any) -> str:
    text = str(value or "").replace("&", "＆").replace("<", "＜").replace(">", "＞")
    return "".join(ch for ch in text if ch in "\t\n\r" or ord(ch) >= 0x20)


def _char_blocks(raw: str) -> list[str]:
    try:
        root = ET.fromstring(str(raw or "").strip())
    except ET.ParseError:
        return []
    tag = str(root.tag or "").lower()
    nodes = (
        [root] if tag == "char" else [n for n in root if str(n.tag or "").lower() == "char"] if tag == "answer" else []
    )
    return [ET.tostring(node, encoding="unicode").strip() for node in nodes]


def _extract_thinking_text(raw: str) -> str:
    match = re.search(r"<thinking\b[^>]*>([\s\S]*?)</thinking>", raw or "", re.I)
    return str(match.group(1) or "").strip() if match else ""


def _diagram_xml(text: str, elements: list[dict[str, Any]]) -> list[str]:
    if not elements:
        return [f"<diagram>{_xml_escape(text)}</diagram>"] if text else []
    allowed = {
        "type",
        "d",
        "x",
        "y",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "r",
        "rx",
        "ry",
        "width",
        "height",
        "points",
        "fill",
        "stroke",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "stroke-opacity",
        "fill-opacity",
        "opacity",
        "transform",
        "class",
        "style",
        "marker-start",
        "marker-mid",
        "marker-end",
    }
    desc = f' description="{_xml_escape(text)}"' if text else ""
    lines = [f"<diagram{desc}>"]
    for index, element in enumerate(elements):
        attrs = {"i": index, "type": element.get("type") or "path"}
        attrs.update({key: value for key, value in element.items() if key in allowed and value not in (None, "")})
        lines.append("<element " + " ".join(f'{key}="{_xml_escape(value)}"' for key, value in attrs.items()) + "/>")
    return [*lines, "</diagram>"]


def _charwise_raw_output_xml(
    *,
    text: str,
    provider: str,
    model: str,
    raw_answers: list[dict[str, Any]],
    partial: bool,
    mode: str,
    prompt_text: str = "",
    preserve_full_raw: bool = False,
    include_thinking: bool = True,
    diagram_text: str = "",
    diagram_elements: list[dict[str, Any]] | None = None,
    thinking_level: str | None = None,
) -> str:
    interaction = "conversational" if mode == "conversational" else "non_conversational"
    level = str(thinking_level or "medium").lower() if include_thinking else "none"
    if level not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
        level = "medium" if include_thinking else "none"
    partial_attr = ' partial="true"' if partial else ""
    lines = [
        f'<llm provider="{_xml_escape(provider)}" model="{_xml_escape(model)}" '
        f'thinking="{level}" mode="{interaction}"{partial_attr}>'
    ]
    lines.extend(
        _diagram_xml(str(diagram_text or "").strip(), [x for x in diagram_elements or [] if isinstance(x, dict)])
    )
    lines.append(f"<text>{_xml_escape(text)}</text>")
    if str(prompt_text or "").strip():
        lines.append(f"<prompt>{_xml_escape(str(prompt_text).strip())}</prompt>")
    thinking, blocks = "", []
    for item in raw_answers:
        raw = str(item.get("raw_xml") or "").strip()
        thinking = thinking or str(item.get("thinking") or "").strip()
        parsed = _char_blocks(raw) if raw else []
        blocks.extend(parsed or ([raw] if preserve_full_raw and raw else []))
    if include_thinking and thinking:
        lines.append(f"<thinking>{_thinking_xml(thinking)}</thinking>")
    if blocks:
        lines.extend(["<answer>", *blocks, "</answer>"])
    return "\n".join([*lines, "</llm>"])


def _response_contract(*, suppress_reasoning: bool, svg_style_block: str, canvas_width: int, canvas_height: int) -> str:
    thinking = "" if suppress_reasoning else "<thinking>task, sample analysis, and writing plan</thinking>\n"
    return (
        "Return exactly:\n"
        f'{thinking}<svg width="{canvas_width}" height="{canvas_height}" '
        f'viewBox="0 0 {canvas_width} {canvas_height}" xmlns="http://www.w3.org/2000/svg">...</svg>\n\n'
        "Include this style block exactly once:\n"
        f"{svg_style_block.strip()}\n\n"
        'Put handwriting inside <g class="handwriting">. Use ordered <g class="char" data-char-index="..." '
        'data-char="..."> groups for visible characters whenever practical; each pen path must carry its '
        'data-char-index and data-stroke-index. A connected cursive word may instead use a <g class="word"> with '
        "one or more paths, but preserve left-to-right writing order and mark each path with its first character index. "
        "Use only fresh vector geometry: no fonts, text elements, raster data, Markdown, or copied reference paths."
    )


def _build_source_image_prompt(
    *,
    full_input_text: str,
    canvas_width: int,
    canvas_height: int,
    grid_cols: int,
    grid_rows: int,
    svg_style_block: str,
    retry_feedback: str,
    conversational_instruction: str = "",
    diagram_mode: bool = False,
    sample_reference_text: str = "",
    sample_reference_svg: str = "",
    sample_reference_attachment_name: str = "",
    sample_reference_exact_match: bool = False,
    suppress_reasoning: bool = False,
) -> str:
    sample = str(sample_reference_text or "").replace("\n", "\\n").strip()
    reference = [f"- reference transcript: {sample or '(empty)'}"]
    if sample_reference_attachment_name:
        reference.append(f"- traced context is attached as {sample_reference_attachment_name}")
    elif sample_reference_svg:
        reference.extend(
            (
                "- green rectangles and labels mark segmented character or word references; they are metadata, not ink.",
                "BEGIN LABELED REFERENCE GLYPH BANK SVG",
                sample_reference_svg,
                "END LABELED REFERENCE GLYPH BANK SVG",
            )
        )
    if sample_reference_exact_match:
        reference.append("- target and sample match; preserve observed geometry while writing fresh paths")
    instruction = str(conversational_instruction or "").replace("\n", "\\n").strip()
    values = dict(
        full_text=full_input_text,
        conversational_instruction=instruction,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        svg_style_block=svg_style_block.strip(),
        retry_feedback=retry_feedback.strip(),
        reference_section="\n".join(reference),
        thinking_prose_direction="Vary phrasing while keeping task, sample analysis, and imitation plan in order.",
        response_contract=_response_contract(
            suppress_reasoning=suppress_reasoning,
            svg_style_block=svg_style_block,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        ),
    )
    template = (
        NO_THINKING_PROMPT
        if suppress_reasoning
        else CONVERSATIONAL_PROMPT
        if instruction or diagram_mode
        else NON_CONVERSATION_PROMPT
    )
    return template.format(**values)


def rasterize(svg_path, png_path):
    """Write a sharp PNG from an SVG at the configured preview scale."""
    svg_path, png_path = Path(svg_path), Path(png_path)
    text = svg_path.read_text(encoding="utf-8", errors="ignore")

    def number(name):
        match = re.search(rf'\b{name}=["\']\s*([0-9.]+)', text, re.I)
        return float(match.group(1)) if match else 0.0

    width, height = number("width"), number("height")
    if not width or not height:
        match = re.search(r'\bviewBox=["\']([^"\']+)', text, re.I)
        if match:
            values = [float(value) for value in re.split(r"[\s,]+", match.group(1).strip())]
            if len(values) == 4:
                width, height = values[2:]

    try:
        scale = max(1.0, float(os.getenv("HANDWRITING_SVG_PNG_SCALE", "2") or 2))
        max_dim = max(256, int(float(os.getenv("HANDWRITING_SVG_PNG_MAX_DIM", "4096") or 4096)))
    except ValueError:
        scale, max_dim = 2.0, 4096
    if width and height:
        scale = min(scale, max_dim / max(width, height))
    output_width = max(1, round(width * scale)) if width else 0
    output_height = max(1, round(height * scale)) if height else 0
    paper = str(style_hints(text).get("paper_bg") or "#ffffff")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="svgpng-") as tmp:
        root = re.search(r"<svg\b[^>]*>", text, re.I)
        if root is None:
            raise ValueError(f"Not an SVG document: {svg_path}")
        tag = root.group(0)
        if not re.search(r"\bxmlns\s*=", tag, re.I):
            tag = tag[:-1] + ' xmlns="http://www.w3.org/2000/svg">'
        for name, value in (("width", output_width), ("height", output_height)):
            if not value:
                continue
            pattern = rf'\b{name}\s*=\s*(["\'])[^"\']*\1'
            replacement = f'{name}="{value}"'
            tag, count = re.subn(pattern, replacement, tag, count=1, flags=re.I)
            if not count:
                tag = tag[:-1] + f" {replacement}>"
        text = text[: root.start()] + tag + text[root.end() :]
        preview = Path(tmp) / "input.svg"
        preview.write_text(text, encoding="utf-8")
        rendered = Path(tmp) / "output.png"
        subprocess.run(
            [
                "/usr/bin/sips",
                "-s",
                "format",
                "png",
                str(preview),
                "--out",
                str(rendered),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(rendered) as image:
            artwork = image.convert("RGBA")
            frame = Image.new("RGBA", artwork.size, ImageColor.getcolor(paper, "RGBA"))
            frame.alpha_composite(artwork)
            target = (output_width, output_height)
            if all(target) and frame.size != target:
                frame = frame.resize(target, Image.Resampling.LANCZOS)
            frame.convert("RGB").save(png_path)
    os.utime(png_path, None)


def restyle_svg(
    svg_text: str,
    *,
    style_overrides: dict[str, Any] | None = None,
    saved_style: dict[str, Any] | None = None,
) -> str:
    """Apply typography edits once, directly to source SVG geometry and paint."""
    raw = strip_namespaces(str(svg_text or "").strip())
    overrides = {key: value for key, value in dict(style_overrides or {}).items() if value is not None}
    saved_style = normalize_style(saved_style)
    if not raw or not overrides:
        return raw

    hints = style_hints(raw)
    try:
        root = ET.fromstring(inline_attrs(raw))
    except ET.ParseError:
        return raw

    drawables = {"path", "circle", "ellipse", "line", "polyline", "polygon"}
    ignored = {"paper-fill", "background-fill", "paper", "guideline", "debug", "grid"}

    def number(value: Any, default: float | None = None) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        return result if math.isfinite(result) else default

    def positive(value: Any) -> float | None:
        result = number(value)
        return result if result is not None and result > 0 else None

    def first(*values: Any, default: float = 0.0) -> float:
        for value in values:
            result = number(value)
            if result is not None:
                return result
        return default

    def fmt(value: float) -> str:
        return f"{value:.4f}".rstrip("0").rstrip(".") or "0"

    def classes(node: ET.Element) -> set[str]:
        return {token.lower() for token in str(node.get("class", "") or "").replace(",", " ").split() if token}

    def data(node: ET.Element, name: str) -> str | None:
        current = node.get(f"data-source-{name}")
        if current is not None:
            return current
        suffix = f"-{name}"
        return next(
            (value for key, value in node.attrib.items() if key.startswith("data-") and key.endswith(suffix)), None
        )

    def style_map(node: ET.Element) -> dict[str, str]:
        result: dict[str, str] = {}
        for part in str(node.get("style", "") or "").split(";"):
            if ":" in part:
                key, value = part.split(":", 1)
                if key.strip() and value.strip():
                    result[key.strip().lower()] = value.strip()
        return result

    def set_style(node: ET.Element, key: str, value: str) -> None:
        declarations = style_map(node)
        declarations[key] = value
        node.set("style", "; ".join(f"{name}: {item}" for name, item in declarations.items()))

    def remove_style(node: ET.Element, *keys: str) -> None:
        declarations = style_map(node)
        for key in keys:
            declarations.pop(key, None)
        if declarations:
            node.set("style", "; ".join(f"{name}: {item}" for name, item in declarations.items()))
        else:
            node.attrib.pop("style", None)

    def paint(node: ET.Element, key: str) -> str:
        return str(style_map(node).get(key) or node.get(key, "") or "").replace("!important", "").strip()

    def serialize() -> str:
        return strip_namespaces(ET.tostring(root, encoding="unicode"))

    def user_set(key: str) -> bool:
        return first(overrides.get(key), default=0.0) >= 0.5

    def semantic_groups() -> list[ET.Element]:
        groups: list[ET.Element] = []

        def walk(node: ET.Element, inside_text: bool = False) -> None:
            token = classes(node)
            semantic = xml_tag(node.tag) == "g" and bool(token & {"char", "word"})
            if semantic and not inside_text:
                groups.append(node)
                inside_text = True
            for child in list(node):
                if isinstance(child.tag, str):
                    walk(child, inside_text)

        walk(root)
        if groups:
            return groups
        indexed = [
            node
            for node in root.iter()
            if xml_tag(node.tag) in drawables
            and (node.get("data-char-index") is not None or node.get("data-word-index") is not None)
        ]
        if indexed:
            return indexed
        containers = [
            node for node in root.iter() if xml_tag(node.tag) == "g" and classes(node) & {"handwriting", "ink"}
        ]
        return containers or ink_nodes()

    def ink_nodes() -> list[ET.Element]:
        result: list[ET.Element] = []

        def walk(node: ET.Element, active: bool = False) -> None:
            token = classes(node)
            active = active or bool(token & {"handwriting", "ink", "char", "word"})
            if active and xml_tag(node.tag) in drawables and not token & ignored:
                result.append(node)
            for child in list(node):
                if isinstance(child.tag, str):
                    walk(child, active)

        walk(root)
        if result:
            return result
        return [node for node in root.iter() if xml_tag(node.tag) in drawables and not classes(node) & ignored]

    def base_transform(node: ET.Element) -> str:
        saved = data(node, "base-transform")
        if saved is None:
            saved = str(node.get("transform", "") or "").strip()
            node.set("data-source-base-transform", saved)
        return saved

    def group_bbox(node: ET.Element) -> tuple[float, float, float, float] | None:
        current = node.get("transform")
        base = base_transform(node)
        if base:
            node.set("transform", base)
        else:
            node.attrib.pop("transform", None)
        primitives: list[dict[str, Any]] = []
        try:
            _collect_svg_primitives(
                node=node,
                matrix=IDENTITY,
                inherited_style={},
                in_handwriting=True,
                primitives=primitives,
            )
        finally:
            if current:
                node.set("transform", current)
            else:
                node.attrib.pop("transform", None)
        points = [point for item in primitives for stroke in item.get("strokes", []) for point in stroke]
        return _bbox_from_points(points) if points else None

    source = dict(saved_style.get("source_style", {}) or {})
    base_font = first(
        data(root, "base-font-size"),
        saved_style.get("source_original_font_size"),
        source.get("font_size"),
        hints.get("font_size"),
        saved_style.get("font_size"),
        default=60.0,
    )
    root.set("data-source-base-font-size", fmt(max(1.0, base_font)))
    current_scale = first(data(root, "font-scale"), default=1.0)
    target_font = positive(overrides.get("font_size"))
    scale = target_font / max(1.0, base_font) if target_font else current_scale
    scale = max(0.01, scale)

    source_letter = first(
        data(root, "base-letter-spacing"),
        source.get("letter_spacing"),
        saved_style.get("source_original_letter_spacing"),
        hints.get("letter_spacing"),
        default=0.0,
    )
    source_word = first(
        data(root, "base-word-spacing"),
        source.get("word_spacing"),
        saved_style.get("source_original_word_spacing"),
        hints.get("word_spacing"),
        default=0.0,
    )
    source_line = first(
        data(root, "base-line-height"),
        source.get("line_height"),
        hints.get("line_height"),
        saved_style.get("line_height"),
        default=1.0,
    )
    root.set("data-source-base-letter-spacing", fmt(source_letter))
    root.set("data-source-base-word-spacing", fmt(source_word))
    root.set("data-source-base-line-height", fmt(source_line))
    letter = first(overrides.get("letter_spacing"), data(root, "letter-spacing"), default=source_letter)
    word = first(overrides.get("word_spacing"), data(root, "word-spacing"), default=source_word)
    line_height = max(0.1, first(overrides.get("line_height"), data(root, "line-height"), default=source_line))
    skew = first(overrides.get("skew_x"), data(root, "skew-x"), default=0.0)
    skew = max(-45.0, min(45.0, skew))

    width = positive(overrides.get("stroke_width"))
    color = str(overrides.get("text_color", "") or "").strip()
    color_requested = "text_color" in overrides or user_set("text_color_user_set")
    valid_color = bool(re.fullmatch(r"#[0-9a-fA-F]{3,8}", color))
    for node in ink_nodes():
        stroke = paint(node, "stroke")
        fill = paint(node, "fill")
        visible_stroke = bool(stroke and stroke.lower() != "none")
        visible_fill = bool(fill and fill.lower() != "none")
        if width is not None:
            if not visible_stroke and visible_fill:
                node.set("stroke", fill)
                set_style(node, "stroke", fill)
                node.set("data-replay-fill-only", "1")
                set_style(node, "paint-order", "stroke fill")
            elif not visible_stroke and not visible_fill:
                fallback = color if valid_color else str(hints.get("text_color") or "#000000")
                node.set("stroke", fallback)
                set_style(node, "stroke", fallback)
                node.set("fill", "none")
                set_style(node, "fill", "none")
            node.set("stroke-width", fmt(width))
            node.set("stroke-linecap", "round")
            node.set("stroke-linejoin", "round")
            set_style(node, "stroke-width", fmt(width))
        if color_requested and valid_color:
            if visible_stroke or not visible_fill:
                node.set("stroke", color)
                set_style(node, "stroke", color)
            if visible_fill:
                node.set("fill", color)
                set_style(node, "fill", color)

    groups = semantic_groups()
    boxes = [(node, group_bbox(node)) for node in groups]
    boxes = [(node, box) for node, box in boxes if box is not None]
    spacing_requested = any(key in overrides for key in ("letter_spacing", "word_spacing", "line_height"))
    shifts: dict[int, float] = {id(node): 0.0 for node, _ in boxes}
    line_shifts: dict[int, float] = {id(node): 0.0 for node, _ in boxes}
    if spacing_requested and len(boxes) > 1:
        text_lines = {
            index: str(saved_style.get("text", "") or "")[:index].count("\n")
            for index, char in enumerate(str(saved_style.get("text", "") or ""))
            if not char.isspace()
        }
        slot_lines = {
            int(item.get("index", -1)): int(item.get("line", 0))
            for item in saved_style.get("char_slots", [])
            if isinstance(item, dict)
        }
        explicit = []
        for entry in boxes:
            line = number(entry[0].get("data-line"))
            char = number(entry[0].get("data-char-index"))
            line = text_lines.get(int(char), slot_lines.get(int(char), line)) if char is not None else line
            explicit.append((entry, int(line) if line is not None else None))
        if explicit and all(line is not None for _, line in explicit):
            grouped = {
                line: [entry for entry, item_line in explicit if item_line == line]
                for line in sorted({line for _, line in explicit if line is not None})
            }
            lines = list(grouped.values())
        else:
            heights = [max(1.0, box[3] - box[2]) for _, box in boxes]
            threshold = max(10.0, statistics.median(heights) * 0.75)
            lines = []
            for entry in sorted(boxes, key=lambda item: ((item[1][2] + item[1][3]) / 2, item[1][0])):
                cy = (entry[1][2] + entry[1][3]) / 2
                line_cy = statistics.mean((box[2] + box[3]) / 2 for _, box in lines[-1]) if lines else None
                if line_cy is None or abs(cy - line_cy) > threshold:
                    lines.append([entry])
                else:
                    lines[-1].append(entry)
        text = str(saved_style.get("text", "") or "")
        letter_unit = max(2.0, base_font * 0.16)
        word_unit = max(letter_unit * 1.8, base_font * 0.65)
        for line_index, line in enumerate(lines):
            ordered = sorted(
                line,
                key=lambda item: first(
                    item[0].get("data-word-index"),
                    item[0].get("data-char-index"),
                    default=item[1][0],
                ),
            )
            dx = 0.0
            previous: ET.Element | None = None
            for node, _ in ordered:
                if previous is not None:
                    dx += (letter - source_letter) * letter_unit
                    if "word" in classes(node) or "word" in classes(previous):
                        dx += (word - source_word) * word_unit
                    else:
                        left = int(first(previous.get("data-char-index"), default=-1))
                        right = int(first(node.get("data-char-index"), default=-1))
                        if text and left >= 0 and right > left and " " in text[left + 1 : right]:
                            dx += (word - source_word) * word_unit
                shifts[id(node)] = dx
                line_shifts[id(node)] = line_index * (line_height - source_line) * base_font
                previous = node

    geometry_requested = any(
        key in overrides for key in ("font_size", "letter_spacing", "word_spacing", "line_height", "skew_x")
    )
    if geometry_requested:
        selected = {id(node) for node, _ in boxes}
        parents = {child: parent for parent in root.iter() for child in parent}
        for node, _ in boxes:
            parent = parents.get(node)
            while parent is not None and id(parent) not in selected:
                transform = str(style_map(parent).get("transform", "") or "")
                if "skew" in transform.lower() or "scale" in transform.lower():
                    remove_style(parent, "transform", "transform-origin")
                parent = parents.get(parent)
        for style_node in (node for node in root.iter() if xml_tag(node.tag) == "style"):
            css = str(style_node.text or "")

            def clean_css(match: re.Match[str]) -> str:
                selector, body = match.group(1), match.group(2)
                if ".handwriting" not in selector and ".ink" not in selector:
                    return match.group(0)
                body = re.sub(r"\btransform(?:-origin)?\s*:[^;}]+;?", "", body, flags=re.I)
                return f"{selector}{{{body}}}"

            style_node.text = re.sub(r"([^{}]+)\{([^{}]*)\}", clean_css, css)
        root.set("data-source-font-scale", fmt(scale))
        root.set("data-source-letter-spacing", fmt(letter))
        root.set("data-source-word-spacing", fmt(word))
        root.set("data-source-line-height", fmt(line_height))
        root.set("data-source-skew-x", fmt(skew))
        base_width = first(data(root, "base-width"), svg_length(root.get("width"), 800.0), default=800.0)
        base_height = first(data(root, "base-height"), svg_length(root.get("height"), 250.0), default=250.0)
        root.set("data-source-base-width", fmt(base_width))
        root.set("data-source-base-height", fmt(base_height))
        tangent = math.tan(math.radians(skew))
        min_x, max_x = min([0.0, *shifts.values()]), max([0.0, *shifts.values()])
        min_y, max_y = min([0.0, *line_shifts.values()]), max([0.0, *line_shifts.values()])
        skew_offset = max(0.0, -tangent * base_height * scale) - min_x
        y_offset = -min_y
        final_width = max(1.0, base_width * scale + abs(tangent) * base_height * scale + max_x - min_x)
        final_height = max(1.0, base_height * scale + max_y - min_y)
        for node, _ in boxes:
            managed = (
                f"translate({fmt(skew_offset + shifts[id(node)])} "
                f"{fmt(y_offset + line_shifts[id(node)])}) skewX({fmt(skew)}) scale({fmt(scale)})"
            )
            transform = " ".join(part for part in (managed, base_transform(node)) if part).strip()
            node.set("transform", transform)
        root.set("width", fmt(final_width))
        root.set("height", fmt(final_height))
        root.set("viewBox", f"0 0 {fmt(final_width)} {fmt(final_height)}")
        paper_rects = [
            rect
            for rect in root.iter()
            if xml_tag(rect.tag) == "rect" and classes(rect) & {"paper-fill", "background-fill", "paper"}
        ]
        if not paper_rects:
            paper_rects = [rect for rect in list(root) if xml_tag(rect.tag) == "rect"][:1]
        for rect in paper_rects:
            rect.set("x", "0")
            rect.set("y", "0")
            rect.set("width", fmt(final_width))
            rect.set("height", fmt(final_height))

    background = str(overrides.get("paper_bg", "") or "").strip()
    background_requested = "paper_bg" in overrides or user_set("paper_bg_user_set")
    if background_requested and re.fullmatch(r"#[0-9a-fA-F]{3,8}", background):
        set_style(root, "background-color", background)
        paper_rects = [
            node
            for node in root.iter()
            if xml_tag(node.tag) == "rect" and classes(node) & {"paper-fill", "background-fill", "paper"}
        ]
        if not paper_rects:
            paper_rects = [node for node in root.iter() if xml_tag(node.tag) == "rect"][:1]
        for node in paper_rects:
            node.set("fill", background)
            set_style(node, "fill", background)

    if width is not None:
        root.set("data-source-stroke-width", fmt(width))
    if color_requested and valid_color:
        root.set("data-source-text-color", color)
    if background_requested and re.fullmatch(r"#[0-9a-fA-F]{3,8}", background):
        root.set("data-source-paper-bg", background)
    return serialize()


__all__ = [
    "_build_source_image_prompt",
    "_charwise_raw_output_xml",
    "_extract_thinking_text",
    "_reference_trace_copy_ratio",
    "_safe_float",
    "_xml_escape",
    "rasterize",
    "restyle_svg",
]
