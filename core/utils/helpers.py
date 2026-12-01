"""Shared XML, SVG editing, and rasterization helpers."""

from __future__ import annotations

import html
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
from ..synthesis.prompts import CONVERSATIONAL_PROMPT, DIAGRAM_PROMPT, CANVAS_GRID_INSTRUCTIONS, NON_CONVERSATION_PROMPT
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
    text = html.unescape(str(value or ""))
    return html.escape("".join(ch for ch in text if ch in "\t\n\r" or ord(ch) >= 0x20), quote=False)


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
    answer_xml: str = "",
) -> str:
    interaction = "conversational" if mode == "conversational" else "non_conversational"
    level = str(thinking_level or "medium").lower() if include_thinking else "none"
    if level not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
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
    if interaction == "conversational" and str(prompt_text or "").strip():
        lines.append(f"<prompt>{_xml_escape(str(prompt_text).strip())}</prompt>")
    thinking, blocks = "", []
    for item in raw_answers:
        raw = str(item.get("raw_xml") or "").strip()
        thinking = thinking or str(item.get("thinking") or "").strip()
        parsed = _char_blocks(raw) if raw else []
        blocks.extend(parsed or ([raw] if preserve_full_raw and raw else []))
    if include_thinking and thinking:
        lines.append(f"<thinking>{_thinking_xml(thinking)}</thinking>")
    raw_answer = str(answer_xml or "").strip()
    if raw_answer:
        try:
            answer = ET.fromstring(raw_answer)
            if interaction != "conversational":
                for child in list(answer):
                    if xml_tag(child.tag) == "prompt":
                        answer.remove(child)
                        raw_answer = ET.tostring(answer, encoding="unicode")
            if xml_tag(answer.tag) != "answer":
                raw_answer = ""
        except ET.ParseError:
            raw_answer = ""
    if raw_answer:
        lines.append(raw_answer)
    elif blocks:
        lines.extend(["<answer>", *blocks, "</answer>"])
    return "\n".join([*lines, "</llm>"])


def diagram_raw_output_xml(*, provider: str, model: str, thinking_level: str, mode: str, prompt: str, thinking: str, svg: str) -> str:
    """Persist a formal diagram response in the same root LLM schema as handwriting."""
    level = str(thinking_level or "medium").lower()
    level = level if level in {"none", "minimal", "low", "medium", "high", "xhigh", "max"} else "medium"
    interaction = "conversational" if mode == "conversational" else "non_conversational"
    lines = [f'<llm provider="{_xml_escape(provider)}" model="{_xml_escape(model)}" thinking="{level}" mode="{interaction}" diagram="yes">']
    lines.append(f"<prompt>{_xml_escape(prompt)}</prompt>")
    if thinking:
        lines.append(f"<thinking>{_thinking_xml(thinking)}</thinking>")
    lines.extend(("<answer>", str(svg).strip(), "</answer>", "</llm>"))
    return "\n".join(lines)


def _build_source_image_prompt(
    *,
    full_input_text: str,
    canvas_width: int,
    canvas_height: int,
    grid_cols: int,
    grid_rows: int,
    sample_width: int,
    sample_height: int,
    measured_size: float | None,
    requested_size: float | None,
    retry_feedback: str,
    conversational_instruction: str = "",
    diagram_mode: bool = False,
    sample_reference_text: str = "",
    sample_reference_svg: str = "",
    sample_reference_attachment_name: str = "",
    sample_reference_exact_match: bool = False,
    suppress_reasoning: bool = False,
    mode: str = "non_conversational",
) -> str:
    sample = str(sample_reference_text or "").replace("\n", "\\n").strip()
    reference = [f"- reference transcript: {sample or '(empty)'}"]
    reference.append(f"Sample dimensions: {sample_width} × {sample_height} px. Output dimensions: {canvas_width} × {canvas_height} px.")
    if requested_size is not None:
        reference.append(f"Use the requested nominal glyph height of {requested_size:g} output pixels.")
    else:
        reference.append("Choose the nominal glyph height from the visible sample at its original pixel scale. Preserve natural differences between letters.")
        if measured_size and not diagram_mode:
            reference.append(f"The estimated sample writing-line ink height is {measured_size:g} px, including ascenders and descenders.")
    if diagram_mode:
        reference.append('Record the typical handwritten label height in pixels as data-font-size-px on the root SVG.')
    else:
        reference.append(f"One grid interval spans {canvas_width / max(1, grid_cols - 1):.3g} px horizontally and {canvas_height / max(1, grid_rows - 1):.3g} px vertically. Use these scales when placing strokes.")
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
        text=full_input_text,
        full_text=full_input_text,
        grid_instructions=CANVAS_GRID_INSTRUCTIONS.format(grid_cols=grid_cols, grid_rows=grid_rows),
        conversational_instruction=instruction,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        retry_feedback=retry_feedback.strip(),
        reference_section="\n".join(reference),
        glyph_bank="\n".join(reference),
        text_xml=_xml_escape(full_input_text),
        instruction_xml=_xml_escape(instruction),
        optional_prompt_xml=f"  <prompt>{_xml_escape(instruction)}</prompt>\n" if instruction and mode == "conversational" else "",
        diagram_summary="" if suppress_reasoning else "<thinking>Briefly describe the visible layout and color choices.</thinking>\n",
    )
    template = DIAGRAM_PROMPT if diagram_mode else (
        NO_THINKING_PROMPT if suppress_reasoning else CONVERSATIONAL_PROMPT if mode == "conversational" else NON_CONVERSATION_PROMPT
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
        # sips does not consistently paint an SVG root background style; make the paper explicit.
        paper_rect = f'<rect class="paper-fill" x="0" y="0" width="100%" height="100%" fill="{paper}"/>'
        text = text[: root.start()] + tag + paper_rect + text[root.end() :]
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


def _ink_paints(root: ET.Element):
    """Yield solid stroke/fill colors on visible artwork, including inherited paint."""
    shapes = {"path", "circle", "ellipse", "line", "polyline", "polygon", "rect", "text", "tspan"}
    excluded = {"paper-fill", "background-fill", "paper", "guideline", "debug", "grid"}
    viewport = re.split(r"[\s,]+", root.get("viewBox", "").strip())
    extent = viewport if len(viewport) == 4 else ["0", "0", root.get("width"), root.get("height")]
    paper = next((child for child in root if xml_tag(child.tag) in shapes | {"g"}), None)
    if paper is not None and xml_tag(paper.tag) == "rect":
        bounds = [paper.get("x", "0"), paper.get("y", "0"), paper.get("width"), paper.get("height")]
        try:
            covers = all(math.isclose(float(a), float(b)) for a, b in zip(bounds, extent))
        except (ValueError, TypeError):
            covers = False
        if not covers and bounds != ["0", "0", "100%", "100%"]:
            paper = None
    else:
        paper = None

    def walk(node, inherited):
        tag = xml_tag(node.tag)
        if node is paper or tag in {"defs", "clippath", "mask", "pattern", "marker", "symbol"} or excluded.intersection(node.get("class", "").lower().split()):
            return
        style = dict(part.split(":", 1) for part in node.get("style", "").split(";") if ":" in part)
        style = {k.strip(): v.replace("!important", "").strip() for k, v in style.items()}
        if style.get("display", node.get("display")) == "none":
            return
        paints = inherited.copy()
        for key in ("color", "stroke", "fill"):
            value = style.get(key, node.get(key))
            if value and value.lower() not in {"inherit", "unset"}:
                paints[key] = value
        if tag in shapes:
            for key in ("stroke", "fill"):
                if key == "fill" and tag == "line":
                    continue
                value = paints[key]
                if value.lower() == "currentcolor":
                    value = paints["color"]
                try:
                    rgb = ImageColor.getrgb(value)
                except ValueError:
                    continue
                if len(rgb) == 3:
                    yield node, key, "#%02x%02x%02x" % rgb
        for child in node:
            yield from walk(child, paints)

    yield from walk(root, {"stroke": "none", "fill": "black", "color": "black"})


def ink_palette(svg_text: str) -> list[str]:
    root = ET.fromstring(inline_attrs(svg_text))
    return list(dict.fromkeys(color for _, _, color in _ink_paints(root)))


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

    paint_parents = {child: parent for parent in root.iter() for child in parent}

    def paint(node: ET.Element, key: str) -> str:
        while node is not None:
            value = (style_map(node).get(key) or node.get(key, "")).replace("!important", "").strip()
            if value and value.lower() not in {"inherit", "unset"}:
                return value
            node = paint_parents.get(node)
        return ""

    def serialize() -> str:
        return strip_namespaces(ET.tostring(root, encoding="unicode"))

    def user_set(key: str) -> bool:
        return first(overrides.get(key), default=0.0) >= 0.5

    def semantic_groups() -> list[ET.Element]:
        groups: list[ET.Element] = []
        indexed: list[ET.Element] = []

        def walk(node: ET.Element) -> None:
            token = classes(node)
            if token & ignored or xml_tag(node.tag) == "defs":
                return
            if xml_tag(node.tag) == "g" and token & {"char", "word"}:
                groups.append(node)
                return
            if xml_tag(node.tag) in drawables and (node.get("data-char-index") is not None or node.get("data-word-index") is not None):
                indexed.append(node)
            for child in list(node):
                if isinstance(child.tag, str):
                    walk(child)

        walk(root)
        if indexed:
            # Grid answers emit one path per stroke. Group sibling paths by their
            # character index so spacing and line-height never split a glyph.
            parents = {child: parent for parent in root.iter() for child in parent}
            grouped: dict[tuple[int, str], list[ET.Element]] = {}
            for node in indexed:
                parent = parents.get(node)
                index = node.get("data-word-index") or node.get("data-char-index")
                if parent is not None and index is not None:
                    grouped.setdefault((id(parent), index), []).append(node)
            semantic_nodes: list[ET.Element] = []
            for nodes in grouped.values():
                parent = parents[nodes[0]]
                index = nodes[0].get("data-word-index") or nodes[0].get("data-char-index") or ""
                if len(nodes) == 1:
                    semantic_nodes.append(nodes[0])
                    continue
                wrapper = ET.Element("g", {"class": "char", "data-char-index": index})
                positions = [list(parent).index(node) for node in nodes]
                parent.insert(min(positions), wrapper)
                for node in nodes:
                    parent.remove(node)
                    wrapper.append(node)
                semantic_nodes.append(wrapper)
            return groups + semantic_nodes
        if groups:
            return groups
        containers = [
            node for node in root.iter() if xml_tag(node.tag) == "g" and classes(node) & {"handwriting", "ink"}
        ]
        return containers or ink_nodes()

    def ink_nodes() -> list[ET.Element]:
        result: list[ET.Element] = []

        def walk(node: ET.Element, active: bool = False) -> None:
            token = classes(node)
            active = active or bool(token & {"handwriting", "ink", "char", "word"})
            if token & ignored or xml_tag(node.tag) == "defs":
                return
            indexed = node.get("data-char-index") is not None or node.get("data-word-index") is not None
            if (active or indexed) and xml_tag(node.tag) in drawables:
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
    base_stroke = positive(data(root, "base-stroke-width")) or positive(
        saved_style.get("stroke_width")
    ) or positive(hints.get("stroke_width")) or 2.2
    root.set("data-source-base-stroke-width", fmt(base_stroke))

    def pressure_scale(node: ET.Element) -> float:
        stored = positive(node.get("data-pressure-scale"))
        if stored is not None:
            return stored
        current = positive(node.get("stroke-width")) or positive(style_map(node).get("stroke-width"))
        scale = current / base_stroke if current is not None else 1.0
        scale = max(0.1, min(3.0, scale))
        node.set("data-pressure-scale", fmt(scale))
        return scale

    replacements = overrides.get("ink_colors", {})
    if not isinstance(replacements, dict) or any(
        not isinstance(c, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", c)
        for pair in replacements.items() for c in pair
    ):
        raise ValueError("Ink color replacements must be pairs of six-digit hex colors.")
    if replacements:
        replacements = {k.lower(): v.lower() for k, v in replacements.items()}
        # Resolve inherited colors before changing any parent (e.g. text/tspan).
        for node, key, original in list(_ink_paints(root)):
            if original in replacements:
                node.set(key, replacements[original])
                set_style(node, key, replacements[original])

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
            adjusted_width = width * pressure_scale(node)
            node.set("stroke-width", fmt(adjusted_width))
            node.set("stroke-linecap", "round")
            node.set("stroke-linejoin", "round")
            set_style(node, "stroke-width", fmt(adjusted_width))
        if color_requested and valid_color:
            if visible_stroke or node.get("data-replay-fill-only") == "1":
                node.set("stroke", color)
                set_style(node, "stroke", color)
            if visible_fill or not fill:
                node.set("fill", color)
                set_style(node, "fill", color)

    groups = semantic_groups()
    boxes = [(node, group_bbox(node)) for node in groups]
    boxes = [(node, box) for node, box in boxes if box is not None]
    spacing_requested = any(key in overrides for key in ("letter_spacing", "word_spacing", "line_height")) or any(
        abs(current - original) > 0.0001
        for current, original in ((letter, source_letter), (word, source_word), (line_height, source_line))
    )
    shifts: dict[int, float] = {id(node): 0.0 for node, _ in boxes}
    line_shifts: dict[int, float] = {id(node): 0.0 for node, _ in boxes}
    line_count = 1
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
        heights = [max(1.0, box[3] - box[1]) for _, box in boxes]
        threshold = max(10.0, statistics.median(heights) * 0.75)

        def physical_lines() -> list[list[tuple[ET.Element, tuple[float, float, float, float]]]]:
            rows = []
            for entry in sorted(boxes, key=lambda item: ((item[1][1] + item[1][3]) / 2, item[1][0])):
                cy = (entry[1][1] + entry[1][3]) / 2
                row_cy = statistics.mean((box[1] + box[3]) / 2 for _, box in rows[-1]) if rows else None
                if row_cy is None or abs(cy - row_cy) > threshold:
                    rows.append([entry])
                else:
                    rows[-1].append(entry)
            return rows

        if explicit and all(line is not None for _, line in explicit):
            grouped = {
                line: [entry for entry, item_line in explicit if item_line == line]
                for line in sorted({line for _, line in explicit if line is not None})
            }
            lines = list(grouped.values()) if len(grouped) > 1 else physical_lines()
        else:
            lines = physical_lines()
        line_count = len(lines)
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
        key in overrides for key in ("font_size", "letter_spacing", "word_spacing", "line_height", "skew_x", "stroke_width")
    )
    if geometry_requested:
        selected = {id(node) for node, _ in boxes}
        parents = {child: parent for parent in root.iter() for child in parent}
        for node, _ in boxes:
            parent = parents.get(node)
            while parent is not None and id(parent) not in selected:
                if parent.get("data-source-skew-container") == "1":
                    parent.attrib.pop("transform", None)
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
        pressure = max((positive(node.get("data-pressure-scale")) or 1.0 for node in ink_nodes()), default=1.0)
        ink_pad = max(1.0, (width or base_stroke) * pressure / 2 + 1.0)
        line_pad = abs(line_height - source_line) * base_font / 2 if line_count == 1 else 0.0
        skew_offset = max(0.0, -tangent * base_height * scale) - min_x + ink_pad
        y_offset = -min_y + ink_pad + line_pad
        final_width = max(1.0, base_width * scale + abs(tangent) * base_height * scale + max_x - min_x + 2 * ink_pad)
        final_height = max(1.0, base_height * scale + max_y - min_y + 2 * (ink_pad + line_pad))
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
    "diagram_raw_output_xml",
    "_extract_thinking_text",
    "_reference_trace_copy_ratio",
    "_safe_float",
    "_xml_escape",
    "rasterize",
    "restyle_svg",
]
