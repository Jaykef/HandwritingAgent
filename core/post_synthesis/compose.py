from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

from ..pre_synthesis.context_synth import _read_image
from ..synthesis.configs import merge_style
from ..utils.helpers import _charwise_raw_output_xml, _xml_escape
from ..utils.svgio import strip_namespaces, style_hints, xml_tag


class HandwritingAgentHelpers:
    @staticmethod
    def _context_dir_for_prefix(out_prefix: str | None) -> Path | None:
        if not out_prefix:
            return None
        output = Path(out_prefix)
        directory = output.parent / "context"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @staticmethod
    def _align_char_ranges_to_text_indices(text: str, ranges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output, cursor = [], 0
        for item in ranges:
            if not isinstance(item, dict):
                continue
            char = str(item.get("ch", "") or "")[:1]
            index = next(
                (i for i in range(cursor, len(text)) if (not char or text[i] == char) and not text[i].isspace()), None
            )
            if index is None:
                continue
            output.append({**item, "index": index})
            cursor = index + 1
        return output

    @staticmethod
    def _sample_points_to_cells(
        points: list[Any], width: float, height: float, cols: int = 120, rows: int = 140, max_points: int = 10
    ) -> list[str]:
        raw = [(float(point.x), float(point.y)) for point in points]
        if len(raw) < 2:
            return []
        count = min(len(raw), max(2, int(max_points)))
        sampled = [raw[round(index * (len(raw) - 1) / max(1, count - 1))] for index in range(count)]
        tokens = []
        for x, y in sampled:
            token = f"x{max(1, min(cols, round(1 + x / max(width, 1) * (cols - 1))))}y{max(1, min(rows, round(1 + (height - y) / max(height, 1) * (rows - 1))))}"
            if not tokens or token != tokens[-1]:
                tokens.append(token)
        return tokens if len(tokens) > 1 else [*tokens, tokens[0]] if tokens else []

    @staticmethod
    def _char_boxes_px_to_grid(
        boxes_px: list[dict[str, Any]], canvas_width: float, canvas_height: float, cols: int = 120, rows: int = 140
    ) -> list[dict[str, Any]]:
        output = []
        for item in boxes_px:
            x0, x1 = sorted((float(item.get("x0", 0)), float(item.get("x1", 0))))
            y0, y1 = sorted((float(item.get("y0", 0)), float(item.get("y1", 0))))
            output.append(
                {
                    **item,
                    "x0": max(1, min(cols, round(1 + x0 / max(canvas_width, 1) * (cols - 1)))),
                    "x1": max(1, min(cols, round(1 + x1 / max(canvas_width, 1) * (cols - 1)))),
                    "y0": max(1, min(rows, round(1 + (canvas_height - y1) / max(canvas_height, 1) * (rows - 1)))),
                    "y1": max(1, min(rows, round(1 + (canvas_height - y0) / max(canvas_height, 1) * (rows - 1)))),
                }
            )
        return output

    def _build_context_payload(
        self,
        text: str,
        glyph_style: str,
        ref_doc: Any,
        ref_style: dict[str, Any],
        seed: int | None = None,
        external_alphabet_bank_xml: str | None = None,
        external_phrase_bank_xml: str | None = None,
        include_phrase_bank: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        del seed, include_phrase_bank
        style = dict(getattr(ref_doc, "style", {}) or {})
        style.update(ref_style or {})
        width = max(1, int(getattr(ref_doc, "canvas_width", 1) or 1))
        height = max(1, int(getattr(ref_doc, "canvas_height", 1) or 1))
        cols = max(2, int(style.get("context_cols", 180) or 180))
        rows = max(2, int(style.get("context_rows", 210) or 210))
        ranges = self._align_char_ranges_to_text_indices(text, list(style.get("char_ranges", []) or []))
        strokes = list(getattr(ref_doc, "strokes", []) or [])
        boxes_px, boxes_grid, samples = [], [], []
        for fallback, item in enumerate(ranges):
            index = int(item.get("index", fallback))
            if not 0 <= index < len(text) or text[index].isspace():
                continue
            start, end = int(item.get("start", -1)), int(item.get("end", -1))
            selected = strokes[max(0, start) : min(len(strokes), end + 1)]
            points = [point for stroke in selected for point in list(getattr(stroke, "points", []) or [])]
            if not points:
                continue
            x0, x1 = min(point.x for point in points), max(point.x for point in points)
            y0, y1 = min(point.y for point in points), max(point.y for point in points)
            px = {
                "index": index,
                "ch": text[index],
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "line": int(item.get("line", 0) or 0),
            }
            grid = self._char_boxes_px_to_grid(
                boxes_px=[px], canvas_width=width, canvas_height=height, cols=cols, rows=rows
            )[0]
            boxes_px.append(px)
            boxes_grid.append(grid)
            stroke_xml = []
            for number, stroke in enumerate(selected, 1):
                tokens = self._sample_points_to_cells(
                    stroke.points, width, height, cols, rows, int(style.get("max_points_per_stroke", 200) or 200)
                )
                if len(tokens) < 2:
                    continue
                times = " ".join(f"{i / max(1, len(tokens) - 1):.2f}" for i in range(len(tokens)))
                stroke_xml.append(
                    f"<s{number}><points>{' '.join(tokens)}</points><t_values>{times}</t_values></s{number}>"
                )
            if stroke_xml:
                samples.append(f'<c i="{index}" ch="{escape(text[index], quote=True)}">{"".join(stroke_xml)}</c>')

        def box_xml(box: dict[str, Any]) -> str:
            return (
                f'<c i="{int(box["index"])}" ch="{escape(str(box.get("ch", "")), quote=True)}" '
                f'x0="{round(float(box["x0"]), 2)}" x1="{round(float(box["x1"]), 2)}" '
                f'y0="{round(float(box["y0"]), 2)}" y1="{round(float(box["y1"]), 2)}" '
                f'line="{int(box.get("line", 0))}"/>'
            )

        meta_values = {
            "glyph_style": glyph_style,
            "stroke_width": float(style.get("stroke_width", 2.2) or 2.2),
            "letter_spacing": float(style.get("letter_spacing", 1) or 1),
            "word_spacing": float(style.get("word_spacing", 0) or 0),
            "font_size": float(style.get("font_size", 60) or 60),
            "line_height": float(style.get("line_height", 0.8) or 0.8),
            "skew_x": float(style.get("skew_x", 0) or 0),
            "spacing": float(style.get("spacing", 10) or 10),
            "speed": float(style.get("speed", 10) or 10),
            "text_color": str(style.get("text_color", "#000000") or "#000000"),
        }
        attrs = " ".join(f'{key}="{escape(str(value), quote=True)}"' for key, value in meta_values.items())
        parts = [
            f'<preset_font_reference source="context_synth" format="compact_grid"><meta {attrs}/>',
            f"<text>{escape(text)}</text>",
            '<char_boxes frame="px">',
            *(box_xml(box) for box in boxes_px),
            "</char_boxes>",
            f'<char_boxes_grid frame="grid" x="1..{cols}" y="1..{rows}">',
            *(box_xml(box) for box in boxes_grid),
            "</char_boxes_grid>",
            f'<char_samples frame="grid" x="1..{cols}" y="1..{rows}">',
            *samples,
            "</char_samples>",
        ]
        if external_alphabet_bank_xml:
            parts.append(str(external_alphabet_bank_xml).strip())
        if external_phrase_bank_xml:
            parts.append(str(external_phrase_bank_xml).strip())
        parts.append("</preset_font_reference>")
        metadata = {
            **meta_values,
            "preset_canvas": {"width": width, "height": height},
            "char_boxes_px": boxes_px,
            "char_boxes_grid": boxes_grid,
            "char_boxes_grid_space": {"cols": cols, "rows": rows},
            "context_cols": cols,
            "context_rows": rows,
            "context_sample_chars": len(samples),
            "source": "context_synth",
        }
        return "\n".join(parts), metadata

    @staticmethod
    def _source_style_settings(style: dict[str, Any] | None) -> dict[str, Any]:
        normalized = dict(merge_style(style) or {})
        for key in ("font_width", "font_width_user_set", "char_width", "char_height", "spacing", "line_gap"):
            normalized.pop(key, None)
        return normalized

    @staticmethod
    def _enabled(style: dict[str, Any] | None, key: str) -> bool:
        return str((style or {}).get(key, "no") or "no").strip().lower() in {"yes", "true", "1", "on"}

    @classmethod
    def _diagram_mode_enabled(cls, style: dict[str, Any] | None) -> bool:
        return cls._enabled(style, "diagram_mode")

    @classmethod
    def _expression_mode_enabled(cls, style: dict[str, Any] | None) -> bool:
        return cls._enabled(style, "expression_mode")

    @staticmethod
    def _expression_latex_value(style: dict[str, Any] | None) -> str:
        return str((style or {}).get("expression_latex", "") or "").strip()

    @staticmethod
    def _source_prompt_canvas(
        text: str,
        style: dict[str, Any] | None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        lines = str(text or "").split("\n") or [""]
        source = dict(metrics or {})
        size = max(1.0, float((style or {}).get("font_size", 60) or 60))
        measured_height = max(1.0, float(source.get("height", 0) or size))
        ink_height = max(1.0, float(source.get("ink_height", 0) or size))
        source_size = max(1.0, float(source.get("font_size", ink_height) or ink_height))
        scale = size / source_size if float((style or {}).get("font_size_user_set", 0) or 0) >= 0.5 else 1.0
        line_height = max(0.2, float((style or {}).get("line_height", 1) or 1))
        ink_height *= scale
        padding = max(2.0, (measured_height - float(source.get("ink_height", 0) or 0)) * scale)
        line_box = ink_height + padding
        height = max(1, round(line_box + max(0, len(lines) - 1) * ink_height * line_height))
        advance = max(1.0, size * 0.86)
        width = max(1, round(padding + max(map(len, lines), default=0) * advance + padding))
        middle = round(padding / 2 + ink_height)
        cols = max(2, min(480, int((style or {}).get("context_cols", 0) or round(width / 8))))
        rows = max(24, min(180, round(height / max(1, width / cols))))
        return {
            "width": width,
            "height": height,
            "guide_top_y": round(max(0, middle - ink_height * 0.62)),
            "guide_mid_y": middle,
            "guide_bottom_y": round(min(height, middle + max(1, ink_height * 0.18))),
            "grid_cols": cols,
            "grid_rows": rows,
        }

    def _source_diagram_prompt_canvas(
        self, input_image: dict[str, Any] | None, style: dict[str, Any] | None
    ) -> dict[str, int]:
        try:
            image = _read_image(input_image)
            width, height = max(240, min(4096, image.width)), max(120, min(4096, image.height))
        except Exception:
            return self._source_prompt_canvas("", style)
        cols = max(60, min(6000, round(float((style or {}).get("context_cols", width) or width))))
        rows = max(60, min(4000, round(float((style or {}).get("context_rows", height) or height))))
        return {
            "width": width,
            "height": height,
            "guide_top_y": round(height * 0.34),
            "guide_mid_y": round(height * 0.5),
            "guide_bottom_y": round(height * 0.68),
            "grid_cols": cols,
            "grid_rows": rows,
        }

    @classmethod
    def _source_merge_llm_style_hints(cls, style: dict[str, Any] | None, raw_svg_text: str) -> dict[str, Any]:
        merged, hints = cls._source_style_settings(style), style_hints(raw_svg_text)
        for key in ("stroke_width", "font_size", "letter_spacing", "word_spacing", "line_height", "skew_x"):
            measured = merged.get(f"sample_{key}")
            if measured is not None and float(merged.get(f"{key}_user_set", 0) or 0) < 0.5:
                merged[key] = float(measured)
            elif hints.get(key) is not None and float(merged.get(f"{key}_user_set", 0) or 0) < 0.5:
                merged[key] = float(hints[key])
        for key in ("text_color", "paper_bg"):
            value = str(hints.get(key, "") or "").strip()
            if value and value != "none" and float(merged.get(f"{key}_user_set", 0) or 0) < 0.5:
                merged[key] = value
        return merged

    @staticmethod
    def _source_svg_style_block(style: dict[str, Any], *, grid_cols: int, grid_rows: int) -> str:
        color = str(style.get("text_color", "#000000") or "#000000")
        width = max(0.1, float(style.get("stroke_width", 2.2) or 2.2))
        size = max(8, float(style.get("font_size", 60) or 60))
        letter = float(style.get("letter_spacing", 1) or 1)
        word = float(style.get("word_spacing", 0) or 0)
        line = float(style.get("line_height", 1) or 1)
        skew = float(style.get("skew_x", 0) or 0)
        guide = str(style.get("guideline_color", "#9fb7d5") or "#9fb7d5")
        return (
            "<style>\n.handwriting {\n"
            f"  --font-size: {size:.1f}; --letter-spacing: {letter:.2f}; --word-spacing: {word:.2f}; --line-height: {line:.2f};\n"
            f"  fill: none; stroke: {color}; stroke-width: {width:.2f}; stroke-linecap: round; stroke-linejoin: round; transform: skewX({skew:.2f}deg);\n"
            "}\n.guideline {\n"
            f"  --grid-cols: {grid_cols}; --grid-rows: {grid_rows}; stroke: {guide}; stroke-width: 1.2; stroke-dasharray: 8 6; fill: none;\n"
            "}\n</style>"
        )

    @staticmethod
    def _stroke_answer_xml(index: int, ch: str, strokes: list[dict[str, Any]], label: str = "") -> str:
        blocks = []
        for number, stroke in enumerate(strokes, 1):
            points = [(round(float(x)), round(float(y))) for x, y in list(stroke.get("points", []) or [])]
            if len(points) < 2:
                continue
            times = list(stroke.get("t_values", []) or [])
            if len(times) != len(points):
                times = [i / max(1, len(points) - 1) for i in range(len(points))]
            blocks.append(
                f"<s{number}><points>{' '.join(f'x{x}y{y}' for x, y in points)}</points>"
                f"<t_values>{' '.join(f'{value:.2f}' for value in times)}</t_values></s{number}>"
            )
        escaped = _xml_escape(ch[:1])
        return (
            f'<answer><char i="{index}" ch="{escaped}" label="{_xml_escape(label or ch[:1])}">'
            f'<target i="{index}" ch="{escaped}"/><strokes>{"".join(blocks)}</strokes></char></answer>'
        )

    @classmethod
    def _charwise_raw_output_from_items(
        cls,
        *,
        text: str,
        accepted_chars: list[dict[str, Any]],
        provider: str,
        model: str,
        mode: str,
        thinking: str = "",
        include_thinking: bool = True,
        prompt_text: str = "",
        diagram_text: str = "",
        diagram_elements: list[dict[str, Any]] | None = None,
        thinking_level: str | None = None,
    ) -> str:
        answers = []
        for position, item in enumerate(accepted_chars):
            index, ch = int(item.get("index", -1)), str(item.get("ch", "") or "")[:1]
            if index < 0 or not ch:
                continue
            answers.append(
                {
                    "index": index,
                    "ch": ch,
                    "thinking": thinking if position == 0 else "",
                    "raw_xml": cls._stroke_answer_xml(
                        index,
                        ch,
                        list(item.get("context_strokes", []) or item.get("strokes", []) or []),
                        str(item.get("label", ch) or ch),
                    ),
                }
            )
        return _charwise_raw_output_xml(
            text=text,
            provider=provider or "local",
            model=model or "runtime",
            raw_answers=answers,
            partial=False,
            mode=mode or "runtime",
            prompt_text=prompt_text,
            include_thinking=include_thinking,
            diagram_text=diagram_text,
            diagram_elements=list(diagram_elements or []),
            thinking_level=str(thinking_level or "").lower() or None,
        )

    _raw_output_from_char_strokes = _charwise_raw_output_from_items

    @staticmethod
    def _diagram_label_text_from_svg(svg_text: str) -> str:
        try:
            root = ET.fromstring(strip_namespaces(svg_text))
        except ET.ParseError:
            return ""
        labels = []
        for node in root.iter():
            classes = str(node.get("class", "") or "").split()
            if "char" not in classes:
                continue
            try:
                index = int(node.get("data-char-index", len(labels)))
            except ValueError:
                index = len(labels)
            labels.append((index, str(node.get("data-char", node.get("data-label", "")) or "")[:1]))
        if not labels:
            return ""
        result, previous = [], -1
        for index, ch in sorted(labels):
            if previous >= 0 and index > previous + 1:
                result.append(" ")
            result.append(ch)
            previous = index
        return re.sub(r"\s+", " ", "".join(result)).strip()

    @staticmethod
    def _source_svg_has_non_char_diagram_primitives(svg_text: str) -> bool:
        try:
            root = ET.fromstring(strip_namespaces(svg_text))
        except ET.ParseError:
            return False
        drawables = {"path", "circle", "ellipse", "line", "rect", "polyline", "polygon"}

        def walk(node: ET.Element, handwriting: bool = False, char: bool = False) -> bool:
            classes = set(str(node.get("class", "") or "").split())
            handwriting = handwriting or bool(classes & {"handwriting", "bond", "diagram"})
            char = char or "char" in classes or bool(node.get("data-char-index"))
            return (
                handwriting
                and not char
                and xml_tag(node.tag) in drawables
                or any(walk(child, handwriting, char) for child in node)
            )

        return walk(root)

    @staticmethod
    def _glyph_bank_order(labels: list[str]) -> list[str]:
        unique = {str(label).strip() for label in labels if len(str(label).strip()) == 1}
        return sorted(
            unique, key=lambda ch: (0 if ch.isupper() else 1 if ch.islower() else 2 if ch.isdigit() else 3, ch)
        )

    @staticmethod
    def _classification_hint_text(text: str) -> str:
        compact = "".join(ch for ch in str(text or "") if not ch.isspace())
        return compact if any(not ch.isalpha() or ord(ch) > 127 for ch in compact) else ""
