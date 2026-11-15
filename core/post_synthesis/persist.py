from __future__ import annotations

import base64
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageOps

from ..pre_synthesis.context_synth import _read_image, source_bundle
from ..pre_synthesis.segmentor import segment_and_classify_image
from ..synthesis.configs import merge_style, raw_canvas_to_strokes
from ..synthesis.models import AgentResult, InkDocument
from ..synthesis.modes import normalize_mode
from .render import save_debug_svg, save_document_json, save_png, save_svg_text
from ..utils.tools import to_svg
from ..utils.svgio import inline_attrs, strip_namespaces, style_hints, xml_tag
from ..utils.helpers import rasterize, restyle_svg
from .compose import HandwritingAgentHelpers as _Compose


class HandwritingAgentHelpers(_Compose):
    @staticmethod
    def _normalize_context_source_image(image: Image.Image, max_dim: int = 1600) -> Image.Image:
        output = ImageOps.exif_transpose(image).convert("RGB")
        if max(output.size) > max_dim:
            output.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return output

    @staticmethod
    def _blank_ref_doc(*, text: str, style: dict[str, Any], width: int, height: int) -> InkDocument:
        return InkDocument(text, [], [], dict(style), max(1, int(width)), max(1, int(height)))

    @staticmethod
    def _source_image_svg(path: Path, width: int, height: int) -> str:
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
        return (
            f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">'
            f'<image href="data:image/png;base64,{payload}" width="{width}" height="{height}" '
            'preserveAspectRatio="none"/></svg>'
        )

    @staticmethod
    def _context_paths(out_prefix: str) -> dict[str, Path]:
        directory = HandwritingAgentHelpers._context_dir_for_prefix(out_prefix)
        if directory is None:
            raise ValueError("Missing context directory for output prefix.")
        return {
            "dir": directory,
            "context_xml": directory / "context.xml",
            "context_meta": directory / "preset_meta.json",
            "context_debug": directory / "preset_debug.svg",
            "preset_json": directory / "preset.json",
            "preset_png": directory / "preset.png",
            "preset_svg": directory / "sample_converted.svg",
            "preset_grid": directory / "preset_grid.svg",
            "font_source_png": directory / "sample_image.png",
            "input_canvas_json": directory / "input_canvas.json",
            "annotation_json": directory / "annotation.json",
            "glyph_bank_xml": directory / "glyph_bank.xml",
            "glyph_bank_svg": directory / "glyph_bank.svg",
        }

    @staticmethod
    def _save_optional_raw(out_prefix: str, raw_output: str | None) -> str | None:
        if not raw_output:
            return None
        text = str(raw_output)
        suffix = ".xml" if text.strip().startswith("<") and text.strip().endswith(">") else ".txt"
        path = Path(f"{out_prefix}_llm_raw{suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)

    @staticmethod
    def _save_optional_debug_svg(out_prefix: str, doc: Any) -> str | None:
        style = dict(getattr(doc, "style", {}) or {})
        if "grid_cols" not in style or "grid_rows" not in style:
            return None
        path = f"{out_prefix}_debug.svg"
        try:
            save_debug_svg(doc, path)
        except Exception:
            return None
        return path

    @staticmethod
    def _save_json_svg_outputs(out_prefix: str, doc: Any, svg_text: str | None) -> tuple[str, str]:
        json_path, svg_path = f"{out_prefix}.json", f"{out_prefix}.svg"
        save_document_json(doc, json_path)
        bg = str((getattr(doc, "style", {}) or {}).get("paper_bg") or "white")
        save_svg_text(str(svg_text) if svg_text is not None else to_svg(doc, bg=bg), svg_path)
        return json_path, svg_path

    @staticmethod
    def _render_canvas_strokes_to_image(input_canvas: dict[str, Any]) -> dict[str, Any] | None:
        strokes = list(input_canvas.get("strokes", []) or [])
        if not strokes:
            return None
        width = max(1, int(input_canvas.get("width", 800) or 800))
        height = max(1, int(input_canvas.get("height", 400) or 400))
        color = str(input_canvas.get("stroke_color", "#000000") or "#000000")
        color = color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#000000"
        stroke_width = max(1, round(float(input_canvas.get("stroke_width", 3) or 3)))
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for stroke in strokes:
            values = (
                stroke if isinstance(stroke, list) else stroke.get("points", []) if isinstance(stroke, dict) else []
            )
            points = [
                (float(p.get("x", 0)), float(p.get("y", 0))) if isinstance(p, dict) else (float(p[0]), float(p[1]))
                for p in values
                if isinstance(p, dict) or len(p) >= 2
            ]
            if len(points) > 1:
                draw.line(points, fill=color, width=stroke_width, joint="curve")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return {"base64": base64.b64encode(buffer.getvalue()).decode("ascii"), "type": "image/png"}

    @classmethod
    def _save_preset_context_assets(
        cls,
        *,
        out_prefix: str,
        ref_doc: InkDocument,
        ref_svg: str,
        context_text: str,
        context_meta: dict[str, Any],
    ) -> dict[str, Path]:
        paths = cls._context_paths(out_prefix)
        paths["dir"].mkdir(parents=True, exist_ok=True)
        paths["context_xml"].write_text(str(context_text or ""), encoding="utf-8")
        paths["context_meta"].write_text(json.dumps(context_meta or {}, ensure_ascii=False, indent=2), encoding="utf-8")
        save_document_json(ref_doc, paths["preset_json"])
        svg = str(ref_svg or "").strip() or to_svg(ref_doc)
        save_svg_text(svg, paths["preset_svg"])
        save_svg_text(svg, paths["preset_grid"])
        save_svg_text(svg, paths["context_debug"])
        try:
            rasterize(paths["preset_svg"], paths["preset_png"])
        except Exception:
            save_png(ref_doc, paths["preset_png"])
        return paths

    def _save_source_context_assets(
        self,
        *,
        out_prefix: str,
        target_text: str,
        style: dict[str, Any],
        input_image: dict[str, Any],
        bundle: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        paths = self._context_paths(out_prefix)
        paths["dir"].mkdir(parents=True, exist_ok=True)
        for path in paths["dir"].iterdir():
            if path.is_file():
                path.unlink()
        image = self._normalize_context_source_image(_read_image(input_image).convert("RGB"))
        image.save(paths["font_source_png"])
        hint = str(style.get("sample_reference_text_hint") or target_text or "")
        bundle = bundle or source_bundle({"path": str(paths["font_source_png"])}, target_text, hint)
        svg = str(bundle["raw_svg"])
        paths["preset_svg"].write_text(svg, encoding="utf-8")
        paths["glyph_bank_xml"].write_text(str(bundle["glyph_bank_xml"]), encoding="utf-8")
        paths["glyph_bank_svg"].write_text(str(bundle["glyph_bank_svg"]), encoding="utf-8")
        return paths

    @staticmethod
    def _raw_output_path_for_prefix(out_prefix: str) -> Path | None:
        for suffix in ("_llm_raw.xml", "_llm_raw.txt"):
            path = Path(f"{out_prefix}{suffix}")
            if path.exists():
                return path
        return None

    @staticmethod
    def _raw_svg_path_for_prefix(out_prefix: str) -> Path:
        return Path(f"{out_prefix}_raw_svg.xml")

    @staticmethod
    def _restyle_source(payload: dict[str, Any], svg_path: Path) -> str:
        style = dict(payload.get("style") or {})
        direct = style.get("source_raw_svg_edit_mode")
        keys = (
            ("source_edit_svg_text", "source_svg_text")
            if direct
            else ("source_edit_svg_text", "source_model_svg_text", "source_svg_text")
        )
        return next(
            (str(style[key]) for key in keys if str(style.get(key, "")).lstrip().startswith("<svg")),
            svg_path.read_text(encoding="utf-8"),
        )

    @staticmethod
    def _typography(style: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "stroke_width",
            "text_color",
            "paper_bg",
            "font_size",
            "letter_spacing",
            "word_spacing",
            "line_height",
            "skew_x",
        )
        return {
            **{key: style[key] for key in keys if style.get(key) is not None},
            **{key: value for key, value in overrides.items() if value is not None},
        }

    @staticmethod
    def _svg_size(root: ET.Element) -> tuple[int, int]:
        values = re.split(r"[\s,]+", str(root.get("viewBox", "") or "").strip())
        if len(values) == 4:
            return max(1, round(float(values[2]))), max(1, round(float(values[3])))
        width = float(re.sub(r"[^0-9.+-]", "", str(root.get("width") or "0")) or 0)
        height = float(re.sub(r"[^0-9.+-]", "", str(root.get("height") or "0")) or 0)
        return max(1, round(width)), max(1, round(height))

    def _direct_sync_saved_output_from_svg(
        self,
        *,
        out_prefix: str,
        raw_svg_text: str,
        saved_payload: dict[str, Any] | None = None,
        raw_output_path: Path | None = None,
        summary: str = "Updated generated assets from SVG.",
    ) -> AgentResult:
        cleaned = inline_attrs(strip_namespaces(str(raw_svg_text or "").strip()))
        try:
            root = ET.fromstring(cleaned)
        except ET.ParseError as exc:
            raise ValueError(f"Edited raw SVG is not valid XML: {exc}") from exc
        if xml_tag(root.tag) != "svg":
            raise ValueError("Edited raw SVG must have <svg> as the root element.")
        json_path = Path(f"{out_prefix}.json")
        payload = dict(saved_payload or {})
        if not payload and json_path.exists():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
        width, height = self._svg_size(root)
        payload.update(canvas_width=width, canvas_height=height)
        style = payload.setdefault("style", {})
        style["source_svg_text"] = cleaned
        style.update(style_hints(cleaned))
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs = {
            "svg": Path(f"{out_prefix}.svg"),
            "png": Path(f"{out_prefix}.png"),
            "raw": self._raw_svg_path_for_prefix(out_prefix),
            "paper": Path(f"{out_prefix}_paper.svg"),
            "paper_debug": Path(f"{out_prefix}_paper_debug.svg"),
            "grid": Path(f"{out_prefix}_paper_grid.svg"),
            "debug": Path(f"{out_prefix}_debug.svg"),
            "debug_rough": Path(f"{out_prefix}_debug_rough.svg"),
            "rough": Path(f"{out_prefix}_rough.svg"),
        }
        for key, path in outputs.items():
            if key != "png":
                save_svg_text(cleaned, path)
        rasterize(outputs["svg"], outputs["png"])
        return AgentResult(
            str(json_path),
            str(outputs["svg"]),
            str(outputs["png"]),
            summary,
            svg_paper_path=str(outputs["paper"]),
            debug_paper_svg_path=str(outputs["paper_debug"]),
            paper_grid_svg_path=str(outputs["grid"]),
            raw_output_path=str(raw_output_path) if raw_output_path else None,
            raw_svg_path=str(outputs["raw"]),
            debug_svg_path=str(outputs["debug"]),
            debug_rough_svg_path=str(outputs["debug_rough"]),
        )

    def restyle_saved_output(self, *, out_prefix: str, style_overrides: dict[str, Any] | None = None) -> AgentResult:
        json_path = Path(f"{out_prefix}.json")
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        saved_style = dict(payload.get("style") or {})
        overrides = {key: value for key, value in dict(style_overrides or {}).items() if value is not None}
        saved_style.update(overrides)
        payload["style"] = saved_style
        svg_path = Path(f"{out_prefix}.svg")
        if not svg_path.exists():
            raise ValueError("Saved SVG output is missing for this run.")
        effective = self._typography(saved_style, overrides)
        render_style = {**saved_style, "text": str(payload.get("text", "") or "")}
        svg = restyle_svg(self._restyle_source(payload, svg_path), style_overrides=effective, saved_style=render_style)
        return self._direct_sync_saved_output_from_svg(
            out_prefix=out_prefix,
            raw_svg_text=svg,
            saved_payload=payload,
            raw_output_path=self._raw_output_path_for_prefix(out_prefix),
            summary="Updated typography and regenerated matching SVG/PNG assets.",
        )

    def update_saved_source_raw_svg(
        self,
        *,
        out_prefix: str,
        raw_svg_text: str,
        style_overrides: dict[str, Any] | None = None,
    ) -> AgentResult:
        json_path = Path(f"{out_prefix}.json")
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        style = dict(payload.get("style") or {})
        overrides = dict(style_overrides or {})
        style.update({key: value for key, value in overrides.items() if value is not None})
        style.update(
            source_edit_svg_text=raw_svg_text,
            source_raw_svg_edit_mode="direct_svg_sync",
            source_raw_svg_direct_sync=True,
        )
        payload["style"] = style
        effective = self._typography(style, overrides)
        svg = restyle_svg(
            raw_svg_text, style_overrides=effective, saved_style={**style, "text": str(payload.get("text", "") or "")}
        )
        return self._direct_sync_saved_output_from_svg(
            out_prefix=out_prefix,
            raw_svg_text=svg,
            saved_payload=payload,
            raw_output_path=self._raw_output_path_for_prefix(out_prefix),
            summary="Updated generated assets directly from edited raw SVG.",
        )

    def _load_saved_context_bundle(
        self, *, out_prefix: str
    ) -> tuple[dict[str, Path], str, dict[str, Any], InkDocument, str]:
        paths = self._context_paths(out_prefix)
        required = (paths["context_xml"], paths["context_meta"], paths["preset_json"])
        if not all(path.exists() for path in required):
            raise ValueError("Saved handwriting context is missing. Prepare the edit canvas again.")
        context = paths["context_xml"].read_text(encoding="utf-8")
        meta = json.loads(paths["context_meta"].read_text(encoding="utf-8"))
        doc = InkDocument.from_dict(json.loads(paths["preset_json"].read_text(encoding="utf-8")))
        svg = paths["preset_svg"].read_text(encoding="utf-8") if paths["preset_svg"].exists() else to_svg(doc)
        return paths, context, meta, doc, svg

    @staticmethod
    def _edited_boxes(meta: dict[str, Any], boxes: list[dict[str, Any]]) -> dict[str, Any]:
        if not boxes:
            return meta
        normalized = []
        for index, box in enumerate(boxes):
            try:
                x0, x1 = sorted((float(box.get("x0", 0)), float(box.get("x1", 0))))
                y0, y1 = sorted((float(box.get("y0", 0)), float(box.get("y1", 0))))
            except (TypeError, ValueError):
                continue
            if x1 > x0 and y1 > y0:
                normalized.append(
                    {
                        "index": int(box.get("index", box.get("i", index))),
                        "i": int(box.get("index", box.get("i", index))),
                        "ch": str(box.get("ch", box.get("label", "")) or ""),
                        "x0": x0,
                        "x1": x1,
                        "y0": y0,
                        "y1": y1,
                        "line": int(box.get("line", 0) or 0),
                    }
                )
        meta["font_source_char_boxes"] = normalized
        return meta

    def _edit_payload(self, mode: str, out_prefix: str, meta: dict[str, Any], doc: InkDocument) -> dict[str, Any]:
        paths = self._context_paths(out_prefix)
        size = dict(meta.get("font_source_size") or {})
        width = int(size.get("width", doc.canvas_width) or doc.canvas_width)
        height = int(size.get("height", doc.canvas_height) or doc.canvas_height)
        boxes = list(meta.get("font_source_char_boxes", []) or meta.get("char_boxes_px", []) or [])
        return {
            "mode": mode,
            "out_prefix": out_prefix,
            "text": str(meta.get("target_text", "") or ""),
            "source_text": str(meta.get("source_text", "") or ""),
            "target_text": str(meta.get("target_text", "") or ""),
            "interaction_mode": str(meta.get("interaction_mode", "non_conversational") or "non_conversational"),
            "box_space": "source_px",
            "boxes": boxes,
            "grid": {"cols": width, "rows": height},
            "canvas": {"width": width, "height": height},
            "paths": {key: str(path) for key, path in paths.items() if key != "dir"},
            "writing_style_profile_path": None,
        }

    def prepare_image_edit(
        self,
        *,
        text: str,
        out_prefix: str,
        style_overrides: dict[str, Any] | None = None,
        input_image: dict[str, Any] | None = None,
        interaction_mode: str = "non_conversational",
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        if not str(text or "").strip() or input_image is None:
            raise ValueError("`text` and `input_image` are required for handwriting imitation.")
        paths = self._context_paths(out_prefix)
        paths["dir"].mkdir(parents=True, exist_ok=True)
        image = self._normalize_context_source_image(_read_image(input_image).convert("RGB"), max_dim=1600)
        image.save(paths["font_source_png"])
        style = merge_style(style_overrides)
        segmented = segment_and_classify_image(
            str(paths["font_source_png"]),
            transcript_hint=self._classification_hint_text(text),
            provider=provider,
            model=model,
            thinking_level=str(style.get("thinking_level") or "medium").strip().lower(),
            thinking_enabled=self._thinking(style),
        )
        boxes = [
            {key: box[key] for key in ("index", "x0", "y0", "x1", "y1", "angle", "ch", "confidence") if key in box}
            for box in segmented.get("boxes", [])
        ]
        source_text = str(segmented.get("transcript") or text)
        style.update(paper_bg=segmented.get("background_color", "#ffffff"))
        doc = self._blank_ref_doc(text=source_text, style=style, width=image.width, height=image.height)
        svg = self._source_image_svg(paths["font_source_png"], image.width, image.height)
        context, meta = self._build_context_payload(source_text, str(style.get("glyph_style", "gauntly")), doc, style)
        meta.update(
            style=style,
            source="input_handwriting_image",
            source_text=source_text,
            target_text=str(text).strip(),
            interaction_mode=normalize_mode(interaction_mode),
            synthesis_method="source_style_adaptation_llm",
            font_source_png_path=str(paths["font_source_png"]),
            font_source_size={"width": image.width, "height": image.height},
            font_source_char_boxes=boxes,
            edit_box_space="source_px",
        )
        self._save_preset_context_assets(
            out_prefix=out_prefix, ref_doc=doc, ref_svg=svg, context_text=context, context_meta=meta
        )
        paths["annotation_json"].write_text(
            json.dumps(segmented.get("llm_ocr_annotation") or {}, indent=2), encoding="utf-8"
        )
        payload = self._edit_payload("image", out_prefix, meta, doc)
        payload["summary"] = "Image context prepared."
        return payload

    def prepare_stroke_edit(
        self,
        *,
        text: str,
        out_prefix: str,
        style_overrides: dict[str, Any] | None = None,
        input_canvas: dict[str, Any] | None = None,
        interaction_mode: str = "non_conversational",
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        canvas = dict(input_canvas or {})
        strokes = raw_canvas_to_strokes(
            list(canvas.get("strokes", []) or []), float((style_overrides or {}).get("stroke_width", 2.2))
        )
        if not strokes:
            raise ValueError("`input_canvas` with at least one stroke is required.")
        style = merge_style(style_overrides)
        doc = InkDocument("", strokes, [], style, int(canvas.get("width", 1200)), int(canvas.get("height", 260)))
        paths = self._context_paths(out_prefix)
        paths["dir"].mkdir(parents=True, exist_ok=True)
        save_png(doc, paths["font_source_png"])
        paths["input_canvas_json"].write_text(json.dumps(canvas, ensure_ascii=False, indent=2), encoding="utf-8")
        payload = self.prepare_image_edit(
            text=text,
            out_prefix=out_prefix,
            style_overrides=style,
            input_image={"path": str(paths["font_source_png"])},
            interaction_mode=interaction_mode,
            provider=provider,
            model=model,
        )
        payload.update(mode="stroke", summary="Stroke context prepared.")
        return payload

    def save_edited_image_context(
        self,
        *,
        out_prefix: str,
        edited_boxes: list[dict[str, Any]],
        target_text: str | None = None,
        style_overrides: dict[str, Any] | None = None,
        interaction_mode: str = "non_conversational",
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        del provider, model
        _, context, meta, doc, svg = self._load_saved_context_bundle(out_prefix=out_prefix)
        meta = self._edited_boxes(meta, edited_boxes)
        meta["target_text"] = str(target_text or meta.get("target_text", "")).strip()
        meta["interaction_mode"] = normalize_mode(interaction_mode)
        meta["style"] = merge_style(style_overrides, dict(meta.get("style") or {}))
        doc.style.update(meta["style"])
        self._save_preset_context_assets(
            out_prefix=out_prefix, ref_doc=doc, ref_svg=svg, context_text=context, context_meta=meta
        )
        payload = self._edit_payload("image", out_prefix, meta, doc)
        payload["summary"] = "Edited image context saved."
        return payload

    def save_edited_stroke_context(self, **kwargs: Any) -> dict[str, Any]:
        payload = self.save_edited_image_context(**kwargs)
        payload.update(mode="stroke", summary="Edited stroke context saved.")
        return payload

    def generate_from_edited_image_context(
        self,
        *,
        out_prefix: str,
        edited_boxes: list[dict[str, Any]],
        target_text: str | None = None,
        style_overrides: dict[str, Any] | None = None,
        interaction_mode: str = "non_conversational",
        provider: str | None = None,
        model: str | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentResult:
        saved = self.save_edited_image_context(
            out_prefix=out_prefix,
            edited_boxes=edited_boxes,
            target_text=target_text,
            style_overrides=style_overrides,
            interaction_mode=interaction_mode,
        )
        text = str(saved.get("target_text") or "").strip()
        if not text:
            raise ValueError("`target_text` is required to generate from edited handwriting.")
        _, _, meta, _, _ = self._load_saved_context_bundle(out_prefix=out_prefix)
        source = Path(str(meta.get("font_source_png_path") or self._context_paths(out_prefix)["font_source_png"]))
        if not source.exists():
            raise ValueError("Saved handwriting source image is missing.")
        style = merge_style(style_overrides, dict(meta.get("style") or {}))
        return self.generate(
            text=text,
            out_prefix=out_prefix,
            style_overrides=style,
            use_agent=True,
            provider=provider,
            model=model,
            planning_mode="svg_source",
            mode=normalize_mode(interaction_mode),
            input_image={"path": str(source), "type": "image/png"},
            progress_callback=progress_callback,
        )

    def generate_from_edited_stroke_context(self, **kwargs: Any) -> AgentResult:
        return self.generate_from_edited_image_context(**kwargs)
