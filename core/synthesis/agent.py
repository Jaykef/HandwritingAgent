from __future__ import annotations

import re
import tempfile
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from collections.abc import Callable
from .models import AgentResult, InkDocument
from .prompts import SYSTEM_PROMPT
from ..post_synthesis.persist import HandwritingAgentHelpers
from ..pre_synthesis.context_synth import image_metrics, source_bundle
from .modes import normalize_mode, thinking_state
from ..utils.svgio import convert_svg_to_document, extract_svg, inline_attrs, strip_namespaces, style_hints, svg_text
from ..utils.tools import render_font_sample, to_svg, wrap_font_source_text
from ..utils.providers import complete_image, complete_text, get_default_provider
from ..post_synthesis.render import save_svg_text
from .configs import merge_style, strict_bezier_style_from_meta as bezier_style
from ..utils.helpers import (
    _build_source_image_prompt as source_image_prompt,
    _extract_thinking_text,
    _reference_trace_copy_ratio as trace_copy_ratio,
    _safe_float,
    rasterize,
    restyle_svg,
)

Progress = Optional[Callable[[dict[str, Any]], None]]
Generation = tuple[InkDocument, str, str, Optional[str], dict[str, Any]]


class HandwritingAgent(HandwritingAgentHelpers):
    def __init__(self, seed: int | None = 42):
        self.seed = seed

    _render_preset_font_sample_image = staticmethod(render_font_sample)

    @staticmethod
    def _provider(provider: str | None, model: str | None) -> str:
        """Use an explicit provider, otherwise infer it from the requested model."""
        if provider:
            return str(provider).strip().lower()
        name = str(model or "").strip().lower()
        if name.startswith("gemini"):
            return "gemini"
        if name.startswith("claude"):
            return "anthropic"
        return str(get_default_provider() or "openai").lower()

    @staticmethod
    def _source_sample_svg_bundle(
        *,
        input_image: dict[str, Any],
        target_text: str,
        sample_text_hint: str,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        thinking_enabled: bool | None = None,
    ) -> dict[str, str]:
        return source_bundle(
            input_image,
            target_text,
            sample_text_hint,
            provider=provider,
            model=model,
            thinking_level=thinking_level,
            thinking_enabled=thinking_enabled,
        )

    def _resolve_conversational_text(
        self,
        *,
        instruction: str,
        provider: str | None,
        model: str | None,
        input_image: dict[str, Any] | None = None,
        thinking_enabled: bool | None = None,
        thinking_level: str | None = None,
    ) -> str:
        prompt = (
            "Return only the exact text that should be written for this request, without labels, quotes, "
            f"commentary, or Markdown:\n\n{instruction.strip()}"
        )
        request = complete_image if input_image else complete_text
        kwargs = dict(
            provider=provider or get_default_provider(),
            model=model,
            prompt=prompt,
            max_tokens=900,
            temperature=0.2,
            thinking_enabled=thinking_enabled,
            thinking_level=str(thinking_level or "medium").strip().lower(),
        )
        if input_image:
            kwargs["image"] = input_image
        response = request(**kwargs)
        value = re.sub(r"^```\w*\s*|\s*```$", "", str(response.text or "").strip()).strip('"“”')
        return value or instruction.strip()

    @staticmethod
    def _grounding_texts_match(target: str, sample: str) -> bool:
        def compact(value: str) -> str:
            return re.sub(r"\s+", "", str(value or ""))

        return bool(compact(target)) and compact(target) == compact(sample)

    @staticmethod
    def _progress(
        callback: Progress, stage: str, message: str, *, completed: int = 0, total: int = 0, strokes: int = 0
    ) -> None:
        if callback:
            with suppress(Exception):
                callback(
                    {
                        "status": "running",
                        "stage": stage,
                        "completed_chars": completed,
                        "total_chars": total,
                        "current_char_index": None,
                        "current_char": "",
                        "current_stroke_count": strokes,
                        "message": message,
                    }
                )

    @staticmethod
    def _output_prefix(out_prefix: str | None, output: str | Path | None) -> str:
        if out_prefix and output is not None:
            raise ValueError("Use either `output` or `out_prefix`, not both.")
        if out_prefix:
            return str(Path(out_prefix).expanduser().resolve())
        if output is not None:
            path = Path(output).expanduser().resolve()
            return str(path.with_suffix("") if path.suffix.lower() in {".png", ".svg", ".json"} else path / "generated")
        now = datetime.now()
        base = Path(__file__).resolve().parents[2] / "output" / f"generated-{now:%Y-%m-%d}"
        folder = base / f"generated-{now:%H%M%S-%f}"
        return str(folder / "generated")

    @staticmethod
    def _status_callback(callback: Progress, enabled: bool) -> Progress:
        if callback or not enabled:
            return callback
        previous = [""]

        def log(info: dict[str, Any]) -> None:
            stage = str(info.get("stage") or "synthesis")
            label = {"pre_synthesis": "Pre-synthesis", "post_synthesis": "Post-synthesis", "complete": "Complete"}.get(
                stage, "Synthesis"
            )
            if label != previous[0]:
                print(f"[{label}] {info.get('message') or label}", flush=True)
                previous[0] = label

        return log

    def _target(
        self,
        *,
        text: str,
        style: dict[str, Any],
        provider: str | None,
        model: str | None,
        mode: str,
        image: dict[str, Any] | None,
    ) -> dict[str, Any]:
        requested = str(text or "").strip()
        if not requested or image is None:
            raise ValueError("`text` and `input_image` are required for handwriting imitation.")
        provider = self._provider(provider, model)
        if not provider:
            raise ValueError("No configured provider found for handwriting imitation.")
        style = self._source_style_settings(style)
        sample_hint = str(style.pop("sample_reference_text_hint", "") or "").strip()
        diagram = self._diagram_mode_enabled(style)
        expression = self._expression_mode_enabled(style)
        requested_latex = self._expression_latex_value(style) if expression else ""
        thinking_level, thinking_enabled = thinking_state(
            provider, style.get("thinking_level"), style.get("thinking_enabled"), model
        )
        mode = normalize_mode(mode)
        target = requested_latex or requested
        if mode == "conversational" and not diagram and not expression:
            target = self._resolve_conversational_text(
                instruction=requested,
                provider=provider,
                model=model,
                input_image=image,
                thinking_enabled=thinking_enabled,
                thinking_level=thinking_level,
            )
        return {
            "requested": requested,
            "target": "" if diagram and not expression else target,
            "style": style,
            "provider": provider,
            "model": model,
            "mode": mode,
            "image": image,
            "thinking_enabled": thinking_enabled,
            "thinking_level": thinking_level,
            "sample_hint": sample_hint or (requested_latex if expression else ""),
            "sample_override": style.pop("sample_reference_bundle", None),
            "diagram": diagram,
            "diagram_prompt": diagram and not expression,
            "expression": expression,
            "latex": requested_latex,
            "instruction": requested if mode == "conversational" or diagram else "",
            "quality_feedback": str(style.pop("source_quality_feedback", "") or ""),
        }

    def _prepare_job(self, **kwargs: Any) -> dict[str, Any]:
        job = self._target(**kwargs)
        metrics = image_metrics(job["image"])
        bundle = (
            job["sample_override"]
            if isinstance(job["sample_override"], dict)
            else source_bundle(
                job["image"],
                job["target"],
                job["sample_hint"],
                provider=job["provider"],
                model=job["model"],
                thinking_level=job["thinking_level"],
                thinking_enabled=job["thinking_enabled"],
            )
        )
        job.update(
            metrics=metrics,
            sample_bundle=bundle,
            sample_text=str(bundle.get("sample_text", "")),
            sample_svg=str(bundle.get("prompt_svg") or bundle.get("raw_svg") or ""),
            sample_xml=str(bundle.get("attachment_xml") or bundle.get("raw_svg") or ""),
        )
        job["exact"] = self._grounding_texts_match(job["target"], job["sample_text"])
        style = job["style"]
        if _safe_float(style.get("paper_bg_user_set"), 0) < 0.5:
            style["paper_bg"] = metrics.get("paper_bg", style.get("paper_bg", "#ffffff"))
        if _safe_float(style.get("text_color_user_set"), 0) < 0.5 and metrics.get("text_color"):
            style["text_color"] = metrics["text_color"]
        for key in ("stroke_width", "skew_x"):
            if _safe_float(style.get(f"{key}_user_set"), 0) < 0.5 and metrics.get(key) is not None:
                style[key] = style[f"sample_{key}"] = float(metrics[key])
        if job["exact"] and _safe_float(style.get("font_size_user_set"), 0) < 0.5:
            style["font_size"] = max(8, _safe_float(metrics.get("font_size"), 60))
        if job["exact"]:
            canvas = {"width": metrics["width"], "height": metrics["height"]}
        elif job["diagram"]:
            canvas = self._source_diagram_prompt_canvas(job["image"], style)
        else:
            if "\n" in job["target"] or len(job["target"]) > 80:
                job["target"] = wrap_font_source_text(job["target"], style)
            canvas = self._source_prompt_canvas(job["target"], style, metrics)
        default_cols = canvas["width"] if job["diagram_prompt"] else int(style.get("context_cols", 180) or 180)
        default_rows = canvas["height"] if job["diagram_prompt"] else int(style.get("context_rows", 210) or 210)
        canvas.setdefault("grid_cols", default_cols)
        canvas.setdefault("grid_rows", default_rows)
        job.update(
            canvas=canvas,
            grid_cols=int(canvas["grid_cols"]),
            grid_rows=int(canvas["grid_rows"]),
            total=sum(not char.isspace() for char in job["target"]),
            output_text=job["latex"] or job["target"],
            smooth_style=bezier_style(style=style, preset_font_meta=None),
            max_tokens=None if job["provider"] == "gemini" else max(3200, min(16000, 3200 + len(job["target"]) * 140)),
            attempts=max(2, int(style.get("source_generation_attempts", 3) or 3)),
        )
        return job

    @staticmethod
    def _source_attachment(job: dict[str, Any]) -> tuple[Path | None, str, str, list[dict[str, Any]]]:
        if job["provider"] != "gemini" or job["diagram_prompt"] or not job["sample_xml"]:
            return None, job["sample_svg"], "", []
        handle = tempfile.NamedTemporaryFile(prefix="context-", suffix=".xml", delete=False)
        path = Path(handle.name)
        handle.write(job["sample_xml"].encode())
        handle.close()
        return path, "", path.name, [{"path": str(path), "mime_type": "text/plain", "display_name": path.name}]

    def _request(self, job: dict[str, Any], retry_feedback: str) -> Any:
        path, sample_svg, attachment_name, attachments = self._source_attachment(job)
        try:
            prompt = source_image_prompt(
                full_input_text=job["target"].replace("\n", "\\n"),
                canvas_width=job["canvas"]["width"],
                canvas_height=job["canvas"]["height"],
                grid_cols=job["grid_cols"],
                grid_rows=job["grid_rows"],
                svg_style_block=self._source_svg_style_block(
                    job["style"], grid_cols=job["grid_cols"], grid_rows=job["grid_rows"]
                ),
                retry_feedback=retry_feedback,
                conversational_instruction=job["instruction"],
                diagram_mode=job["diagram_prompt"],
                sample_reference_text=job["sample_text"],
                sample_reference_svg=sample_svg,
                sample_reference_attachment_name=attachment_name,
                sample_reference_exact_match=job["exact"],
                suppress_reasoning=not job["thinking_enabled"],
            )
            return complete_image(
                provider=job["provider"],
                model=job["model"],
                prompt=prompt,
                image=job["image"],
                attachments=attachments,
                max_tokens=job["max_tokens"],
                temperature=0.2,
                retries=1,
                response_mime_type="text/plain",
                thinking_level=job["thinking_level"],
                thinking_enabled=job["thinking_enabled"],
                suppress_reasoning=not job["thinking_enabled"],
                system=SYSTEM_PROMPT,
            )
        finally:
            if path:
                path.unlink(missing_ok=True)

    @staticmethod
    def _parse_svg_response(job: dict[str, Any], response: Any) -> tuple[str, str, str, str]:
        response_text = str(response.text or "")
        parsed, svg = extract_svg(response_text)
        thinking = str(
            _extract_thinking_text(response_text) or getattr(response, "thinking", "") or parsed or ""
        ).strip()
        if job["thinking_enabled"] and not thinking:
            raise ValueError("model response is missing the required <thinking> block")
        if trace_copy_ratio(svg, job["sample_xml"] or job["sample_svg"]) >= 0.35:
            raise ValueError("model copied reference trace path data; write fresh organic SVG paths")
        return thinking, svg, str(response.provider or job["provider"]), str(response.model or job["model"] or "")

    def _convert_svg(self, job: dict[str, Any], response: Any) -> dict[str, Any]:
        thinking, raw_svg, provider, model = self._parse_svg_response(job, response)
        text = job["target"]
        diagram_text = ""
        if job["diagram_prompt"]:
            diagram_text = self._diagram_label_text_from_svg(raw_svg) or svg_text(raw_svg) or "•"
            text = diagram_text
        style = self._source_merge_llm_style_hints(job["style"], raw_svg)
        measured = {
            key: style[key]
            for key in ("stroke_width", "skew_x")
            if style.get(f"sample_{key}") is not None and _safe_float(style.get(f"{key}_user_set"), 0) < 0.5
        }
        if measured:
            raw_svg = restyle_svg(raw_svg, style_overrides=measured, saved_style=style_hints(raw_svg))
        source_style = self._source_style_settings(style_hints(raw_svg))
        chars, doc, final = convert_svg_to_document(
            svg_text=raw_svg,
            text=text,
            style={**style, "synthesis_method": "source_style_adaptation_llm"},
            smooth_overrides=job["smooth_style"],
            canvas=job["canvas"],
            grid={"cols": job["grid_cols"], "rows": job["grid_rows"]},
            extra={"source_style": source_style, "synthesis_method": "source_style_adaptation_llm"},
            base_style=source_style,
        )
        job["style"] = style
        return {
            "thinking": thinking,
            "raw_svg": raw_svg,
            "provider": provider,
            "model": model,
            "chars": chars,
            "doc": doc,
            "final_text": job["output_text"] if job["expression"] else final,
            "diagram_text": diagram_text,
        }

    def _request_and_convert(self, job: dict[str, Any], progress: Progress) -> dict[str, Any]:
        feedback = job["quality_feedback"] or "Retry feedback: none."
        converter, kind = self._convert_svg, "SVG"
        attempts = max(2, int(job.get("attempts", 2)))
        for attempt in range(attempts):
            self._progress(
                progress, "source_style_adaptation_runtime", f"Generating handwriting {kind}...", total=job["total"]
            )
            try:
                return converter(job, self._request(job, feedback))
            except Exception as exc:
                feedback = f"Retry feedback: return one complete valid {kind}. Previous issue: {exc}."
                if attempt + 1 >= attempts:
                    raise
        raise ValueError(f"Handwriting imitation did not produce usable {kind}.")

    @staticmethod
    def _char_boxes(doc: InkDocument, chars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        slots = {int(item.get("index", -1)): item for item in doc.style.get("char_slots", [])}
        return [
            {
                "index": int(char["index"]),
                "i": int(char["index"]),
                "ch": str(char["ch"]),
                **{key: int(slots[int(char["index"])].get(key, 0)) for key in ("x0", "x1", "y0", "y1", "line")},
            }
            for char in chars
            if int(char["index"]) in slots
        ]

    def _source_raw_output(self, job: dict[str, Any], run: dict[str, Any], doc: InkDocument, thinking: str) -> str:
        del doc
        return self._charwise_raw_output_from_items(
            text=run["final_text"],
            accepted_chars=run["chars"],
            provider=run["provider"],
            model=run["model"],
            mode=job["mode"],
            thinking=thinking,
            include_thinking=bool(thinking and job["thinking_enabled"]),
            prompt_text=job["requested"],
            diagram_text=job["requested"] if job["diagram_prompt"] else "",
            thinking_level=job["thinking_level"],
        )

    def _finish_source(self, job: dict[str, Any], run: dict[str, Any], progress: Progress) -> Generation:
        thinking = re.sub(r"\brender(?:ing|ed)?\b", "writing", run["thinking"], flags=re.I)
        raw = self._source_raw_output(job, run, run["doc"], thinking)
        svg = inline_attrs(strip_namespaces(run["raw_svg"]))
        run["doc"].style["source_svg_text"] = svg
        meta = {
            "synthesis_method": "source_style_adaptation_llm",
            "source_style_generation_provider": run["provider"],
            "source_style_generation_model": run["model"],
            "source_style_generation_thinking_level": job["thinking_level"],
            "charwise_raw_output": raw,
            "source_svg_text": svg,
            "_raw_char_items": run["chars"],
            "char_boxes_grid": self._char_boxes(run["doc"], run["chars"]),
            "writing_style_profile": {},
        }
        meta["source_model_svg_text"] = svg
        self._progress(
            progress,
            "source_style_adaptation_runtime",
            "Handwriting SVG is ready.",
            completed=job["total"],
            total=job["total"],
            strokes=len(run["doc"].strokes),
        )
        return run["doc"], svg, f"Handwriting generated via {run['provider']} ({run['model']}).", raw, meta

    def _generate_handwriting(
        self,
        *,
        text: str,
        style: dict[str, Any],
        provider: str,
        model: str | None,
        mode: str,
        input_canvas: dict[str, Any] | None,
        input_image: dict[str, Any] | None,
        out_prefix: str | None,
        progress: Progress,
    ) -> Generation:
        image = input_image or (self._render_canvas_strokes_to_image(input_canvas or {}) if input_canvas else None)
        job = self._prepare_job(text=text, style=style, provider=provider, model=model, mode=mode, image=image)
        if out_prefix and image and not job["style"].get("skip_context_assets"):
            self._save_source_context_assets(
                out_prefix=out_prefix,
                target_text=job["target"],
                style=job["style"],
                input_image=image,
                bundle=job.get("sample_bundle"),
            )
        self._progress(progress, "synthesis", "Synthesizing handwriting...", total=job["total"])
        return self._finish_source(job, self._request_and_convert(job, progress), progress)

    def _generate(
        self,
        text: str,
        style: dict[str, Any] | None,
        use_agent: bool,
        provider: str | None,
        model: str | None,
        planning_mode: str = "svg_source",
        interaction_mode: str = "non_conversational",
        input_canvas: dict[str, Any] | None = None,
        input_image: dict[str, Any] | None = None,
        out_prefix: str | None = None,
        progress_callback: Progress = None,
    ) -> Generation:
        if planning_mode != "svg_source" or not use_agent:
            raise ValueError("Only agent SVG generation is supported.")
        style = merge_style(style)
        provider, mode = str(provider or get_default_provider() or "").lower(), normalize_mode(interaction_mode)
        return self._generate_handwriting(
            text=text,
            style=style,
            provider=provider,
            model=model,
            mode=mode,
            input_canvas=input_canvas,
            input_image=input_image,
            out_prefix=out_prefix,
            progress=progress_callback,
        )

    def _save_outputs(
        self,
        *,
        out_prefix: str,
        doc: InkDocument,
        svg: str | None,
        raw: str | None,
        meta: dict[str, Any],
        source_method: bool,
    ) -> dict[str, Any]:
        json_path, svg_path = self._save_json_svg_outputs(out_prefix, doc, svg)
        png = f"{out_prefix}.png"
        rasterize(svg_path, png)
        debug = self._save_optional_debug_svg(out_prefix, doc)
        paper = f"{out_prefix}_paper.svg"
        paper_debug = f"{out_prefix}_paper_debug.svg"
        paper_grid = f"{out_prefix}_paper_grid.svg"
        for path in (paper, paper_debug, paper_grid):
            save_svg_text(str(svg or to_svg(doc)), path)
        raw_svg = None
        if source_method and meta.get("source_svg_text"):
            raw_svg = str(self._raw_svg_path_for_prefix(out_prefix))
            save_svg_text(meta["source_svg_text"], raw_svg)
        return {
            "json": json_path,
            "svg": svg_path,
            "png": png,
            "paper": paper,
            "paper_debug": paper_debug,
            "paper_grid": paper_grid,
            "profile": None,
            "raw": self._save_optional_raw(out_prefix, raw),
            "raw_svg": raw_svg,
            "debug": debug,
            "debug_rough": None,
        }

    @staticmethod
    def _result(files: dict[str, Any], message: str, text: str) -> AgentResult:
        return AgentResult(
            files["json"],
            files["svg"],
            files["png"],
            f"{message} Text length: {len(text)}.",
            svg_paper_path=files["paper"],
            debug_paper_svg_path=files["paper_debug"],
            paper_grid_svg_path=files["paper_grid"],
            raw_output_path=files["raw"],
            raw_svg_path=files["raw_svg"],
            debug_svg_path=files["debug"],
            debug_rough_svg_path=files["debug_rough"],
        )

    def generate(
        self,
        text: str,
        out_prefix: str | None = None,
        style_overrides: dict[str, Any] | None = None,
        use_agent: bool = True,
        provider: str | None = None,
        model: str | None = None,
        planning_mode: str = "svg_source",
        mode: str = "non_conversational",
        input_canvas: dict[str, Any] | None = None,
        input_image: dict[str, Any] | None = None,
        progress_callback: Progress = None,
        output: str | Path | None = None,
        log_status: bool = True,
        style: dict[str, Any] | None = None,
        thinking: str | None = None,
    ) -> AgentResult:
        if style is not None and style_overrides is not None:
            raise ValueError("Use either `style` or `style_overrides`, not both.")
        style = dict(style if style is not None else style_overrides or {})
        source = style.pop("path", style.pop("image", None))
        if source and input_image is None:
            input_image = {"path": str(source)}
        if thinking is not None:
            style["thinking_level"] = str(thinking)
            style["thinking_enabled"] = str(thinking).strip().lower() not in {"none", "off", "false"}
        out_prefix = self._output_prefix(out_prefix, output)
        progress = self._status_callback(progress_callback, log_status)
        self._progress(progress, "pre_synthesis", "Processing sample handwriting...")
        doc, svg, message, raw, meta = self._generate(
            text=text,
            style=style,
            use_agent=use_agent,
            provider=provider,
            model=model,
            planning_mode=planning_mode,
            interaction_mode=mode,
            input_canvas=input_canvas,
            input_image=input_image,
            out_prefix=out_prefix,
            progress_callback=progress,
        )
        source = meta.get("synthesis_method") == "source_style_adaptation_llm"
        self._progress(progress, "post_synthesis", "Saving SVG, PNG, JSON, and raw artifacts...")
        files = self._save_outputs(out_prefix=out_prefix, doc=doc, svg=svg, raw=raw, meta=meta, source_method=source)
        result = self._result(files, message, str(doc.text or text))
        self._progress(progress, "complete", f"Saved generated artifacts to {Path(out_prefix).parent}.")
        return result


__all__ = ["AgentResult", "HandwritingAgent"]
