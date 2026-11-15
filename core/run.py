#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from .synthesis.agent import HandwritingAgent
from .synthesis.modes import normalize_mode, thinking_state
from .utils.providers import (
    supported_providers,
    available,
    clear_trace,
    take_trace,
)
from .pre_synthesis.context_synth import svg_tracer_version
from .utils.helpers import rasterize


root = Path(__file__).resolve().parents[1]
experiments = root / "experiments"
output_root = root / "output"
load_dotenv(root / ".env")


@dataclass(frozen=True)
class Subject:
    data: Path
    output: Path
    mode: str
    replicate: bool = False
    expression: bool = False


@dataclass(frozen=True)
class RunOptions:
    provider: str
    model: str
    thinking: Optional[str]
    seed: int = 42
    retries: int = 3
    mode: str = "non_conversational"
    keep_artifacts: bool = False
    show_thinking: bool = False
    suppress_reasoning: bool = False


subjects = {
    "iam_lines": Subject(
        experiments / "Experiment-1" / "IAM-LINES",
        experiments / "Experiment-1" / "IAM-LINES" / "HandwritingAgent",
        "non_conversational",
    ),
    "iam_words": Subject(
        experiments / "Experiment-1" / "IAM-WORDS",
        experiments / "Experiment-1" / "IAM-WORDS" / "HandwritingAgent",
        "non_conversational",
    ),
    "chinese": Subject(
        experiments / "Experiment-2" / "samples",
        experiments / "Experiment-2" / "HandwritingAgent",
        "non_conversational",
    ),
    "math": Subject(
        experiments / "Experiment-3" / "Math",
        experiments / "Experiment-3" / "Math" / "HandwritingAgent",
        "conversational",
        replicate=True,
        expression=True,
    ),
    "physics": Subject(
        experiments / "Experiment-3" / "Physics",
        experiments / "Experiment-3" / "Physics" / "generated",
        "conversational",
        replicate=True,
    ),
    "chemistry": Subject(
        experiments / "Experiment-3" / "Chemistry",
        experiments / "Experiment-3" / "Chemistry" / "generated",
        "conversational",
        replicate=True,
    ),
}
grounding_cache = experiments / ".cache" / "hwagent-grounding"


def _text(value: Any) -> str:
    value = str(value or "").replace("\r", "\n").replace("\t", " ")
    return re.sub(r" *\n+ *", " ", re.sub(r"[ \f\v]+", " ", value)).strip()


def _manifest(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("entries") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"Manifest must be a list or contain an entries list: {path}")
    return [row for row in rows if isinstance(row, dict)]


def parse_range(value: Optional[str]) -> Optional[tuple[int, int]]:
    if not str(value or "").strip():
        return None
    match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", str(value).strip())
    if not match or int(match[2]) < int(match[1]):
        raise ValueError(f"Invalid --range {value!r}; expected START-END with END >= START.")
    return int(match[1]), int(match[2])


def parse_index(value: Any) -> int:
    try:
        return int(str(value).strip().rstrip(","))
    except ValueError as exc:
        raise ValueError(f"Invalid sample index {value!r}.") from exc


def single_output(value: Optional[Path]) -> Path:
    if value is not None:
        path = value.expanduser().resolve()
        return path if path.suffix.lower() == ".png" else path / "generated.png"
    now = datetime.now()
    day = output_root / f"generated-{now:%Y-%m-%d}"
    folder = day / f"generated-{now:%H%M%S-%f}"
    return folder / "generated.png"


def _image(data_dir: Path, row: dict[str, Any], index: int) -> Path:
    candidates = []
    for value in (row.get("image"), row.get("source_image")):
        raw = str(value or "").strip()
        if not raw:
            continue
        path = Path(raw)
        candidates.extend([path] if path.is_absolute() else [data_dir / path, data_dir / "samples" / path.name])
    candidates.append(data_dir / "samples" / f"sample_{index:04d}.png")
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"No source image for sample {index:04d} in {data_dir}.")


def sample(data_dir: Path, manifest_path: Path, index: int, need_text: bool = True) -> tuple[Path, str, dict[str, Any]]:
    row = next((row for position, row in enumerate(_manifest(manifest_path)) if int(row.get("index", position)) == index), None)
    if row is None:
        raise ValueError(f"No manifest entry with index={index} in {manifest_path}.")
    text = _text(row.get("text")) if need_text else ""
    if need_text and not text:
        raise ValueError(f"Manifest entry {index} has no text.")
    return _image(data_dir, row, index), text, {
        "index": index,
        "writer_id": str(row.get("writer_id") or ""),
        "line_id": str(row.get("line_id") or ""),
        "manifest": str(manifest_path),
    }


def ensure_provider(provider: str) -> None:
    if provider not in supported_providers:
        raise ValueError(f"Provider must be one of: {', '.join(sorted(supported_providers))}.")
    if not available(provider):
        raise RuntimeError(f"Provider key is not available for '{provider}'.")


def _bundle(output: Path) -> Path:
    raw = output.parent / "raw"
    return raw if output.stem == "generated" else raw / output.stem


def _prefix(output: Path) -> Path:
    path = _bundle(output) / "generated"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _context_files(path: Path, sample_text: str) -> dict[str, str]:
    source = path / "sample_converted.svg"
    bank_xml_path, bank_svg_path = path / "glyph_bank.xml", path / "glyph_bank.svg"
    if not source.is_file() or not bank_xml_path.is_file() or not bank_svg_path.is_file():
        return {}
    svg = source.read_text(encoding="utf-8")
    if "<svg" not in svg.lower() or f'data-tracer-version="{svg_tracer_version}"' not in svg:
        return {}
    bank_xml, bank_svg = bank_xml_path.read_text(encoding="utf-8"), bank_svg_path.read_text(encoding="utf-8")
    if 'source="segmented_sample"' not in bank_xml:
        return {}
    return {
        "sample_text": sample_text, "raw_svg": svg, "attachment_xml": f"<handwriting_context>{svg}{bank_xml}</handwriting_context>",
        "visible_svg": svg, "prompt_svg": bank_svg[:24000], "mode": "sample_trace_context",
        "glyph_bank_xml": bank_xml, "glyph_bank_svg": bank_svg, "glyph_bank_order": "segmented",
    }


def _grounding(
    agent: HandwritingAgent, style: Path, target: str, hint: str, output: Path, *, provider: str,
    model: str, thinking_level: str, thinking_enabled: bool,
) -> dict[str, str]:
    if not hint:
        return {}
    key = hashlib.sha256(f"{svg_tracer_version}\0{_hash(style)}\0{target}\0{hint}".encode()).hexdigest()[:24]
    cache = grounding_cache / key
    context = _context_files(cache, hint)
    if not context:
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copy2(style, cache / "sample_image.png")
        try:
            raw = agent._source_sample_svg_bundle(
                input_image={"path": str(style)}, target_text=target, sample_text_hint=hint,
                provider=provider, model=model, thinking_level=thinking_level, thinking_enabled=thinking_enabled,
            )
            svg = str(raw.get("visible_svg") or raw.get("attachment_xml") or raw.get("raw_svg") or "").strip()
            if not svg:
                raise RuntimeError("Sample trace extraction returned no SVG.")
            (cache / "sample_converted.svg").write_text(svg, encoding="utf-8")
            for key_name, filename in (("glyph_bank_xml", "glyph_bank.xml"), ("glyph_bank_svg", "glyph_bank.svg")):
                if str(raw.get(key_name) or "").strip():
                    (cache / filename).write_text(str(raw[key_name]), encoding="utf-8")
            context = _context_files(cache, hint)
        except Exception as exc:
            print(f"[{output.stem}] grounding context unavailable: {exc}", file=sys.stderr)
    destination = _bundle(output) / "context"
    destination.mkdir(parents=True, exist_ok=True)
    for path in destination.iterdir():
        if path.is_file():
            path.unlink()
    if context and cache.is_dir():
        source_image = next(cache.glob("sample_image.*"), None)
        if source_image:
            shutil.copy2(source_image, destination / "sample_image.png")
        for name, key_name in (("sample_converted.svg", "raw_svg"),
                               ("glyph_bank.xml", "glyph_bank_xml"), ("glyph_bank.svg", "glyph_bank_svg")):
            (destination / name).write_text(str(context[key_name]), encoding="utf-8")
    elif style.is_file():
        shutil.copy2(style, destination / "sample_image.png")
    return context


def _quality(generated: Path) -> tuple[bool, str]:
    if generated.is_file() and generated.stat().st_size:
        return True, ""
    return False, "Retry feedback: return a complete visible SVG."


def _hide_guides(path: Path) -> Path:
    if path.suffix.lower() != ".svg" or not path.is_file():
        return path
    svg = path.read_text(encoding="utf-8")
    if "hwagent-no-guides" not in svg:
        css = '<style id="hwagent-no-guides">.guideline,[class*="guide"],[class*="Guide"],[class*="baseline"],[class*="Baseline"],[class*="midline"],[class*="Midline"],[class*="topline"],[class*="Topline"]{display:none!important;opacity:0!important}</style>'
        svg = re.sub(r"(<svg\b[^>]*>)", r"\1" + css, svg, count=1, flags=re.I)
        path.write_text(svg, encoding="utf-8")
    return path


def _copy_outputs(result: Any, output: Path, sidecars: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    png = Path(result.png_path)
    if png.is_file():
        shutil.copy2(png, output)
    else:
        svg = Path(result.svg_path)
        rasterize(_hide_guides(svg), output)
    if sidecars:
        for label, value in {"json": getattr(result, "json_path", None), "svg": getattr(result, "svg_path", None), "raw": getattr(result, "raw_output_path", None), "raw_svg": getattr(result, "raw_svg_path", None)}.items():
            if value and Path(value).is_file():
                source = _hide_guides(Path(value))
                shutil.copy2(source, output.with_name(f"{output.stem}_{label}{source.suffix}"))


def _trace(exc: BaseException) -> tuple[str, dict[str, Any]]:
    trace = "".join(traceback.TracebackException.from_exception(exc).format()).rstrip()
    tb = exc.__traceback__
    while tb and tb.tb_next:
        tb = tb.tb_next
    location = {
        "file": str(Path(tb.tb_frame.f_code.co_filename).resolve()) if tb else None,
        "line": tb.tb_lineno if tb else None,
        "function": tb.tb_frame.f_code.co_name if tb else None,
    }
    return trace, location


def _log_error(exc: BaseException, output: Path, attempt: int, options: RunOptions, text: str, style: Path) -> tuple[str, dict[str, Any]]:
    trace, location = _trace(exc)
    path = _bundle(output) / f"error_attempt_{attempt:02d}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"provider: {options.provider}\nmodel: {options.model}\nstyle_image: {style}\ntarget_text: {text!r}\n\n{trace}\n", encoding="utf-8")
    print(f"[{output.stem}] {type(exc).__name__} at {location['file']}:{location['line']}: {exc}", file=sys.stderr, flush=True)
    return str(path), location


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (KeyboardInterrupt, FileNotFoundError, PermissionError)):
        return False
    message = str(exc).lower()
    markers = ("data-char-index", "standalone <svg>", "usable svg", "invalid svg", "model svg", "copied reference trace", "nonetype", "sensitive", "敏感", "policy", "refus", "safety", "unsafe", "content filtered")
    return any(marker in message for marker in markers)


def _error_text(exc: BaseException, limit: int = 400) -> str:
    text = re.sub(r"\s+", " ", str(exc).strip())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _generate(style: Path, text: Optional[str], output: Path, options: RunOptions, *, reference: str = "", expression: str = "", force_textless: bool = False) -> dict[str, Any]:
    style = style.resolve()
    if not style.is_file():
        raise FileNotFoundError(f"Style image not found: {style}")
    source_text = _text(text)
    target = expression or ("handwriting_imitation" if force_textless else source_text)
    if not target:
        raise ValueError("The sample has no target text.")
    effective_thinking, thinking_enabled = thinking_state(
        options.provider, "none" if options.suppress_reasoning else options.thinking, model=options.model
    )
    bundle = _bundle(output)
    prefix = _prefix(output)
    agent = HandwritingAgent(seed=options.seed)
    context = _grounding(
        agent, style, expression or source_text or target, reference, output, provider=options.provider,
        model=options.model, thinking_level=effective_thinking, thinking_enabled=thinking_enabled,
    )
    feedback, accepted, result = "", False, None
    thinking = []
    parser_recovery = False
    started = time.time()
    attempts = max(1, min(3, options.retries))
    for attempt in range(1, attempts + 1):
        label = ("first", "second", "third")[attempt - 1]
        print(f"[{output.stem}] {label} attempt" + (f" after {feedback.removeprefix('Retry feedback: ')}" if feedback else ""), flush=True)
        overrides: dict[str, Any] = {
            "diagram_mode": "yes" if expression or target == "handwriting_imitation" else "no",
            "expression_mode": "yes" if expression else "no",
            "expression_latex": expression,
            "guideline_color": "transparent",
            "debug_guide_lines": False,
            "source_omit_typography_configs": True,
            "skip_context_assets": True,
            "source_generation_attempts": 1,
        }
        if context and not parser_recovery:
            overrides["sample_reference_bundle"] = context
        if reference and not parser_recovery:
            overrides["sample_reference_text_hint"] = reference
        if feedback:
            overrides["source_quality_feedback"] = feedback
        overrides["thinking_level"] = effective_thinking or "none"
        overrides["thinking_enabled"] = thinking_enabled
        if options.show_thinking:
            clear_trace()
        try:
            result = agent.generate(
                text=target,
                out_prefix=str(prefix),
                style_overrides=overrides,
                use_agent=True,
                provider=options.provider,
                model=options.model,
                planning_mode="svg_source",
                mode=normalize_mode(options.mode),
                input_image={"path": str(style)},
            )
            if options.show_thinking:
                thinking.extend(str(item.get("raw_reasoning_content") or "") for item in take_trace() if isinstance(item, dict))
            accepted, next_feedback = _quality(Path(result.png_path))
            feedback = next_feedback
            if accepted or attempt == attempts:
                break
        except Exception as exc:
            if options.show_thinking:
                thinking.extend(str(item.get("raw_reasoning_content") or "") for item in take_trace() if isinstance(item, dict))
            _log_error(exc, output, attempt, options, target, style)
            if attempt == attempts or not _retryable(exc):
                raise
            parser_recovery = "'nonetype' object has no attribute 'append'" in str(exc).lower()
            feedback = f"Retry feedback: previous output failed validation: {_error_text(exc, 220)}."
            time.sleep(1)
    if result is None:
        raise RuntimeError("Generation did not return a result.")
    _copy_outputs(result, output, options.keep_artifacts)
    combined = "\n\n".join(item for item in thinking if item.strip())
    if combined and options.show_thinking:
        print(f"\n[{output.stem}] raw API reasoning_content\n{combined}\n", file=sys.stderr)
    return {
        "output_png": str(output),
        "style_image": str(style),
        "source_text": source_text,
        "target_text": target,
        "provider": options.provider,
        "model": options.model,
        "thinking_level": effective_thinking,
        "thinking_enabled": thinking_enabled,
        "interaction_mode": normalize_mode(options.mode),
        "skip_context_assets": True,
        "generation_path": "direct_text" if source_text or expression else "sample_reference_fallback",
        "expression_latex": expression or None,
        "summary": str(getattr(result, "summary", "") or ""),
        "elapsed_sec": round(time.time() - started, 3),
        "quality_attempts": attempt,
        "quality_accepted": accepted,
        "quality_feedback": feedback,
        "provider_thinking": combined if options.show_thinking else None,
        "bundle_dir": str(bundle),
        "bundle_prefix": str(prefix),
        "context_dir": str(bundle / "context") if (bundle / "context").is_dir() else None,
    }


def run_single(*, style_image: Path, text: Optional[str], output: Path, provider: str, model: str, thinking: Any, seed: int, keep_artifacts: bool, interaction_mode: str = "non_conversational", sample_meta: Optional[dict[str, Any]] = None, force_textless: bool = False, sample_reference_text_hint: Optional[str] = None, expression_latex: Optional[str] = None, show_thinking: bool = False, suppress_reasoning: bool = False, sample_retries: int = 3) -> None:
    payload = _generate(
        style_image,
        text,
        output,
        RunOptions(provider, model, thinking, seed, sample_retries, interaction_mode, keep_artifacts, show_thinking, suppress_reasoning),
        reference=str(sample_reference_text_hint or ""),
        expression=str(expression_latex or ""),
        force_textless=force_textless,
    )
    if sample_meta:
        payload["sample_meta"] = sample_meta
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _summary(out_dir: Path, metadata: dict[str, Any], rows: list[dict[str, Any]], failures: list[dict[str, Any]], skipped: int) -> None:
    path = out_dir / "generation_results.json"
    if not rows and not failures and path.is_file():
        print(json.dumps({"generated": 0, "failed": 0, "skipped_existing": skipped, "results_json": str(path)}, indent=2))
        return
    payload = {**metadata, "generated": len(rows), "failed": len(failures), "skipped_existing": skipped, "rows": rows, "failures": failures}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"generated": len(rows), "failed": len(failures), "skipped_existing": skipped, "results_json": str(path)}, indent=2))


def run_batch(*, data_dir: Path, manifest_path: Path, out_dir: Path, provider: str, model: str, thinking: Any, index_range: Optional[tuple[int, int]], limit: Optional[int], overwrite: bool, seed: int, keep_artifacts: bool, sample_retries: int, interaction_mode: str, force_textless: bool, subject_key: str, run_metadata: Optional[dict[str, Any]] = None, show_thinking: bool = False, suppress_reasoning: bool = False) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    rows = _manifest(manifest_path)
    if index_range:
        rows = [row for position, row in enumerate(rows) if index_range[0] <= int(row.get("index", position)) <= index_range[1]]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No manifest rows matched in {manifest_path}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    options = RunOptions(provider, model, thinking, seed, sample_retries, interaction_mode, keep_artifacts, show_thinking, suppress_reasoning)
    generated, failures, skipped = [], [], 0
    expression_mode = subject_key == "math"
    for position, row in enumerate(rows):
        index = int(row.get("index", position))
        output = out_dir / f"generated_{index:04d}.png"
        if output.exists() and not overwrite:
            print(f"[{index:04d}] skip existing {output.name}", flush=True)
            skipped += 1
            continue
        try:
            need_text = not force_textless or expression_mode
            style, text, meta = sample(data_dir, manifest_path, index, need_text)
            expression = text if expression_mode else ""
            payload = _generate(style, text, output, options, reference=text or expression, expression=expression, force_textless=force_textless)
            generated.append({"index": index, **meta, **payload})
            print(f"[{index:04d}] {style.name} -> {output.name} ({payload['elapsed_sec']:.3f}s)", flush=True)
        except Exception as exc:
            trace, location = _trace(exc)
            print(f"[{index:04d}] ERROR at {location['file']}:{location['line']}: {exc}", file=sys.stderr, flush=True)
            failures.append({"index": index, "text": _text(row.get("text")), "error": _error_text(exc), "error_type": type(exc).__name__, **location, "traceback": trace})
    metadata = {
        "provider": provider,
        "model": model,
        "thinking_level": thinking,
        "thinking_enabled": thinking_state(provider, thinking, model=model)[1],
        "manifest": str(manifest_path),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "range": f"{index_range[0]}-{index_range[1]}" if index_range else None,
        "requested": len(rows),
        "overwrite": overwrite,
        "seed": seed,
        "sample_retries": sample_retries,
        **(run_metadata or {}),
    }
    _summary(out_dir, metadata, generated, failures, skipped)


