# ruff: noqa: E402
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import threading
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageDraw
from werkzeug.serving import WSGIRequestHandler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import HandwritingAgent
from core.synthesis.modes import infer_mode, mode_value, thinking_options
from core.utils.providers import (
    ProviderError,
    available,
    complete_text,
    get_default_provider,
    models,
)

RESULTS_DIR = ROOT_DIR / "output"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR = ROOT_DIR / "samples"
FONT_DIR = ROOT_DIR / "assets" / "fonts"
DEFAULT_HISTORY_SPEED = 10.0
EXPERIMENT_HISTORY_SOURCES = {
    "iam_words": {
        "label": "IAM-WORDS",
        "root": ROOT_DIR / "experiments" / "Experiment-1" / "IAM-WORDS" / "HandwritingAgent",
    },
    "iam_lines": {
        "label": "IAM-LINES",
        "root": ROOT_DIR / "experiments" / "Experiment-1" / "IAM-LINES" / "HandwritingAgent",
    },
    "chinese": {
        "label": "Chinese",
        "root": ROOT_DIR / "experiments" / "Experiment-2" / "HandwritingAgent",
    },
    "math": {
        "label": "Math",
        "root": ROOT_DIR / "experiments" / "Experiment-3" / "Math" / "HandwritingAgent",
    },
    "physics": {
        "label": "Physics",
        "root": ROOT_DIR / "experiments" / "Experiment-3" / "Physics" / "generated",
    },
    "chemistry": {
        "label": "Chemistry",
        "root": ROOT_DIR / "experiments" / "Experiment-3" / "Chemistry" / "generated",
    },
}
RUNS: dict[str, dict[str, Any]] = {}
RUNS_LOCK = threading.Lock()
_HISTORY_LAYOUTS_NORMALIZED = False
_PINNED_HISTORY_TEXT_ORDER = {
    "a calm and modest life": 0,
    "parley": 1,
    "my dearest mother": 2,
    "my dearst mother": 2,
    "the pursuit of happiness": 3,
}
_PINNED_HISTORY_TEXT_COUNT = max(_PINNED_HISTORY_TEXT_ORDER.values(), default=-1) + 1
_SHOWCASE_HISTORY_ORDER = {
    name: idx
    for idx, name in enumerate(
        (
            "em_c21",
            "quad_formula",
            "quad_equation",
            "physics",
            "lincoln",
            "chemistry",
            "greek",
            "arabic",
        )
    )
}


def _history_order_token(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


class _QuietPollingRequestHandler(WSGIRequestHandler):
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        path = str(getattr(self, "path", "") or "")
        code_str = str(code)
        if path.startswith("/api/runs/") and code_str in {"200", "304"}:
            return
        super().log_request(code, size)


def _safe_results_path(rel_path: str) -> Path:
    candidate = (RESULTS_DIR / rel_path).resolve()
    if not str(candidate).startswith(str(RESULTS_DIR.resolve())):
        raise ValueError("Invalid result path.")
    return candidate


def _normalize_history_source(value: str | None) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    if raw in {"", "results", "generated", "generated_history"}:
        return "results"
    if raw in {"iam_words", "iamwords", "words", "iam_word"}:
        return "iam_words"
    if raw in {"iam_lines", "iamlines", "lines", "iam_line"}:
        return "iam_lines"
    if raw in {"chinese", "hanzi", "hwdb"}:
        return "chinese"
    if raw in {"math", "mathematics"}:
        return "math"
    if raw in {"physics", "physic"}:
        return "physics"
    if raw in {"chemistry", "chemical"}:
        return "chemistry"
    raise ValueError("Invalid history source.")


def _experiment_history_root(source: str) -> Path:
    normalized = _normalize_history_source(source)
    config = EXPERIMENT_HISTORY_SOURCES.get(normalized)
    if not config:
        raise ValueError("Invalid experiment history source.")
    return Path(config["root"]).resolve()


def _experiment_dataset_root(source: str) -> Path:
    return _experiment_history_root(source).parent.resolve()


def _safe_experiment_history_path(source: str, rel_path: str) -> Path:
    root = _experiment_history_root(source)
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
        if candidate.exists():
            return candidate
    except ValueError:
        pass
    dataset_root = _experiment_dataset_root(source)
    dataset_candidate = (dataset_root / rel_path).resolve()
    try:
        dataset_candidate.relative_to(dataset_root)
    except ValueError as exc:
        raise ValueError("Invalid experiment history path.") from exc
    return dataset_candidate


def _resolve_output_prefix(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Missing output prefix.")
    candidate = Path(raw)
    if candidate.suffix:
        candidate = candidate.with_suffix("")
    if not candidate.is_absolute():
        candidate = (RESULTS_DIR / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if not str(candidate).startswith(str(RESULTS_DIR.resolve())):
        raise ValueError("Invalid output prefix.")
    return str(candidate)


def _parse_experiment_output_ref(value: str) -> tuple[str, str]:
    raw = str(value or "").strip()
    if not raw.startswith("experiment:"):
        raise ValueError("Invalid experiment output prefix.")
    parts = raw.split(":", 2)
    if len(parts) != 3:
        raise ValueError("Invalid experiment output prefix.")
    source = _normalize_history_source(parts[1])
    bundle_name = str(parts[2] or "").strip()
    if not re.fullmatch(r"generated_\d+", bundle_name):
        raise ValueError("Invalid experiment output bundle.")
    return source, bundle_name


def _resolve_experiment_output_prefix(value: str) -> tuple[str, str, str]:
    source, bundle_name = _parse_experiment_output_ref(value)
    bundle_dir = _experiment_history_root(source) / "raw" / bundle_name
    try:
        bundle_dir = bundle_dir.resolve()
        bundle_dir.relative_to(_experiment_history_root(source))
    except Exception as exc:
        raise ValueError("Invalid experiment output bundle.") from exc
    json_path = _experiment_primary_json(bundle_dir)
    if not json_path:
        raise ValueError("Experiment output JSON is missing for this bundle.")
    return source, bundle_name, str(json_path.with_suffix(""))


def _resolve_generation_output(value: str | None, text: str) -> tuple[str, str, str]:
    requested = str(value or "").strip()
    if not requested:
        return "", "", _make_generate_prefix_for_text(text)
    if requested.startswith("experiment:"):
        return _resolve_experiment_output_prefix(requested)
    return "", "", _resolve_output_prefix(requested)


def _results_rel_for_path(path_like: str | Path | None) -> str | None:
    if not path_like:
        return None
    try:
        path = Path(path_like).resolve()
        return path.relative_to(RESULTS_DIR.resolve()).as_posix()
    except Exception:
        return None


def _make_run_prefix(tag: str) -> str:
    base = "generated" if str(tag or "").strip().lower() == "generate" else str(tag or "").strip().lower()
    base = re.sub(r"[^a-z0-9._-]+", "_", base or "generated").strip("._-") or "generated"
    if base == "generated":
        now = datetime.now()
        day_dir = RESULTS_DIR / f"generated-{now.strftime('%Y-%m-%d')}"
        day_dir.mkdir(parents=True, exist_ok=True)
        stem = f"generated-{now.strftime('%H%M%S-%f')}"
        run_dir = day_dir / stem
        candidate = run_dir / stem
        suffix = 1
        while candidate.with_suffix(".json").exists():
            run_dir = day_dir / f"{stem}-{suffix:02d}"
            candidate = run_dir / run_dir.name
            suffix += 1
        return str(candidate)
    return str(RESULTS_DIR / base)


def _generated_bundle_artifact_suffixes() -> tuple[str, ...]:
    return (
        ".json",
        ".svg",
        "_paper.svg",
        "_paper_debug.svg",
        "_paper_grid.svg",
        "_writing_style_profile.json",
        "_rough.svg",
        ".png",
        "_llm_raw.xml",
        "_raw_svg.xml",
        "_debug.svg",
        "_debug_rough.svg",
    )


def _canonical_generated_prefix(prefix: str | Path) -> str:
    base = Path(prefix)
    if base.parent.name == base.name:
        return str(base)
    if base.parent.name.startswith("generated-") and base.name.startswith("generated-"):
        nested = base.parent / base.name / base.name
        if nested != base:
            nested.parent.mkdir(parents=True, exist_ok=True)
            for suffix in _generated_bundle_artifact_suffixes():
                src = Path(f"{base.as_posix()}{suffix}")
                if not src.exists():
                    continue
                dst = Path(f"{nested.as_posix()}{suffix}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    try:
                        dst.unlink()
                    except Exception:
                        pass
                shutil.move(str(src), str(dst))
        return str(nested)
    return str(base)


def _normalize_generated_text(text: str | None) -> str:
    return " ".join(str(text or "").split())


def _find_existing_generated_prefix_for_text(text: str | None) -> str | None:
    normalized_text = _normalize_generated_text(text)
    if not normalized_text:
        return None
    latest_prefix: str | None = None
    latest_mtime = float("-inf")
    for path in RESULTS_DIR.rglob("*.json"):
        try:
            rel = path.relative_to(RESULTS_DIR)
        except Exception:
            continue
        if not rel.parts or rel.parts[0] == "context":
            continue
        if not rel.parts[0].startswith("generated-"):
            continue
        if path.name.endswith("_writing_style_profile.json"):
            continue
        if path.name.startswith("context_"):
            continue
        svg_path = path.with_suffix(".svg")
        if not svg_path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if _normalize_generated_text(payload.get("text", "")) != normalized_text:
            continue
        try:
            mtime = float(path.stat().st_mtime)
        except OSError:
            mtime = float("-inf")
        if mtime >= latest_mtime:
            latest_mtime = mtime
            latest_prefix = str(path.with_suffix(""))
    return latest_prefix


def _make_generate_prefix_for_text(text: str | None) -> str:
    existing_prefix = _find_existing_generated_prefix_for_text(text)
    if existing_prefix:
        return _canonical_generated_prefix(existing_prefix)
    return _make_run_prefix("generate")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _touch_generated_asset(path_like: str | Path | None) -> None:
    if not path_like:
        return
    try:
        path = Path(path_like)
        if path.exists():
            os.utime(path, None)
    except OSError:
        pass


def _asset_version_for_paths(*path_likes: str | Path | None) -> str:
    versions: list[int] = []
    for path_like in path_likes:
        if not path_like:
            continue
        try:
            path = Path(path_like)
            if path.is_file():
                versions.append(int(path.stat().st_mtime_ns))
        except OSError:
            continue
    return str(max(versions)) if versions else _now_iso()


def _send_uncached_generated_file(path: Path):
    response = send_from_directory(str(path.parent), path.name, max_age=0)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def _artifact_maps_from_prefix(out_prefix: str) -> dict[str, dict[str, str]]:
    rel_base = _results_rel_for_path(out_prefix) or Path(out_prefix).name
    paths = {
        "json": f"{rel_base}.json",
        "svg": f"{rel_base}.svg",
        "svg_paper": f"{rel_base}_paper.svg",
        "debug_paper": f"{rel_base}_paper_debug.svg",
        "paper_grid": f"{rel_base}_paper_grid.svg",
        "writing_style_profile": f"{rel_base}_writing_style_profile.json",
        "svg_rough": f"{rel_base}_rough.svg",
        "png": f"{rel_base}.png",
        "raw": f"{rel_base}_llm_raw.xml",
        "raw_svg": f"{rel_base}_raw_svg.xml",
        "debug": f"{rel_base}_debug.svg",
        "debug_rough": f"{rel_base}_debug_rough.svg",
    }
    urls = {k: f"/output/{v}" for k, v in paths.items()}
    return {"paths": paths, "urls": urls}


def _payload_from_saved_prefix(out_prefix: str, summary: str = "Generated handwriting.") -> dict[str, Any]:
    artifacts = _artifact_maps_from_prefix(out_prefix)
    canvas: dict[str, int] = {}
    try:
        saved = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
        width, height = int(saved.get("canvas_width", 0) or 0), int(saved.get("canvas_height", 0) or 0)
        if width > 0 and height > 0:
            canvas = {"width": width, "height": height}
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    context_files: list[Path] = []
    try:
        context_paths = HandwritingAgent._context_paths(out_prefix)
        context_dir = context_paths["dir"]
        if not context_paths["font_source_png"].is_file():
            context_paths["font_source_png"] = next(
                iter(sorted(context_dir.glob("*_font_source.png"))), context_paths["font_source_png"]
            )
        if not context_paths["input_canvas_json"].is_file():
            context_paths["input_canvas_json"] = next(
                iter(sorted(context_dir.glob("*_input_canvas.json"))), context_paths["input_canvas_json"]
            )
        for key, path in context_paths.items():
            if key != "dir" and path.is_file():
                rel = _results_rel_for_path(path)
                if rel:
                    artifacts["paths"][key] = rel
                    context_files.append(path)
    except Exception:
        pass
    files = [Path(f"{out_prefix}{suffix}") for suffix in _generated_bundle_artifact_suffixes()] + context_files
    return {
        "out_prefix": _results_rel_for_path(out_prefix) or str(out_prefix),
        "summary": summary,
        "paths": artifacts["paths"],
        "urls": {key: _results_url_for_path(Path(RESULTS_DIR, value)) for key, value in artifacts["paths"].items()},
        "asset_version": _asset_version_for_paths(*files),
        "canvas": canvas,
    }


def _payload_from_result(result: Any) -> dict[str, Any]:
    json_path = Path(str(getattr(result, "json_path", "") or ""))
    prefix = (
        json_path.with_suffix("") if json_path else Path(str(getattr(result, "svg_path", "") or "")).with_suffix("")
    )
    saved: dict[str, Any] = {}
    try:
        saved = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    payload = _payload_from_saved_prefix(str(prefix), str(getattr(result, "summary", "") or "Generated handwriting."))
    payload.update(
        {
            key: saved.get(key)
            for key in ("text", "prompt", "input_source", "interaction_mode")
            if saved.get(key) is not None
        }
    )
    payload["style"] = saved.get("style", {}) if isinstance(saved.get("style"), dict) else {}
    return payload


def _context_urls(paths: dict[str, Any], profile: str | None = None) -> dict[str, str | None]:
    items = dict(paths or {})
    if profile:
        items["writing_style_profile"] = profile
    return {key: _results_url_for_path(value) for key, value in items.items()}


def _prepared_context_payload(
    prepared: dict[str, Any],
    *,
    text: str,
    summary: str,
    mode: str,
    include_profile: bool = True,
) -> dict[str, Any]:
    """Keep every pre-synthesis endpoint on the same response contract."""
    paths = prepared.get("paths", {}) if isinstance(prepared.get("paths"), dict) else {}
    profile = prepared.get("writing_style_profile_path") if include_profile else None
    return {
        "summary": prepared.get("summary", summary),
        "mode": prepared.get("mode", mode),
        "out_prefix": prepared.get("out_prefix"),
        "text": prepared.get("text", text),
        "source_text": prepared.get("source_text", ""),
        "target_text": prepared.get("target_text", text),
        "interaction_mode": prepared.get("interaction_mode", "non_conversational"),
        "box_space": prepared.get("box_space", "grid"),
        "boxes": prepared.get("boxes", []),
        "grid": prepared.get("grid", {}),
        "canvas": prepared.get("canvas", {}),
        "paths": paths,
        "urls": _context_urls(paths, profile),
    }


def _start_edited_context_generation(
    payload: dict[str, Any],
    *,
    operation: str,
    method_name: str,
) -> dict[str, Any]:
    out_prefix = _optional_str(payload, "out_prefix")
    if not out_prefix:
        raise ValueError("`out_prefix` is required.")
    edited_boxes = _parse_edited_boxes(payload)
    text = str(payload.get("text", "") or "").strip()
    interaction_mode = _parse_interaction_mode(payload)
    prompt = str(payload.get("prompt", "") or "").strip() or text
    provider = (_optional_str(payload, "provider") or "").lower() or None
    model = _optional_str(payload, "model")
    style = _parse_style(payload)
    input_image = _parse_input_image(payload)
    _seed_run_artifacts(out_prefix)
    run = _create_run(operation=operation, text=text, out_prefix=out_prefix)
    _store_run(run)

    def worker() -> None:
        try:
            _update_run(run["id"], status="running", message="Saving edits...")

            def on_progress(info: dict[str, Any]) -> None:
                if not isinstance(info, dict):
                    return
                _update_run(
                    run["id"],
                    status="running",
                    message=str(info.get("message", "") or "Generating handwriting..."),
                    progress={
                        "completed_chars": int(info.get("completed_chars", 0) or 0),
                        "total_chars": int(info.get("total_chars", 0) or 0),
                        "current_char_index": info.get("current_char_index"),
                        "current_char": str(info.get("current_char", "") or ""),
                        "current_stroke_count": int(info.get("current_stroke_count", 0) or 0),
                    },
                    paths=info.get("paths"),
                    urls=info.get("urls"),
                )

            agent = HandwritingAgent(seed=int(payload.get("seed", 42) or 42))
            result = getattr(agent, method_name)(
                out_prefix=out_prefix,
                edited_boxes=edited_boxes,
                target_text=text,
                style_overrides=style,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
                progress_callback=on_progress,
            )
            _annotate_generated_bundle(
                out_prefix=out_prefix,
                prompt=prompt,
                input_image=input_image,
                interaction_mode=interaction_mode,
            )
            result_payload = _payload_from_result(result)
            completed = int(run.get("progress", {}).get("total_chars", 0) or 0)
            _update_run(
                run["id"],
                status="succeeded",
                message=str(result_payload.get("summary", "Done.") or "Done."),
                result=result_payload,
                paths=result_payload.get("paths"),
                urls=result_payload.get("urls"),
                progress={
                    "completed_chars": completed,
                    "total_chars": completed,
                    "current_char_index": None,
                    "current_char": "",
                    "current_stroke_count": 0,
                },
            )
        except Exception as exc:
            _fail_run(run["id"], exc)

    threading.Thread(target=worker, daemon=True).start()
    return {
        "run_id": run["id"],
        "status": run["status"],
        "message": run["message"],
        "progress": run["progress"],
        "paths": run["paths"],
        "urls": run["urls"],
        "status_url": f"/api/runs/{run['id']}",
        "resolved_text": text,
    }


def _clear_output_bundle(out_prefix: str) -> None:
    for suffix in _generated_bundle_artifact_suffixes():
        Path(f"{out_prefix}{suffix}").unlink(missing_ok=True)


def _seed_run_artifacts(out_prefix: str) -> None:
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)


def _annotate_generated_bundle(
    *,
    out_prefix: str,
    prompt: str,
    input_image: dict[str, Any] | None = None,
    input_canvas: dict[str, Any] | None = None,
    interaction_mode: str = "non_conversational",
    input_source: str = "",
) -> None:
    source = _save_history_source(
        out_prefix, input_image=input_image, input_canvas=input_canvas, input_source=input_source
    )
    _save_prompt_to_raw_xml(out_prefix, prompt, interaction_mode)
    _save_generated_metadata_to_json(
        out_prefix, prompt=prompt, interaction_mode=interaction_mode, input_source=source or input_source
    )


def _sync_experiment_prompt_metadata(source: str, bundle_name: str) -> None:
    _, _, out_prefix = _resolve_experiment_output_prefix(f"experiment:{source}:{bundle_name}")
    json_path = Path(f"{out_prefix}.json")
    if not json_path.exists():
        return
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    raw = _read_generated_raw_xml_metadata(out_prefix)
    for key in ("text", "prompt", "interaction_mode"):
        if raw.get(key):
            payload[key] = raw[key]
    style = payload.get("style")
    if isinstance(style, dict) and raw.get("interaction_mode"):
        style["interaction_mode"] = raw["interaction_mode"]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _create_run(*, operation: str, text: str, out_prefix: str) -> dict[str, Any]:
    artifacts = _payload_from_saved_prefix(out_prefix)
    return {
        "id": uuid.uuid4().hex,
        "operation": operation,
        "text": text,
        "out_prefix": artifacts["out_prefix"],
        "status": "queued",
        "stage": "startup",
        "message": "Queued...",
        "progress": {
            "completed_chars": 0,
            "total_chars": 0,
            "current_char_index": None,
            "current_char": "",
            "current_stroke_count": 0,
        },
        "paths": artifacts["paths"],
        "urls": artifacts["urls"],
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }


def _store_run(run: dict[str, Any]) -> None:
    with RUNS_LOCK:
        RUNS[str(run["id"])] = run


def _get_run(run_id: str) -> dict[str, Any] | None:
    with RUNS_LOCK:
        run = RUNS.get(str(run_id))
        return dict(run) if run else None


def _update_run(run_id: str, **changes: Any) -> None:
    with RUNS_LOCK:
        run = RUNS.get(str(run_id))
        if not run:
            return
        run.update({key: value for key, value in changes.items() if value is not None})
        run["updated_at"] = _now_iso()


def _fail_run(run_id: str, error: Exception) -> None:
    _update_run(run_id, status="failed", stage="failed", message="Generation failed.", error=str(error))


def _xml_local_name(tag: Any) -> str:
    return str(tag or "").split("}")[-1].strip().lower()


def _decode_input_image_bytes(input_image: dict[str, Any] | None) -> bytes | None:
    if not isinstance(input_image, dict):
        return None
    data_url = str(input_image.get("data_url", "") or "").strip()
    if data_url.startswith("data:") and "," in data_url:
        _, _, encoded = data_url.partition(",")
        if encoded:
            return base64.b64decode(encoded)
    encoded = str(input_image.get("base64", "") or "").strip()
    if encoded:
        return base64.b64decode(encoded)
    path_text = str(input_image.get("path", "") or "").strip()
    if path_text:
        path = Path(path_text).expanduser()
        if path.is_file():
            return path.read_bytes()
    return None


def _save_history_source_image(out_prefix: str, input_image: dict[str, Any] | None) -> str | None:
    image_bytes = _decode_input_image_bytes(input_image)
    if not image_bytes:
        return None
    try:
        ctx_paths = HandwritingAgent._context_paths(out_prefix)
        target_path = Path(ctx_paths["font_source_png"])
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(image_bytes)
        return str(target_path)
    except Exception:
        return None


def _save_history_source_canvas(
    out_prefix: str,
    input_canvas: dict[str, Any] | None,
) -> str | None:
    if not isinstance(input_canvas, dict) or not input_canvas.get("strokes"):
        return None
    try:
        ctx_paths = HandwritingAgent._context_paths(out_prefix)
        json_path = Path(ctx_paths["input_canvas_json"])
        png_path = Path(ctx_paths["font_source_png"])
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(input_canvas, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        width = max(2, int(input_canvas.get("width", 1200) or 1200))
        height = max(2, int(input_canvas.get("height", 320) or 320))
        color = str(input_canvas.get("stroke_color", "#000000") or "#000000")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            color = "#000000"
        stroke_width = max(
            1,
            int(round(float(input_canvas.get("stroke_width", 3.0) or 3.0))),
        )
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for stroke in input_canvas.get("strokes", []):
            points = [
                (float(point["x"]), float(point["y"]))
                for point in stroke
                if isinstance(point, dict) and "x" in point and "y" in point
            ]
            if len(points) >= 2:
                draw.line(points, fill=color, width=stroke_width, joint="curve")
        image.save(png_path, format="PNG")
        return str(json_path)
    except Exception:
        return None


def _save_history_source(
    out_prefix: str,
    *,
    input_image: dict[str, Any] | None = None,
    input_canvas: dict[str, Any] | None = None,
    input_source: str | None = None,
) -> str:
    if _save_history_source_canvas(out_prefix, input_canvas):
        return "canvas"
    if _save_history_source_image(out_prefix, input_image):
        return "font" if str(input_source or "").strip().lower() == "font" else "image"
    return ""


def _save_prompt_to_raw_xml(
    out_prefix: str,
    prompt: str | None,
    interaction_mode: str | None = None,
) -> str | None:
    prompt_text = str(prompt or "").strip()
    interaction = mode_value(interaction_mode)
    if not prompt_text and not interaction:
        return None
    raw_path = Path(f"{out_prefix}_llm_raw.xml")
    if not raw_path.exists():
        return None
    try:
        root = ET.fromstring(raw_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if interaction:
        root.set("mode", interaction)
    prompt_node = None
    insert_at = 0
    children = list(root)
    for idx, child in enumerate(children):
        local = _xml_local_name(getattr(child, "tag", ""))
        if local == "prompt":
            prompt_node = child
        if local == "meta":
            insert_at = idx + 1
    if prompt_node is None:
        prompt_node = ET.Element("prompt")
        root.insert(insert_at, prompt_node)
    prompt_node.text = prompt_text
    try:
        ET.indent(root, space="  ")
    except Exception:
        pass
    raw_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return str(raw_path)


def _save_generated_metadata_to_json(
    out_prefix: str,
    *,
    prompt: str | None = None,
    interaction_mode: str | None = None,
    input_source: str | None = None,
) -> str | None:
    prompt_text = str(prompt or "").strip()
    interaction = mode_value(interaction_mode)
    source = str(input_source or "").strip().lower()
    if source not in {"image", "canvas", "font"}:
        source = ""
    if not prompt_text and not interaction and not source:
        return None
    json_path = Path(f"{out_prefix}.json")
    if not json_path.exists():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    style = payload.get("style")
    if not isinstance(style, dict):
        style = {}
        payload["style"] = style
    if prompt_text:
        payload["prompt"] = prompt_text
    if interaction:
        payload["interaction_mode"] = interaction
        style["interaction_mode"] = interaction
    if source:
        payload["input_source"] = source
        style["input_source"] = source
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(json_path)


def _read_generated_raw_xml_metadata(out_prefix: str) -> dict[str, str]:
    raw_path = Path(f"{out_prefix}_llm_raw.xml")
    if not raw_path.exists():
        return {}
    try:
        root = ET.fromstring(raw_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    meta: dict[str, str] = {}
    root_mode = str(root.get("mode", "") or "").strip().lower()
    if root_mode in {"non_conversational", "conversational"}:
        meta["interaction_mode"] = root_mode
    for child in list(root):
        local = _xml_local_name(getattr(child, "tag", ""))
        if local == "prompt" and "prompt" not in meta:
            text = "".join(child.itertext()).strip()
            if text:
                meta["prompt"] = text
        elif local == "text" and "text" not in meta:
            text = "".join(child.itertext()).strip()
            if text:
                meta["text"] = text
    return meta


def _history_excerpt(text: str, limit: int = 120) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)].rstrip() + "…"


def _history_created_datetime(path: Path, payload: dict[str, Any]) -> datetime:
    try:
        rel = path.resolve().relative_to(RESULTS_DIR.resolve())
    except Exception:
        rel = path
    day_match = re.fullmatch(r"generated-(\d{4}-\d{2}-\d{2})", rel.parts[0] if rel.parts else "")
    day = datetime.strptime(day_match.group(1), "%Y-%m-%d") if day_match else None
    for name in (path.parent.name, path.stem):
        time_match = re.match(r"generated-(\d{2})(\d{2})(\d{2})(?:-|$)", name)
        if day and time_match:
            return day.replace(
                hour=int(time_match.group(1)), minute=int(time_match.group(2)), second=int(time_match.group(3))
            )
    for key in ("created_at", "generated_at"):
        raw = payload.get(key)
        if not raw:
            continue
        try:
            parsed = (
                datetime.fromtimestamp(float(raw))
                if isinstance(raw, (int, float))
                else datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            )
            return parsed.astimezone().replace(tzinfo=None) if parsed.tzinfo else parsed
        except (TypeError, ValueError, OSError):
            pass
    birth = None
    try:
        stat = path.stat()
        birth = getattr(stat, "st_birthtime", None)
        created = datetime.fromtimestamp(float(birth if birth is not None else stat.st_mtime))
    except OSError:
        created = datetime.now()
    if day:
        return (
            day.replace(
                hour=created.hour, minute=created.minute, second=created.second, microsecond=created.microsecond
            )
            if birth is not None
            else day
        )
    return created


def _experiment_history_manifest_rows(root: Path) -> dict[str, dict[str, Any]]:
    manifest_path = root / "generation_results.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        manifest = {}
    rows = manifest.get("rows") if isinstance(manifest, dict) else []
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        index = row.get("index")
        try:
            key = f"generated_{int(index):04d}"
        except Exception:
            bundle_dir = str(row.get("bundle_dir", "") or "").strip()
            key = Path(bundle_dir).name if bundle_dir else ""
        if key:
            out[key] = row
    return out


def _experiment_primary_json(bundle_dir: Path) -> Path | None:
    preferred = bundle_dir / "generated.json"
    if preferred.exists():
        return preferred
    candidates = sorted(
        path for path in bundle_dir.glob("*.json") if not path.name.endswith("_writing_style_profile.json")
    )
    return candidates[0] if candidates else None


def _experiment_path_rel(source: str, path: Path | None) -> str | None:
    if not path or not path.exists():
        return None
    try:
        return path.resolve().relative_to(_experiment_history_root(source)).as_posix()
    except Exception:
        try:
            return path.resolve().relative_to(_experiment_dataset_root(source)).as_posix()
        except Exception:
            return None


def _experiment_bundle_artifacts(source: str, base: Path, bundle_dir: Path) -> dict[str, dict[str, str | None]]:
    root = _experiment_history_root(source)

    def file_path(suffix: str) -> Path | None:
        path = Path(f"{base.as_posix()}{suffix}")
        return path if path.exists() else None

    def context_path(suffix: str) -> Path | None:
        path = bundle_dir / "context" / f"context_{base.name}_{suffix}"
        return path if path.exists() else None

    def first_context_file(*names: str) -> Path | None:
        context_dir = bundle_dir / "context"
        if not context_dir.exists():
            return None
        for name in names:
            path = context_dir / name
            if path.exists():
                return path
        return None

    sample_fallback = None
    index = _experiment_generated_index(bundle_dir.name)
    if index < 10**9:
        samples_dir = _experiment_dataset_root(source) / "samples"
        sample_fallback = next(
            (
                path
                for suffix in (".png", ".jpg", ".jpeg")
                if (path := samples_dir / f"sample_{index:04d}{suffix}").exists()
            ),
            None,
        )
    font_source = first_context_file("sample_image.png") or context_path("font_source.png") or sample_fallback

    paths: dict[str, str | None] = {
        "json": _experiment_path_rel(source, file_path(".json") or base.with_suffix(".json")),
        "svg": _experiment_path_rel(source, file_path(".svg")),
        "svg_paper": _experiment_path_rel(source, file_path("_paper.svg")),
        "debug_paper": _experiment_path_rel(source, file_path("_paper_debug.svg")),
        "paper_grid": _experiment_path_rel(source, file_path("_paper_grid.svg")),
        "svg_rough": _experiment_path_rel(source, file_path("_rough.svg")),
        "png": _experiment_path_rel(source, file_path(".png") or root / f"{bundle_dir.name}.png"),
        "raw": _experiment_path_rel(source, file_path("_llm_raw.xml")),
        "raw_svg": _experiment_path_rel(source, file_path("_raw_svg.xml")),
        "debug": _experiment_path_rel(source, file_path("_debug.svg")),
        "debug_rough": _experiment_path_rel(source, file_path("_debug_rough.svg")),
        "context_xml": _experiment_path_rel(source, first_context_file("context.xml")),
        "context_meta": _experiment_path_rel(source, context_path("preset_meta.json")),
        "context_debug": _experiment_path_rel(
            source, first_context_file("preset_debug.svg") or context_path("preset_context_debug.svg")
        ),
        "preset_json": _experiment_path_rel(source, context_path("preset.json")),
        "preset_png": _experiment_path_rel(source, context_path("preset.png")),
        "preset_svg": _experiment_path_rel(
            source, first_context_file("sample_converted.svg") or context_path("preset.svg")
        ),
        "preset_grid": _experiment_path_rel(source, context_path("preset_grid.svg")),
        "font_source_png": _experiment_path_rel(source, font_source),
        "glyph_bank_svg": _experiment_path_rel(
            source, first_context_file("glyph_bank.svg") or context_path("glyph_bank.svg")
        ),
        "glyph_bank_debug": _experiment_path_rel(source, context_path("glyph_bank_debug.svg")),
    }

    def url_for_rel(value: str | None) -> str | None:
        if not value:
            return None
        try:
            return _experiment_history_url_for_path(source, _safe_experiment_history_path(source, value))
        except Exception:
            return None

    urls = {key: url_for_rel(value) for key, value in paths.items()}
    return {"paths": paths, "urls": urls}


def _experiment_generated_index(name: str) -> int:
    match = re.search(r"generated_(\d+)$", str(name or ""))
    return int(match.group(1)) if match else 10**9


def _normalize_experiment_history_style(style: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(style or {})
    try:
        speed = float(normalized.get("speed"))
    except Exception:
        speed = 0.0
    if speed <= 0 or abs(speed - 1.5) < 1e-9:
        normalized["speed"] = DEFAULT_HISTORY_SPEED
    return normalized


def _sync_experiment_parent_artifacts(source: str, bundle_name: str, result: Any) -> None:
    root = _experiment_history_root(source)
    raw_bundle = (root / "raw" / bundle_name).resolve()
    source_path = getattr(result, "png_path", None)
    if source_path:
        src = Path(str(source_path)).resolve()
        if src.exists():
            try:
                src.relative_to(raw_bundle)
            except Exception as exc:
                raise ValueError("Experiment artifact path escaped its raw bundle.") from exc
            target_path = root / f"{bundle_name}.png"
            target_path.parent.mkdir(parents=True, exist_ok=True)
            _touch_generated_asset(src)
            shutil.copy2(src, target_path)
            _touch_generated_asset(target_path)
    stale_parent_svg = root / f"{bundle_name}.svg"
    if stale_parent_svg.exists():
        stale_parent_svg.unlink()


def _generation_result_payload(result: Any, source: str = "", bundle_name: str = "") -> dict[str, Any]:
    if not source or not bundle_name:
        return _payload_from_result(result)
    _sync_experiment_prompt_metadata(source, bundle_name)
    _sync_experiment_parent_artifacts(source, bundle_name, result)
    item = _experiment_history_item(source, bundle_name)
    item["summary"] = result.summary
    return item


def _list_experiment_history_items(source: str) -> list[dict[str, Any]]:
    normalized = _normalize_history_source(source)
    config = EXPERIMENT_HISTORY_SOURCES.get(normalized)
    if not config:
        return []
    root = Path(config["root"]).resolve()
    raw_dir = root / "raw"
    if not raw_dir.exists():
        return []
    rows_by_dir = _experiment_history_manifest_rows(root)
    items: list[dict[str, Any]] = []
    for bundle_dir in sorted(
        (path for path in raw_dir.glob("generated_*") if path.is_dir()),
        key=lambda path: _experiment_generated_index(path.name),
    ):
        json_path = _experiment_primary_json(bundle_dir)
        if not json_path:
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        row = rows_by_dir.get(bundle_dir.name, {})
        style = payload.get("style")
        if not isinstance(style, dict):
            style = {}
        style = _normalize_experiment_history_style(style)
        raw_meta = _read_generated_raw_xml_metadata(str(json_path.with_suffix("")))
        raw_prompt = _normalize_generated_text(raw_meta.get("text") or raw_meta.get("prompt") or "")
        raw_interaction = mode_value(raw_meta.get("interaction_mode") or "")
        text = (
            raw_prompt
            or str(payload.get("text", "") or row.get("target_text", "") or row.get("source_text", "") or "").strip()
        )
        prompt = raw_prompt or str(payload.get("prompt", "") or row.get("prompt", "") or text or "").strip()
        source_text = str(payload.get("source_text", "") or row.get("source_text", "") or "").strip()
        target_text = str(payload.get("target_text", "") or row.get("target_text", "") or "").strip()
        if raw_prompt:
            source_text = source_text or raw_prompt
            target_text = target_text or raw_prompt
        if raw_interaction:
            interaction_mode = raw_interaction
        else:
            interaction_mode = infer_mode(
                explicit=str(
                    payload.get("interaction_mode", "")
                    or style.get("interaction_mode", "")
                    or row.get("interaction_mode", "")
                    or ""
                ),
                prompt=prompt,
                text=text,
                source_text=source_text,
                target_text=target_text,
            )
        artifacts = _experiment_bundle_artifacts(normalized, json_path.with_suffix(""), bundle_dir)
        artifact_paths: list[Path] = [json_path]
        for rel_path in artifacts["paths"].values():
            if not rel_path:
                continue
            try:
                artifact_paths.append(_safe_experiment_history_path(normalized, rel_path))
            except Exception:
                pass
        index = _experiment_generated_index(bundle_dir.name)
        history_name = _normalize_generated_text(prompt or text) or bundle_dir.name
        try:
            stat = json_path.stat()
            updated_at = datetime.fromtimestamp(stat.st_mtime).isoformat()
            size = int(stat.st_size)
        except OSError:
            updated_at = ""
            size = 0
        items.append(
            {
                "id": f"experiment:{normalized}:{bundle_dir.name}",
                "out_prefix": f"experiment:{normalized}:{bundle_dir.name}",
                "history_source": normalized,
                "readonly": True,
                "deletable": False,
                "raw_svg_editable": True,
                "name": history_name,
                "folder": str(config["label"]),
                "display_name": history_name,
                "prompt": prompt,
                "text": text,
                "source_text": source_text,
                "target_text": target_text,
                "interaction_mode": interaction_mode,
                "text_excerpt": _history_excerpt(prompt or text),
                "style": style,
                "canvas": {
                    "width": int(payload.get("canvas_width", 0) or 0),
                    "height": int(payload.get("canvas_height", 0) or 0),
                },
                "updated_at": updated_at,
                "asset_version": _asset_version_for_paths(*artifact_paths),
                "updated_label": f"{config['label']} #{index:04d}" if index < 10**9 else str(config["label"]),
                "size": size,
                "summary": str(row.get("summary", "") or f"Loaded {config['label']} experiment output."),
                "paths": artifacts["paths"],
                "urls": artifacts["urls"],
            }
        )
    return items


def _normalize_generated_run_layouts() -> None:
    global _HISTORY_LAYOUTS_NORMALIZED
    if _HISTORY_LAYOUTS_NORMALIZED:
        return
    for path in RESULTS_DIR.rglob("generated-*.json"):
        try:
            rel = path.relative_to(RESULTS_DIR)
        except Exception:
            continue
        if not rel.parts or rel.parts[0] == "context":
            continue
        if not rel.parts[0].startswith("generated-"):
            continue
        if path.name.endswith("_writing_style_profile.json"):
            continue
        if path.name.startswith("context_"):
            continue
        _canonical_generated_prefix(path.with_suffix(""))
    _HISTORY_LAYOUTS_NORMALIZED = True


def _list_generated_history_items() -> list[dict[str, Any]]:
    _normalize_generated_run_layouts()
    items: list[dict[str, Any]] = []
    for path in RESULTS_DIR.rglob("*.json"):
        try:
            rel = path.relative_to(RESULTS_DIR)
        except Exception:
            continue
        if not rel.parts or rel.parts[0] == "context":
            continue
        if not rel.parts[0].startswith("generated-"):
            continue
        if path.name.endswith("_writing_style_profile.json"):
            continue
        if path.name.startswith("context_"):
            continue
        svg_path = path.with_suffix(".svg")
        if not svg_path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        if not isinstance(payload, dict) or (not payload.get("text") and not payload.get("style")):
            continue
        style = payload.get("style", {}) if isinstance(payload, dict) else {}
        if not isinstance(style, dict):
            style = {}
        input_source = str(payload.get("input_source", "") or style.get("input_source", "") or "").strip().lower()
        text = str(payload.get("text", "") or "") if isinstance(payload, dict) else ""
        prompt = str(payload.get("prompt", "") or "") if isinstance(payload, dict) else ""
        source_text = str(payload.get("source_text", "") or "") if isinstance(payload, dict) else ""
        target_text = str(payload.get("target_text", "") or "") if isinstance(payload, dict) else ""
        raw_meta = _read_generated_raw_xml_metadata(str(path.with_suffix("")))
        if not prompt:
            prompt = str(raw_meta.get("prompt", "") or "")
        if not text:
            text = str(raw_meta.get("text", "") or "")
        raw_interaction = mode_value(raw_meta.get("interaction_mode"))
        if raw_interaction:
            interaction_mode = raw_interaction
        else:
            interaction_mode = infer_mode(
                explicit=str(
                    (payload.get("interaction_mode", "") if isinstance(payload, dict) else "")
                    or style.get("interaction_mode", "")
                    or ""
                ),
                prompt=prompt,
                text=text,
                source_text=source_text,
                target_text=target_text,
            )
        history_name = _normalize_generated_text(prompt or text) or path.stem
        out_prefix = str(path.with_suffix(""))
        bundle_payload = _payload_from_saved_prefix(
            out_prefix,
        )
        created_dt = _history_created_datetime(path, payload)
        created_label = created_dt.strftime("%Y-%m-%d %H:%M")
        created_at = created_dt.isoformat()
        try:
            size = int(path.stat().st_size)
        except OSError:
            size = 0
        items.append(
            {
                "id": _results_rel_for_path(out_prefix) or rel.as_posix().rsplit(".", 1)[0],
                "out_prefix": _results_rel_for_path(out_prefix) or rel.as_posix().rsplit(".", 1)[0],
                "name": history_name,
                "folder": rel.parts[0],
                "display_name": history_name,
                "input_source": input_source,
                "prompt": prompt,
                "text": text,
                "source_text": source_text,
                "target_text": target_text,
                "interaction_mode": interaction_mode,
                "text_excerpt": _history_excerpt(text),
                "style": style,
                "canvas": bundle_payload["canvas"],
                "created_at": created_at,
                "updated_at": created_at,
                "asset_version": str(bundle_payload.get("asset_version") or ""),
                "created_label": created_label,
                "updated_label": created_label,
                "size": size,
                "summary": bundle_payload["summary"],
                "paths": bundle_payload["paths"],
                "urls": bundle_payload["urls"],
            }
        )

    def _history_sort_key(item: dict[str, Any]) -> tuple:
        for key in ("text", "prompt", "name", "display_name", "text_excerpt"):
            token = _history_order_token(item.get(key, ""))
            if token in _PINNED_HISTORY_TEXT_ORDER:
                return (0, _PINNED_HISTORY_TEXT_ORDER[token], "", "")
        out_prefix = str(item.get("out_prefix", "") or "")
        run_name = Path(out_prefix).name
        if run_name in _SHOWCASE_HISTORY_ORDER:
            return (0, _PINNED_HISTORY_TEXT_COUNT + _SHOWCASE_HISTORY_ORDER[run_name], "", "")
        return (1, 0, str(item.get("created_at", "")), str(item.get("id", "")))

    items.sort(key=_history_sort_key)
    showcase_count = sum(1 for item in items if _history_sort_key(item)[0] == 0)
    if showcase_count < len(items):
        showcase_items = items[:showcase_count]
        other_items = sorted(
            items[showcase_count:],
            key=lambda item: (str(item.get("created_at", "")), str(item.get("id", ""))),
            reverse=True,
        )
        items = showcase_items + other_items
    return items


def _experiment_history_item(source: str, bundle_name: str) -> dict[str, Any]:
    expected = f"experiment:{_normalize_history_source(source)}:{bundle_name}"
    for item in _list_experiment_history_items(source):
        if str(item.get("out_prefix", "") or "") == expected:
            item["summary"] = item.get("summary") or "Updated generated assets directly from edited raw SVG."
            return item
    raise FileNotFoundError("Experiment history item was not found after save.")


def _delete_generated_history_item(out_prefix: str) -> dict[str, Any]:
    resolved = Path(_resolve_output_prefix(out_prefix))
    try:
        rel = resolved.relative_to(RESULTS_DIR.resolve())
    except Exception as exc:
        raise ValueError("Invalid generated history item.") from exc
    if not rel.parts or not rel.parts[0].startswith("generated-"):
        raise ValueError("Only generated history items can be deleted.")

    deleted: list[str] = []
    run_dir = (
        resolved.parent
        if (
            resolved.parent.name == resolved.name
            and resolved.parent.name.startswith("generated-")
            and resolved.parent.parent != RESULTS_DIR.resolve()
        )
        else None
    )
    if run_dir and run_dir.exists():
        deleted.append(run_dir.relative_to(RESULTS_DIR).as_posix())
        shutil.rmtree(run_dir)
    else:
        for suffix in _generated_bundle_artifact_suffixes():
            candidate = Path(f"{resolved.as_posix()}{suffix}")
            if not candidate.exists():
                continue
            candidate.unlink()
            deleted.append(candidate.relative_to(RESULTS_DIR).as_posix())

    parent = run_dir.parent if run_dir else resolved.parent
    try:
        if parent.exists() and parent != RESULTS_DIR and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass

    if not deleted:
        raise FileNotFoundError("Generated history item was not found.")
    return {"deleted": deleted, "out_prefix": rel.as_posix()}


def _parse_style(payload: dict[str, Any]) -> dict[str, Any] | None:
    style = payload.get("style", None)
    if style is None:
        style = {}
    if not isinstance(style, dict):
        raise ValueError("`style` must be a JSON object.")
    parsed = dict(style)
    if payload.get("thinking_level") is not None:
        parsed["thinking_level"] = str(payload["thinking_level"]).strip().lower()
    return parsed or None


def _optional_str(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None or not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _coerce_bool(value: Any, *, default: bool | None = None) -> bool | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    raw = str(value or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    if raw in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    raise ValueError("`thinking_enabled` must be true/false or on/off.")


def _parse_thinking_enabled(payload: dict[str, Any]) -> bool | None:
    if "thinking_enabled" in payload:
        return _coerce_bool(payload.get("thinking_enabled"), default=None)
    style = payload.get("style")
    if isinstance(style, dict) and "thinking_enabled" in style:
        return _coerce_bool(style.get("thinking_enabled"), default=None)
    return None


def _parse_thinking_level(payload: dict[str, Any]) -> str:
    style = payload.get("style")
    value = payload.get("thinking_level")
    if value is None and isinstance(style, dict):
        value = style.get("thinking_level")
    return str(value or "medium").strip().lower()


def _parse_interaction_mode(payload: dict[str, Any]) -> str:
    raw = mode_value(payload.get("interaction_mode", "non_conversational"))
    if raw:
        return raw
    raise ValueError("Unsupported `interaction_mode`.")


def _parse_input_canvas(payload: dict[str, Any]) -> dict[str, Any] | None:
    raw = payload.get("input_canvas", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("`input_canvas` must be an object.")

    width = int(raw.get("width", 0) or 0)
    height = int(raw.get("height", 0) or 0)
    if width <= 1 or height <= 1:
        raise ValueError("`input_canvas.width` and `input_canvas.height` must be > 1.")

    strokes_raw = raw.get("strokes", [])
    if not isinstance(strokes_raw, list):
        raise ValueError("`input_canvas.strokes` must be an array.")

    strokes: list[list[dict[str, float]]] = []
    for stroke in strokes_raw:
        if not isinstance(stroke, list):
            continue
        pts: list[dict[str, float]] = []
        for pt in stroke:
            if not isinstance(pt, dict):
                continue
            try:
                x = float(pt.get("x", 0.0))
                y = float(pt.get("y", 0.0))
                t = float(pt.get("t", pt.get("timestamp", 0.0)))
                p = float(pt.get("p", pt.get("pressure", 1.0)))
            except Exception:
                continue
            pts.append({"x": x, "y": y, "t": t, "p": p})
        if len(pts) >= 2:
            strokes.append(pts)
    stroke_width = max(0.01, float(raw.get("stroke_width", 3.0) or 3.0))
    stroke_color = str(raw.get("stroke_color", "#000000") or "#000000").strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", stroke_color):
        stroke_color = "#000000"
    return {
        "width": width,
        "height": height,
        "stroke_width": stroke_width,
        "stroke_color": stroke_color,
        "strokes": strokes,
    }


def _parse_input_image(payload: dict[str, Any]) -> dict[str, Any] | None:
    raw = payload.get("input_image", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        value = raw.strip()
        if not value:
            return None
        return {"data_url": value} if value.startswith("data:image/") else {"path": value}
    if not isinstance(raw, dict):
        raise ValueError("`input_image` must be a string or object.")

    out: dict[str, Any] = {}
    for key in ("data_url", "base64", "path", "name", "type"):
        value = raw.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"`input_image.{key}` must be a string.")
        text = value.strip()
        if text:
            out[key] = text
    if not any(out.get(key) for key in ("data_url", "base64", "path")):
        raise ValueError("`input_image` must include `data_url`, `base64`, or `path`.")
    return out


def _parse_edited_boxes(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("edited_boxes", None)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("`edited_boxes` must be an array.")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        box: dict[str, Any] = {}
        if "i" in item and item.get("i") is not None:
            box["i"] = int(round(float(item.get("i"))))
        if "index" in item and item.get("index") is not None:
            box["index"] = int(round(float(item.get("index"))))
        for key in ("x0", "x1", "y0", "y1"):
            value = item.get(key)
            if value is None:
                raise ValueError(f"`edited_boxes[].{key}` is required.")
            box[key] = int(round(float(value)))
        if "ch" in item:
            box["ch"] = str(item.get("ch", "") or "")
        elif "label" in item:
            box["ch"] = str(item.get("label", "") or "")
        if "line" in item and item.get("line") is not None:
            box["line"] = int(round(float(item.get("line"))))
        if "angle" in item and item.get("angle") is not None:
            box["angle"] = float(item.get("angle") or 0.0)
        out.append(box)
    return out


def _results_url_for_path(path_like: str | Path | None) -> str | None:
    if not path_like:
        return None
    try:
        path = Path(path_like).resolve()
        if not path.is_file():
            return None
        rel = path.relative_to(RESULTS_DIR.resolve()).as_posix()
    except Exception:
        return None
    version = ""
    try:
        version = f"?v={int(path.stat().st_mtime_ns)}"
    except OSError:
        version = ""
    return f"/output/{rel}{version}"


def _experiment_history_url_for_path(source: str, path_like: str | Path | None) -> str | None:
    if not path_like:
        return None
    try:
        root = _experiment_history_root(source)
        dataset_root = _experiment_dataset_root(source)
        path = Path(path_like).resolve()
        if not path.is_file():
            return None
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.relative_to(dataset_root).as_posix()
    except Exception:
        return None
    version = ""
    try:
        version = f"?v={int(path.stat().st_mtime_ns)}"
    except OSError:
        version = ""
    return f"/experiment-history/{_normalize_history_source(source)}/{rel}{version}"


def create_app() -> Flask:
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
        static_url_path="/static",
    )

    @app.route("/")
    def index() -> str:
        static_root = Path(app.static_folder or "")
        static_version = 0
        for name in ("app.js", "styles.css"):
            try:
                static_version = max(static_version, int((static_root / name).stat().st_mtime_ns))
            except OSError:
                continue
        return render_template(
            "index.html",
            static_version=static_version,
        )

    @app.route("/output/<path:filename>")
    @app.route("/results/<path:filename>")
    def get_result_file(filename: str):
        path = _safe_results_path(filename)
        return _send_uncached_generated_file(path)

    @app.route("/experiment-history/<source>/<path:filename>")
    def get_experiment_history_file(source: str, filename: str):
        path = _safe_experiment_history_path(source, filename)
        return _send_uncached_generated_file(path)

    @app.route("/samples/<path:filename>")
    def get_sample_file(filename: str):
        candidate = (SAMPLES_DIR / filename).resolve()
        if not str(candidate).startswith(str(SAMPLES_DIR.resolve())):
            raise ValueError("Invalid sample path.")
        return send_from_directory(str(candidate.parent), candidate.name)

    @app.route("/fonts/<path:filename>")
    def get_font_file(filename: str):
        return send_from_directory(FONT_DIR, filename)

    @app.route("/api/health")
    def health() -> Any:
        return jsonify({"status": "ok"})

    @app.route("/api/results", methods=["GET"])
    def list_results() -> Any:
        return jsonify({"items": _list_generated_history_items()})

    @app.route("/api/generated/history", methods=["GET", "DELETE"])
    def generated_history() -> Any:
        try:
            source = _normalize_history_source(request.args.get("source", "results"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if request.method == "DELETE":
            if source != "results":
                return jsonify({"error": "Experiment history sources are read-only."}), 400
            try:
                payload = request.get_json(silent=True) or {}
                out_prefix = str(
                    payload.get("out_prefix")
                    or payload.get("id")
                    or request.args.get("out_prefix")
                    or request.args.get("id")
                    or ""
                ).strip()
                if not out_prefix:
                    return jsonify({"error": "`out_prefix` is required."}), 400
                result = _delete_generated_history_item(out_prefix)
                return jsonify({"ok": True, **result})
            except FileNotFoundError as exc:
                return jsonify({"error": str(exc)}), 404
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            except Exception as exc:
                app.logger.exception("Failed to delete generated history item")
                return jsonify({"error": f"Failed to delete generated history item: {exc}"}), 500
        if source == "results":
            return jsonify({"items": _list_generated_history_items(), "source": source})
        return jsonify({"items": _list_experiment_history_items(source), "source": source})

    @app.route("/api/providers", methods=["GET"])
    def providers() -> Any:
        defaults = models()
        provider = str(request.args.get("provider") or get_default_provider()).strip().lower()
        if provider not in defaults:
            provider = get_default_provider()
        model = str(request.args.get("model") or defaults.get(provider) or "").strip()
        return jsonify(
            {
                "defaults": defaults,
                "default_provider": get_default_provider(),
                "thinking_options": list(thinking_options(provider, model)),
                "availability": {
                    "openai": available("openai"),
                    "anthropic": available("anthropic"),
                    "gemini": available("gemini"),
                },
            }
        )

    @app.route("/api/conversational/resolve", methods=["POST"])
    def conversational_resolve() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                app.logger.warning("/api/conversational/resolve 400: missing text")
                return jsonify({"error": "`text` is required."}), 400
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            thinking_enabled = _parse_thinking_enabled(payload)
            input_image = _parse_input_image(payload)
            agent = HandwritingAgent(seed=42)
            resolved = agent._resolve_conversational_text(
                instruction=text,
                provider=provider,
                model=model,
                input_image=input_image,
                thinking_enabled=thinking_enabled,
                thinking_level=_parse_thinking_level(payload),
            )
            return jsonify({"resolved_text": resolved, "original_text": text})
        except (ValueError, ProviderError) as exc:
            app.logger.warning("/api/conversational/resolve 400: %s", exc)
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            app.logger.exception("/api/conversational/resolve 500")
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/image/prepare", methods=["POST"])
    def image_prepare() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                return jsonify({"error": "`text` is required."}), 400
            input_image = _parse_input_image(payload)
            if input_image is None:
                return jsonify({"error": "`input_image` is required."}), 400
            seed = int(payload.get("seed", 42))
            style = _parse_style(payload)
            interaction_mode = _parse_interaction_mode(payload)
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            out_prefix = _make_generate_prefix_for_text(text)
            agent = HandwritingAgent(seed=seed)
            prepared = agent.prepare_image_edit(
                text=text,
                out_prefix=out_prefix,
                style_overrides=style,
                input_image=input_image,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
            )
            return jsonify(_prepared_context_payload(prepared, text=text, summary="Context prepared.", mode="image"))
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/preset/prepare", methods=["POST"])
    def preset_prepare() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                return jsonify({"error": "`text` is required."}), 400
            seed = int(payload.get("seed", 42))
            style = _parse_style(payload)
            interaction_mode = _parse_interaction_mode(payload)
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            out_prefix = _make_generate_prefix_for_text(text)
            agent = HandwritingAgent(seed=seed)
            sample_image = agent._render_preset_font_sample_image(text, style)
            if not sample_image:
                return jsonify({"error": "Failed to render preset font to image."}), 500
            prepared = agent.prepare_image_edit(
                text=text,
                out_prefix=out_prefix,
                style_overrides=style,
                input_image=sample_image,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
            )
            return jsonify(
                _prepared_context_payload(
                    prepared,
                    text=text,
                    summary="Preset font context prepared.",
                    mode="preset_font",
                    include_profile=False,
                )
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/stroke/prepare", methods=["POST"])
    def stroke_prepare() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                return jsonify({"error": "`text` is required."}), 400
            input_canvas = _parse_input_canvas(payload)
            if input_canvas is None or not input_canvas.get("strokes"):
                return jsonify({"error": "`input_canvas` with at least one stroke is required."}), 400
            seed = int(payload.get("seed", 42))
            style = _parse_style(payload)
            interaction_mode = _parse_interaction_mode(payload)
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            out_prefix = _make_generate_prefix_for_text(text)
            agent = HandwritingAgent(seed=seed)
            prepared = agent.prepare_stroke_edit(
                text=text,
                out_prefix=out_prefix,
                style_overrides=style,
                input_canvas=input_canvas,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
            )
            return jsonify(_prepared_context_payload(prepared, text=text, summary="Context prepared.", mode="stroke"))
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/image/save-generate/start", methods=["POST"])
    def image_save_generate_start() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            return jsonify(
                _start_edited_context_generation(
                    payload,
                    operation="image-save-generate",
                    method_name="generate_from_edited_image_context",
                )
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/image/save", methods=["POST"])
    def image_save() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            out_prefix = _optional_str(payload, "out_prefix")
            if not out_prefix:
                return jsonify({"error": "`out_prefix` is required."}), 400
            edited_boxes = _parse_edited_boxes(payload)
            style = _parse_style(payload)
            interaction_mode = _parse_interaction_mode(payload)
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            agent = HandwritingAgent(seed=int(payload.get("seed", 42) or 42))
            saved = agent.save_edited_image_context(
                out_prefix=out_prefix,
                edited_boxes=edited_boxes,
                target_text=str(payload.get("text", "") or "").strip(),
                style_overrides=style,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
            )
            return jsonify(
                _prepared_context_payload(
                    saved,
                    text=str(payload.get("text", "") or "").strip(),
                    summary="Edited image context saved.",
                    mode="image",
                )
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/stroke/save", methods=["POST"])
    def stroke_save() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            out_prefix = _optional_str(payload, "out_prefix")
            if not out_prefix:
                return jsonify({"error": "`out_prefix` is required."}), 400
            edited_boxes = _parse_edited_boxes(payload)
            style = _parse_style(payload)
            interaction_mode = _parse_interaction_mode(payload)
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            agent = HandwritingAgent(seed=int(payload.get("seed", 42) or 42))
            saved = agent.save_edited_stroke_context(
                out_prefix=out_prefix,
                edited_boxes=edited_boxes,
                target_text=str(payload.get("text", "") or "").strip(),
                style_overrides=style,
                interaction_mode=interaction_mode,
                provider=provider,
                model=model,
            )
            return jsonify(
                _prepared_context_payload(
                    saved,
                    text=str(payload.get("text", "") or "").strip(),
                    summary="Edited stroke context saved.",
                    mode="stroke",
                )
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/stroke/save-generate/start", methods=["POST"])
    def stroke_save_generate_start() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            return jsonify(
                _start_edited_context_generation(
                    payload,
                    operation="stroke-save-generate",
                    method_name="generate_from_edited_stroke_context",
                )
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/generate/start", methods=["POST"])
    def generate_start() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            interaction_mode = _parse_interaction_mode(payload)
            history_interaction_mode = mode_value(payload.get("history_interaction_mode")) or interaction_mode
            text = str(payload.get("text", "")).strip()
            prompt_text = str(payload.get("prompt", "") or "").strip() or text
            input_canvas = _parse_input_canvas(payload)
            input_image = _parse_input_image(payload)
            input_source = str(payload.get("input_source", "") or "").strip().lower()
            if input_source not in {"image", "canvas", "font"}:
                input_source = "canvas" if input_canvas else ("image" if input_image else "")
            if not text:
                return jsonify({"error": "`text` is required."}), 400
            if input_image is None and (input_canvas is None or not input_canvas.get("strokes")):
                return jsonify({"error": "`input_image` or `input_canvas` with at least one stroke is required."}), 400
            seed = int(payload.get("seed", 42))
            style = _parse_style(payload)
            use_agent = bool(payload.get("use_agent", True))
            if not use_agent:
                return jsonify({"error": "Local mode is disabled. Use an SVG-source LLM mode."}), 400
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            planning_mode = "svg_source"
            resolved_text = text
            worker_interaction_mode = interaction_mode
            experiment_source, experiment_bundle, out_prefix = _resolve_generation_output(
                _optional_str(payload, "out_prefix"),
                resolved_text,
            )
            _clear_output_bundle(out_prefix)
            _seed_run_artifacts(out_prefix)
            _save_history_source(
                out_prefix,
                input_image=input_image,
                input_canvas=input_canvas,
                input_source=input_source,
            )
            run = _create_run(operation="generate", text=resolved_text, out_prefix=out_prefix)
            experiment_artifacts = None
            if experiment_source and experiment_bundle:
                experiment_artifacts = _experiment_bundle_artifacts(
                    experiment_source,
                    Path(out_prefix),
                    Path(out_prefix).parent,
                )
                run["paths"] = experiment_artifacts["paths"]
                run["urls"] = experiment_artifacts["urls"]
            _store_run(run)

            def _worker() -> None:
                try:
                    _update_run(
                        run["id"],
                        status="running",
                        stage="startup",
                        message="Preparing handwriting imitation context...",
                    )
                    agent = HandwritingAgent(seed=seed)

                    def _on_progress(info: dict[str, Any]) -> None:
                        if not isinstance(info, dict):
                            return
                        msg = str(info.get("message", "") or "Generating handwriting...")
                        progress = {
                            "completed_chars": int(info.get("completed_chars", 0) or 0),
                            "total_chars": int(
                                info.get("total_chars", run.get("progress", {}).get("total_chars", 0)) or 0
                            ),
                            "current_char_index": info.get("current_char_index", None),
                            "current_char": str(info.get("current_char", "") or ""),
                            "current_stroke_count": int(info.get("current_stroke_count", 0) or 0),
                        }
                        _update_run(
                            run["id"],
                            status="running",
                            stage=info.get("stage", None),
                            message=msg,
                            progress=progress,
                            paths=(experiment_artifacts["paths"] if experiment_artifacts else info.get("paths", None)),
                            urls=(experiment_artifacts["urls"] if experiment_artifacts else info.get("urls", None)),
                        )

                    result = agent.generate(
                        text=resolved_text,
                        out_prefix=out_prefix,
                        style_overrides=style,
                        use_agent=use_agent,
                        provider=provider,
                        model=model,
                        planning_mode=planning_mode,
                        mode=worker_interaction_mode,
                        input_canvas=input_canvas,
                        input_image=input_image,
                        progress_callback=_on_progress,
                    )
                    _annotate_generated_bundle(
                        out_prefix=out_prefix,
                        prompt=prompt_text,
                        input_image=input_image,
                        input_canvas=input_canvas,
                        interaction_mode=history_interaction_mode,
                        input_source=input_source,
                    )
                    result_payload = _generation_result_payload(
                        result,
                        experiment_source,
                        experiment_bundle,
                    )
                    _update_run(
                        run["id"],
                        status="succeeded",
                        message=str(result_payload.get("summary", "Done.") or "Done."),
                        result=result_payload,
                        paths=result_payload.get("paths", None),
                        urls=result_payload.get("urls", None),
                        progress={
                            "completed_chars": int(run.get("progress", {}).get("total_chars", 0) or 0),
                            "total_chars": int(run.get("progress", {}).get("total_chars", 0) or 0),
                            "current_char_index": None,
                            "current_char": "",
                            "current_stroke_count": 0,
                        },
                    )
                except Exception as exc:
                    _fail_run(run["id"], exc)

            threading.Thread(target=_worker, daemon=True).start()
            return jsonify(
                {
                    "run_id": run["id"],
                    "status": run["status"],
                    "message": run["message"],
                    "resolved_text": resolved_text,
                    "progress": run["progress"],
                    "paths": run["paths"],
                    "urls": run["urls"],
                    "status_url": f"/api/runs/{run['id']}",
                }
            )
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/runs/<run_id>", methods=["GET"])
    def run_status(run_id: str) -> Any:
        run = _get_run(run_id)
        if run is None:
            return jsonify({"error": f"Run not found: {run_id}"}), 404
        return jsonify(run)

    @app.route("/api/generate", methods=["POST"])
    def generate() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            interaction_mode = _parse_interaction_mode(payload)
            history_interaction_mode = mode_value(payload.get("history_interaction_mode")) or interaction_mode
            text = str(payload.get("text", "")).strip()
            prompt_text = str(payload.get("prompt", "") or "").strip() or text
            input_canvas = _parse_input_canvas(payload)
            input_image = _parse_input_image(payload)
            if not text:
                return jsonify({"error": "`text` is required."}), 400
            if input_image is None and (input_canvas is None or not input_canvas.get("strokes")):
                return jsonify({"error": "`input_image` or `input_canvas` with at least one stroke is required."}), 400
            seed = int(payload.get("seed", 42))
            style = _parse_style(payload)
            use_agent = bool(payload.get("use_agent", True))
            if not use_agent:
                return jsonify({"error": "Local mode is disabled. Use an SVG-source LLM mode."}), 400
            provider = (_optional_str(payload, "provider") or "").lower() or None
            model = _optional_str(payload, "model")
            planning_mode = "svg_source"
            resolved_text = text
            experiment_source, experiment_bundle, out_prefix = _resolve_generation_output(
                _optional_str(payload, "out_prefix"),
                resolved_text,
            )
            _clear_output_bundle(out_prefix)
            _save_history_source(
                out_prefix,
                input_image=input_image,
                input_canvas=input_canvas,
            )

            agent = HandwritingAgent(seed=seed)
            result = agent.generate(
                text=resolved_text,
                out_prefix=out_prefix,
                style_overrides=style,
                use_agent=use_agent,
                provider=provider,
                model=model,
                planning_mode=planning_mode,
                mode=interaction_mode,
                input_canvas=input_canvas,
                input_image=input_image,
            )
            _annotate_generated_bundle(
                out_prefix=out_prefix,
                prompt=prompt_text,
                input_image=input_image,
                input_canvas=input_canvas,
                interaction_mode=history_interaction_mode,
            )
            return jsonify(
                _generation_result_payload(
                    result,
                    experiment_source,
                    experiment_bundle,
                )
            )

        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/provider/complete", methods=["POST"])
    def provider_complete() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            provider = (_optional_str(payload, "provider") or "").lower()
            prompt = str(payload.get("prompt", "")).strip()
            if not provider:
                return jsonify({"error": "`provider` is required."}), 400
            if not prompt:
                return jsonify({"error": "`prompt` is required."}), 400

            system = _optional_str(payload, "system")
            model = _optional_str(payload, "model")
            max_tokens = int(payload.get("max_tokens", 256))
            temperature = float(payload.get("temperature", 0.2))
            thinking_enabled = _parse_thinking_enabled(payload)

            response = complete_text(
                provider=provider,
                prompt=prompt,
                system=system,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking_enabled=thinking_enabled,
                thinking_level=_parse_thinking_level(payload),
            )
            return jsonify({"provider": response.provider, "model": response.model, "text": response.text})

        except ProviderError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/output/restyle", methods=["POST"])
    def output_restyle() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            requested_prefix = (
                _optional_str(payload, "out_prefix")
                or _optional_str(payload, "result_base")
                or _optional_str(payload, "json_path")
                or ""
            )
            experiment_source = ""
            experiment_bundle = ""
            if str(requested_prefix or "").strip().startswith("experiment:"):
                experiment_source, experiment_bundle, out_prefix = _resolve_experiment_output_prefix(requested_prefix)
            else:
                out_prefix = _resolve_output_prefix(requested_prefix)
            style = _parse_style(payload)
            seed = int(payload.get("seed", 42))
            agent = HandwritingAgent(seed=seed)
            result = agent.restyle_saved_output(
                out_prefix=out_prefix,
                style_overrides=style,
            )
            if experiment_source and experiment_bundle:
                _sync_experiment_prompt_metadata(experiment_source, experiment_bundle)
                _sync_experiment_parent_artifacts(experiment_source, experiment_bundle, result)
                item = _experiment_history_item(experiment_source, experiment_bundle)
                item["summary"] = result.summary
                return jsonify(item)
            return jsonify(_payload_from_result(result))
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/output/raw-svg-save", methods=["POST"])
    def output_raw_svg_save() -> Any:
        try:
            payload = request.get_json(force=True) or {}
            requested_prefix = (
                _optional_str(payload, "out_prefix")
                or _optional_str(payload, "result_base")
                or _optional_str(payload, "json_path")
                or ""
            )
            experiment_source = ""
            experiment_bundle = ""
            if str(requested_prefix or "").strip().startswith("experiment:"):
                experiment_source, experiment_bundle, out_prefix = _resolve_experiment_output_prefix(requested_prefix)
            else:
                out_prefix = _resolve_output_prefix(requested_prefix)
            raw_svg_text = str(payload.get("raw_svg", "") or "").strip()
            if not raw_svg_text:
                return jsonify({"error": "`raw_svg` is required."}), 400
            style = _parse_style(payload)
            seed = int(payload.get("seed", 42))
            agent = HandwritingAgent(seed=seed)
            result = agent.update_saved_source_raw_svg(
                out_prefix=out_prefix,
                raw_svg_text=raw_svg_text,
                style_overrides=style,
            )
            if experiment_source and experiment_bundle:
                _sync_experiment_prompt_metadata(experiment_source, experiment_bundle)
                _sync_experiment_parent_artifacts(experiment_source, experiment_bundle, result)
                item = _experiment_history_item(experiment_source, experiment_bundle)
                item["summary"] = result.summary
                return jsonify(item)
            return jsonify(_payload_from_result(result))
        except (ValueError, ProviderError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    return app


if __name__ == "__main__":
    app = create_app()
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8090"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    print(f"HandwritingAgent web app: http://{host}:{port}")
    app.run(
        host=host,
        port=port,
        debug=debug,
        load_dotenv=False,
        request_handler=_QuietPollingRequestHandler,
    )
