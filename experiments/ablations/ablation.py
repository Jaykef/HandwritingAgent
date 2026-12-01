from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from collections.abc import Callable

NO_THINKING_PROMPT = """
You are an expert handwriting synthesis agent. Discretely imitate the supplied handwriting to write the exact target text. Respond immediately without reasoning, commentary, or a <thinking> block.

Final target text:
{full_text}

The target is literal: do not translate, correct, add, omit, or reorder characters. The sample image provides style; traced SVG/XML only supports geometric reasoning and must never be copied.

Grounding evidence:
{reference_section}

Output canvas: {canvas_width}x{canvas_height}; discrete grid: {grid_cols}x{grid_rows}.

RESPONSE FORMAT:
<answer>
  <text>{text_xml}</text>
{optional_prompt_xml}  <char i="0" ch="A" label="A">
    <target i="0" ch="A"/>
    <strokes><s1><points>x6y75 x12y20 x18y75</points><t_values>0 0.5 1</t_values></s1></strokes>
  </char>
</answer>
Return no Markdown, prose, or tags outside this format.

Grid: {grid_instructions}

Use fresh discrete stroke geometry that preserves the sample's construction, joins, terminals, slant, spacing, baseline, pressure, colour, thickness, proportions, and natural variation.

{retry_feedback}
"""

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "iam_lines": ROOT / "Experiment-1" / "IAM-LINES",
    "iam_words": ROOT / "Experiment-1" / "IAM-WORDS",
}
THINKING = {
    "openai": {"none", "minimal", "low", "medium", "high", "xhigh", "skip"},
}
PROVIDER_KEYS = {
    "openai": ("OPENAI_API_KEY",),
}


def _level(provider: str, value: Any) -> str:
    level = str(value or "").strip().lower()
    if not level:
        raise ValueError("--ablation requires an explicit --thinking value.")
    if level in {"false", "off", "no", "disable", "disabled", "0"}:
        level = "none"
    allowed = THINKING.get(provider, set())
    if level not in allowed:
        raise ValueError(f"Invalid --thinking {value!r} for {provider}. Expected one of: {', '.join(sorted(allowed))}")
    return level


def suppresses_reasoning(provider: str, thinking: Any) -> bool:
    level = str(thinking or "").strip().lower()
    return level in {"none", "skip", "minimal", "low"}


def run_folder_name(provider: str, model: str, thinking: Any) -> str:
    if suppresses_reasoning(provider, thinking):
        return "HandwritingAgent-wo-thinking"
    raw = f"{model or provider}_thinking_{thinking or 'default'}"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "ablation"


def _validate(args: Any) -> tuple[str, str, str, list[str]]:
    forbidden = (args.style, args.text, args.output, args.out_dir)
    if any(value is not None and str(value).strip() for value in forbidden):
        raise ValueError("Do not combine --ablation with --style, --text, --output, or --out-dir.")
    provider = str(args.provider or "").strip().lower()
    if provider not in PROVIDER_KEYS:
        raise ValueError(f"Provider must be one of: {', '.join(PROVIDER_KEYS)}.")
    if not any(os.getenv(key, "").strip() for key in PROVIDER_KEYS[provider]):
        raise RuntimeError(f"Provider key is not available for '{provider}'.")
    model = str(args.model or "").strip()
    if not model:
        raise ValueError("--ablation requires an explicit --model value.")
    thinking = _level(provider, args.thinking)
    subjects = [args.subject] if args.subject else list(DATASETS)
    if any(subject not in DATASETS for subject in subjects):
        raise ValueError("--ablation supports only iam_lines and iam_words.")
    if args.iam_dir is not None and len(subjects) != 1:
        raise ValueError("--ablation with --iam-dir also requires --subject.")
    return provider, model, thinking, subjects


def _sample(args: Any) -> int | None:
    raw = str(args.sample or "").strip()
    if not raw:
        return None
    if args.subject is None:
        raise ValueError("--ablation --sample requires --subject.")
    if args.index_range is not None or args.batch_n is not None:
        raise ValueError("Do not combine --sample with --range or --limit.")
    try:
        index = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid --sample {args.sample!r}; expected a non-negative integer.") from exc
    if index < 0:
        raise ValueError(f"Invalid --sample {args.sample!r}; expected a non-negative integer.")
    return index


def run(args: Any, batch_runner: Callable[..., None]) -> int:
    """Run an IAM ablation using the normal batch generation callback."""
    try:
        provider, model, thinking, subjects = _validate(args)
        sample = _sample(args)
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 2

    suppress = suppresses_reasoning(provider, thinking)
    effective = "none" if suppress else thinking
    folder = run_folder_name(provider, model, effective)
    completed = []
    for subject in subjects:
        data_dir = Path(args.iam_dir).resolve() if args.iam_dir is not None else DATASETS[subject]
        manifest = Path(args.manifest).resolve() if args.manifest is not None else data_dir / "all_manifest.json"
        out_dir = ROOT / "ablations" / ("IAM-LINES" if subject == "iam_lines" else "IAM-WORDS") / folder
        metadata = {
            "ablation": "custom",
            "ablation_config": folder,
            "subject": subject,
            "provider": provider,
            "model": model,
            "thinking": effective,
            "thinking_label": "wo-thinking" if suppress else effective,
        }
        try:
            suffix = f" sample={sample:04d}" if sample is not None else ""
            print(
                f"[ablation] subject={subject} provider={provider} model={model} thinking={thinking}{suffix}",
                flush=True,
            )
            batch_runner(
                data_dir=data_dir,
                manifest_path=manifest,
                out_dir=out_dir,
                provider=provider,
                model=model,
                thinking=thinking,
                index_range=(sample, sample) if sample is not None else args.index_range,
                limit=None if sample is not None else args.batch_n,
                overwrite=sample is not None or args.overwrite,
                seed=args.seed,
                keep_artifacts=args.keep_artifacts,
                sample_retries=args.sample_retries,
                interaction_mode="non_conversational",
                force_textless=False,
                subject_key=subject,
                run_metadata=metadata,
                show_thinking=args.show_thinking,
                suppress_reasoning=suppress,
            )
            completed.append({**metadata, "out_dir": str(out_dir), "status": "completed"})
        except Exception as exc:
            print(f"[ablation] ERROR subject={subject}: {exc}", file=sys.stderr)
            completed.append({**metadata, "out_dir": str(out_dir), "status": "failed", "error": str(exc)})

    failed = sum(item["status"] == "failed" for item in completed)
    print(
        json.dumps(
            {"ablation": "custom", "ablation_config": folder, "runs": completed, "failed": failed},
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(bool(failed))
