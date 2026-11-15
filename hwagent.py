#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.run import ensure_provider, parse_index, parse_range, run_batch, run_single, sample, single_output, subjects
from core.synthesis.modes import normalize_mode, thinking_state
from core.utils.providers import get_default_provider, models
from experiments.ablations.ablation import run as run_ablation


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Generate handwriting for the paper experiments.")
    add = cli.add_argument
    add("--provider")
    add("--model")
    add("--thinking")
    add("--show-thinking", action="store_true")
    add("--mode", choices=("non_conversational", "conversational"))
    add("--sample")
    add("--seed", type=int, default=42)
    add("--sample-retries", type=int, default=3, help="Generation attempts per sample (1-3).")
    add("--keep-artifacts", action="store_true")
    add("--overwrite", action="store_true")
    add("--ablation", action="store_true")
    add("--subject", choices=tuple(subjects))
    add("--style", type=Path)
    add("--text")
    add("--output", type=Path)
    add("--manifest", type=Path)
    add("--iam-dir", type=Path, help="Dataset root override.")
    add("--out-dir", type=Path)
    add("--range", help="Inclusive START-END range.")
    add("-n", "--limit", type=int, dest="batch_n")
    return cli


def main() -> int:
    args = parser().parse_args()
    try:
        args.index_range = parse_range(args.range)
        if args.ablation:
            return run_ablation(args, run_batch)
        inferred = next(
            (provider for prefix, provider in (("gemini", "gemini"), ("claude", "anthropic"))
             if str(args.model or "").lower().startswith(prefix)),
            None,
        )
        provider = str(args.provider or inferred or get_default_provider()).strip().lower()
        ensure_provider(provider)
        model = str(args.model or models()[provider]).strip()
        thinking, _ = thinking_state(provider, args.thinking, model=model)
        subject_key = args.subject or "iam_lines"
        subject = subjects[subject_key]
        data_dir = args.iam_dir.resolve() if args.iam_dir else subject.data
        manifest = args.manifest.resolve() if args.manifest else data_dir / "all_manifest.json"
        out_dir = args.out_dir.resolve() if args.out_dir else subject.output
        if args.mode and normalize_mode(args.mode) != subject.mode:
            print(f"--subject {subject_key} uses {subject.mode}; ignoring --mode {args.mode!r}.", file=sys.stderr)
        options = dict(provider=provider, model=model, thinking=thinking, seed=args.seed,
                       keep_artifacts=args.keep_artifacts, interaction_mode=subject.mode,
                       show_thinking=args.show_thinking, sample_retries=args.sample_retries)
        if args.sample is not None:
            if args.style:
                raise ValueError("Do not combine --sample with --style.")
            index = parse_index(args.sample)
            need_text = not subject.replicate or subject.expression
            style, text, meta = sample(data_dir, manifest, index, need_text)
            expression = text if subject.expression else ""
            run_single(style_image=style, text=text,
                       output=single_output(args.output) if args.output else out_dir / f"generated_{index:04d}.png",
                       sample_meta=meta, force_textless=subject.replicate,
                       sample_reference_text_hint=text or expression, expression_latex=expression, **options)
            return 0
        if args.style is None and args.text is None and args.output is None:
            run_batch(data_dir=data_dir, manifest_path=manifest, out_dir=out_dir, index_range=args.index_range,
                      limit=args.batch_n, overwrite=args.overwrite, force_textless=subject.replicate,
                      subject_key=subject_key, **options)
            return 0
        if args.style is None:
            raise ValueError("Single mode requires --style.")
        expression = args.text.strip() if subject.expression and args.text else ""
        run_single(style_image=args.style.resolve(), text=args.text, output=single_output(args.output),
                   force_textless=subject.replicate, sample_reference_text_hint=args.text or "",
                   expression_latex=expression, **options)
        return 0
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
