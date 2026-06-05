"""
src/12_run_phase2b_visual.py

Phase 2b driver: run the three scoring regimes on the visual Exp 4
stimulus set for one vision-LM × both image conditions.

Mirrors ``src/02_run_phase1.py`` one-for-one but for multimodal models.
Each item is run **twice** (locked image + nonlocked image); the
DC-PMI baseline is text-only (no image) per decision (4) of the
2026-05-30 methodology entry.

Append-only JSONL output with hash-based cache-skip: the image-bytes
SHA-256 is part of the cache key, so swapping the PNG (e.g. different
resolution) invalidates the affected rows.

Usage
-----
    python -m src.12_run_phase2b_visual --model Qwen/Qwen2-VL-2B-Instruct

Inputs
------
    data/processed/stimuli_phase1.csv
    data/processed/exp4_visual_manifest.csv
    experiments/.../img_locked/*.svg
    experiments/.../img_nonlocked/*.svg
    (PNGs cached on demand in data/processed/exp4_diagrams_png/)

Outputs (per model)
-------------------
    results/raw/<model_slug>/exp4_visual/scores.jsonl
    results/raw/<model_slug>/exp4_visual/generations.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESULTS, ROOT
from src.llm.adapters.hf_qwen_vl import DEFAULT_MODEL_ID, HFQwenVLAdapter
from src.runners.phase2b_visual import (
    MAX_NEW_TOKENS_DEFAULT,
    model_slug,
    run_phase2b_visual,
)
from src.stimuli.svg_to_png import DEFAULT_WIDTH_PX


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=(
            "HF Hub vision-LM id. Default: "
            f"'{DEFAULT_MODEL_ID}' (validation backbone)."
        ),
    )
    parser.add_argument(
        "--items-csv",
        type=Path,
        default=DATA_PROCESSED / "stimuli_phase1.csv",
        help="Path to the Phase-1 stimuli CSV.",
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=DATA_PROCESSED / "exp4_visual_manifest.csv",
        help="Path to the Exp 4 visual manifest CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for scores.jsonl + generations.jsonl. "
            "Defaults to results/raw/<model_slug>/exp4_visual/."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS_DEFAULT,
        help=(
            f"Cap for regime-1 generation (default {MAX_NEW_TOKENS_DEFAULT}). "
            "Cached rows record this value so different budgets "
            "coexist as separate caches."
        ),
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=4,
        help="Print a progress line every N items (default 4).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=("If set, run only the first N Exp 4 items. Used for " "smoke tests."),
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=DEFAULT_WIDTH_PX,
        help=(
            f"Width in pixels for the rasterized PNGs (default "
            f"{DEFAULT_WIDTH_PX}). The aspect ratio is preserved. "
            "Smaller values yield fewer vision tokens and faster "
            "forward passes; 384 is roughly 3-4× faster than 768 "
            "on CPU. PNGs at different widths coexist as separate "
            "cache entries, so changing this value forces "
            "re-rasterization but does NOT invalidate existing "
            "model runs at other widths."
        ),
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = RESULTS / "raw" / model_slug(args.model) / "exp4_visual"

    args.items_csv = args.items_csv.resolve()
    args.manifest_csv = args.manifest_csv.resolve()
    args.output_dir = args.output_dir.resolve()

    print(f"Loading {args.model}...")
    adapter = HFQwenVLAdapter(model_id=args.model)
    print(f"  model_revision = {adapter.model_revision}")

    items = pd.read_csv(
        args.items_csv,
        encoding="utf-8",
        keep_default_na=False,
    )
    manifest = pd.read_csv(
        args.manifest_csv,
        encoding="utf-8",
        keep_default_na=False,
    )

    exp4 = items[items["in_exp4"].astype(str).isin({"True", "true", "1"})]
    n_total = len(exp4)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(f"--limit must be positive, got {args.limit}")
        exp4 = exp4.head(args.limit)
    print(
        f"Loaded {len(exp4)}/{n_total} Exp 4 items from "
        f"{_display(args.items_csv)}"
        + (f"  (--limit {args.limit})" if args.limit is not None else "")
    )
    print(f"Manifest: {_display(args.manifest_csv)}")
    print(f"Writing to: {_display(args.output_dir)}")
    print()

    summary = run_phase2b_visual(
        adapter,
        items=exp4,
        manifest=manifest,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        log_every=args.log_every,
        image_width=args.image_width,
    )

    print()
    print("Summary:")
    print(
        f"  scores:      new={summary['n_score_new']:>4d}  "
        f"cached={summary['n_score_cached']:>4d}"
    )
    print(
        f"  generations: new={summary['n_gen_new']:>4d}  "
        f"cached={summary['n_gen_cached']:>4d}"
    )


if __name__ == "__main__":
    main()
