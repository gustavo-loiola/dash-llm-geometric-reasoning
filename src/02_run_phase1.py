"""
src/02_run_phase1.py

Run the three Phase-1 scoring regimes (verbalized FC, raw logprob,
DC-PMI) on the 70-item Phase-1 stimulus set for one model. Append-only
JSONL output with hash-based cache-skip: re-running picks up where a
prior run left off; changing prompts (in ``src/llm/prompts.py``)
invalidates the affected cache rows automatically.

Usage
-----
    # Local HF model (all three regimes):
    python -m src.02_run_phase1 --model Qwen/Qwen2.5-1.5B-Instruct

    # Hosted Gemini model (regime 1 only — see --backend help and
    # docs/methodology_decisions.md). Needs GEMINI_API_KEY in env/.env:
    python -m src.02_run_phase1 --backend gemini --model gemini-2.5-flash

Inputs
------
    data/processed/stimuli_phase1.csv

Outputs (per model)
-------------------
    results/raw/<model_slug>/scores.jsonl
    results/raw/<model_slug>/generations.jsonl

where ``<model_slug>`` is the HF id with ``/`` replaced by ``--``
(matches the HF cache convention).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESULTS, ROOT
from src.llm.adapter import ModelAdapter
from src.runners.phase1 import COT_MAX_NEW_TOKENS_DEFAULT, model_slug, run_phase1


def _display(path: Path) -> str:
    """Path relative to project ROOT when possible, absolute otherwise."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def build_adapter(args: argparse.Namespace) -> ModelAdapter:
    """
    Construct the model adapter for the selected ``--backend``.

    Backend imports are deferred so a Gemini run does not import
    torch/transformers, and a local HF run does not require the
    google-genai SDK.
    """
    if args.backend == "hf":
        from src.llm.adapters.hf_transformers import HFTransformersAdapter

        placement = (
            f"device_map={args.device_map}"
            if args.device_map is not None
            else f"device={args.device}"
        )
        print(
            f"  backend=hf  {placement}  dtype={args.dtype}"
            + ("  load_in_4bit=True" if args.load_in_4bit else "")
        )
        return HFTransformersAdapter(
            model_id=args.model,
            device=args.device,
            torch_dtype=args.dtype,
            device_map=args.device_map,
            load_in_4bit=args.load_in_4bit,
        )

    if args.backend == "gemini":
        from src.llm.adapters.gemini import GeminiAdapter

        for flag, is_set in (
            ("--device-map", args.device_map is not None),
            ("--load-in-4bit", args.load_in_4bit),
        ):
            if is_set:
                print(
                    f"  [warn] {flag} is ignored for backend=gemini "
                    "(hosted API; no local placement).",
                    flush=True,
                )
        # Negative budget is the CLI spelling for "model default" (None) —
        # needed for Gemini 2.5 Pro, which cannot fully disable thinking.
        thinking_budget = None if args.thinking_budget < 0 else args.thinking_budget
        # Default the per-run cap to the free-tier daily quota so a single
        # invocation stops cleanly at the limit; the JSONL cache lets the
        # next day's run resume. Run AT MOST ONCE PER DAY (the counter is
        # per-process, not per-calendar-day).
        max_calls = args.max_api_calls if args.max_api_calls is not None else 20
        print(
            f"  backend=gemini  temperature=0.0  thinking_budget={thinking_budget}"
            f"  max_api_calls={max_calls}"
            f"  min_interval={args.gemini_min_interval}s"
        )
        return GeminiAdapter(
            model_id=args.model,
            thinking_budget=thinking_budget,
            max_calls=max_calls,
            min_seconds_between_calls=args.gemini_min_interval,
        )

    raise ValueError(f"Unknown backend {args.backend!r}")


def _is_gemini_drip_stop(exc: BaseException) -> bool:
    """
    True for the two conditions under which a free-tier Gemini drip should
    stop *cleanly* rather than crash: our per-run budget cap
    (``GeminiBudgetError``), or a 429 rate/quota limit returned by the API
    after retries are exhausted. Any other error is a real failure and
    must propagate.
    """
    from src.llm.adapters.gemini import GeminiBudgetError

    if isinstance(exc, GeminiBudgetError):
        return True
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        return False
    return isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Model id. For --backend hf: an HF Hub id "
            "(e.g. 'Qwen/Qwen2.5-1.5B-Instruct'). For --backend gemini: a "
            "Gemini model name (e.g. 'gemini-2.5-flash')."
        ),
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="hf",
        choices=["hf", "gemini"],
        help=(
            "Model backend (default 'hf'). 'hf' runs a local Hugging Face "
            "causal LM (all three regimes). 'gemini' calls the Google "
            "Gemini API via google-genai and runs REGIME 1 ONLY "
            "(verbalized forced choice); it cannot score arbitrary "
            "completions, so regimes 2/3 (DC-PMI) are skipped. The "
            "device/dtype/4-bit flags apply to 'hf' only."
        ),
    )
    parser.add_argument(
        "--items-csv",
        type=Path,
        default=DATA_PROCESSED / "stimuli_phase1.csv",
        help="Path to the Phase-1 stimuli CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for scores.jsonl + generations.jsonl. "
            "Defaults to results/raw/<model_slug>/."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help=(
            "torch device for single-device placement (default 'cpu'). "
            "Use 'cuda' to run on a single GPU. Ignored when --device-map "
            "or --load-in-4bit is set (accelerate owns placement then)."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16", "auto"],
        help=(
            "Compute dtype (default 'float32' for the CPU validation "
            "setup). Use 'bfloat16' on GPU for the scale-up models."
        ),
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help=(
            "Pass to from_pretrained for multi-device sharding, e.g. "
            "'auto'. Required for models too large for a single GPU; "
            "needs accelerate (already a dependency)."
        ),
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help=(
            "Load NF4-quantized via bitsandbytes (GPU-only). The PRE-"
            "REGISTERED EXCEPTION for tiers that do not fit in full "
            "precision (docs/methodology_decisions.md, 2026-06-04). "
            "Quantization perturbs logprobs, so DC-PMI / raw-logprob "
            "numbers from a 4-bit run are NOT directly comparable to "
            "full-precision ones. Use --dtype bfloat16 alongside this."
        ),
    )
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=None,
        help=(
            "backend=gemini only. Budget guard: stop cleanly before "
            "issuing more than this many NEW API generation calls this "
            "run. Defaults to 20 (the free-tier daily quota) when unset. "
            "The counter is per-process, so run at most once per day; the "
            "runner's JSONL cache resumes the next run without repeating "
            "completed calls."
        ),
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help=(
            "backend=gemini only. Hidden-reasoning token budget. 0 "
            "(default) DISABLES thinking on Gemini 2.5 Flash so the no-CoT "
            "condition is a genuine no-CoT (see docs/methodology_decisions.md). "
            "A negative value means 'model default' (needed for 2.5 Pro, "
            "which cannot disable thinking). A positive value caps it."
        ),
    )
    parser.add_argument(
        "--gemini-min-interval",
        type=float,
        default=13.0,
        help=(
            "backend=gemini only. Minimum seconds between API calls "
            "(client-side rate limiting). Default 13.0 keeps under the "
            "free tier's 5 requests/min. Set 0 to disable on a paid tier."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help=(
            "Cap for regime-1 generation. Default depends on backend: 256 "
            "for hf (enough for 1.5B-3B instruct models to finish a CoT "
            "enumeration and commit), 1536 for gemini (Flash writes a much "
            "longer analysis and needs room to reach its commitment — see "
            "docs/methodology_decisions.md). Cached rows record this value, "
            "so different budgets coexist as separate caches."
        ),
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=5,
        help="Print a progress line every N items (default 5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "If set, run only the first N items (in CSV order). Used for "
            "smoke tests; the cache layout is identical, so a subsequent "
            "full run picks up the remaining items without redoing these."
        ),
    )
    parser.add_argument(
        "--include-cot",
        action="store_true",
        help=(
            "Additionally run the Phase 2 Lampinen-style CoT variant: "
            "for each item, generate a free reasoning trace from the "
            "zero-shot-CoT prompt, then score every candidate option "
            "against (CoT prompt + trace + 'Answer:\\n'). Emits new "
            "rows with variant='full_cot' to both JSONL files; reuses "
            "the no-CoT baseline rows for DC-PMI. Pre-registered in "
            "docs/methodology_decisions.md (2026-05-29 Phase 2 entry)."
        ),
    )
    parser.add_argument(
        "--cot-max-new-tokens",
        type=int,
        default=COT_MAX_NEW_TOKENS_DEFAULT,
        help=(
            f"Cap for the CoT trace generation (default "
            f"{COT_MAX_NEW_TOKENS_DEFAULT}). Larger than "
            f"--max-new-tokens because the model must complete a "
            f"reasoning trace AND a final commitment before truncation. "
            f"Ignored unless --include-cot is passed."
        ),
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = RESULTS / "raw" / model_slug(args.model)

    # Resolve to absolute so the project-relative display below works for
    # user-supplied relative paths (e.g. `--output-dir results/raw/foo`).
    args.items_csv = args.items_csv.resolve()
    args.output_dir = args.output_dir.resolve()

    print(f"Loading {args.model}...")
    adapter = build_adapter(args)
    print(f"  model_revision = {adapter.model_revision}")

    items = pd.read_csv(
        args.items_csv,
        encoding="utf-8",
        keep_default_na=False,
    )
    n_total = len(items)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(f"--limit must be positive, got {args.limit}")
        items = items.head(args.limit)
    print(
        f"Loaded {len(items)}/{n_total} items from "
        f"{_display(args.items_csv)}"
        + (f"  (--limit {args.limit})" if args.limit is not None else "")
    )
    print(f"Writing to {_display(args.output_dir)}")

    # Per-backend default generation budget. Gemini Flash writes a much
    # longer free-form analysis than the small HF instruct models, so it
    # needs more room to reach its committed letter (see methodology log).
    if args.max_new_tokens is not None:
        max_new_tokens = args.max_new_tokens
    else:
        max_new_tokens = 1536 if args.backend == "gemini" else 256
    print(f"  max_new_tokens = {max_new_tokens}")
    print()

    # On a generate-only hosted API, either our per-run budget cap or the
    # provider's 429 quota limit stops the run. Catch both so a free-tier
    # daily drip ends cleanly — partial results are already written
    # (append-only), and the JSONL cache resumes the next run.
    try:
        summary = run_phase1(
            adapter,
            items,
            args.output_dir,
            max_new_tokens=max_new_tokens,
            log_every=args.log_every,
            include_cot=args.include_cot,
            cot_max_new_tokens=args.cot_max_new_tokens,
        )
    except Exception as exc:
        if args.backend == "gemini" and _is_gemini_drip_stop(exc):
            n_calls = getattr(adapter, "n_calls", "?")
            print()
            print(
                f"Stopped at the API quota after {n_calls} new call(s) this "
                f"run. Partial results are saved to "
                f"{_display(args.output_dir)}. Re-run the same command (e.g. "
                f"tomorrow) to resume — completed items are cache-skipped. "
                f"Run at most once per day on the free tier."
            )
            return
        raise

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
