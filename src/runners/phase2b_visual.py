"""
src/runners/phase2b_visual.py

Phase 2b runner: visual Exp 4 (Hamami & Amalric 2024).

Mirrors ``src/runners/phase1.py`` one-for-one but for the multimodal
paradigm. For each Exp 4 item × ``image_condition ∈ {locked, nonlocked}``
× scoring regime, it runs:

- **Regime 1 (verbalized FC)**: greedy generation against the full
  visual prompt; the trace is parsed by
  ``src.llm.parse.parse_letter_choice``.
- **Regime 2 (raw logprob)**: K candidate continuations scored against
  the full visual prompt; argmax is the prediction.
- **Regime 3 (DC-PMI)**: K candidate continuations also scored against
  the **text-only image-stripped** baseline (decision (4) of the
  2026-05-30 methodology entry); DC-PMI = ``logp_full − logp_baseline``,
  argmax of which is the prediction.

Per-item outputs are appended to two JSONL files under the model's
output directory:

- ``scores.jsonl``       — one row per (item, image_condition, variant,
  candidate); ``variant ∈ {full, baseline}``.
- ``generations.jsonl``  — one row per (item, image_condition);
  ``variant = full``.

The baseline variant has no image (``image_condition`` is recorded as
``"none"`` for those rows to keep the variant-vs-condition cross
explicit in the schema). The cache key includes the image-bytes
SHA-256 so swapping the PNG (e.g. different resolution) invalidates
cached rows.

Per ``docs/methodology_decisions.md`` (2026-05-30 entry, decision
(7)): greedy decoding, no replicates.

CoT under vision is **deferred** to Phase 2b.2 — this runner has no
``include_cot`` flag yet, matching decision (10).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.llm.parse import parse_letter_choice
from src.llm.prompts import get_option_letters
from src.llm.vision_adapter import (
    ContentBlock,
    VisionCompletionScore,
    VisionGenerationResult,
    VisionModelAdapter,
    sha256_file,
)
from src.llm.visual_prompts import (
    render_baseline_visual_prompt,
    render_full_visual_prompt,
)
from src.stimuli.exp4_visual import resolve_manifest_path
from src.stimuli.svg_to_png import DEFAULT_WIDTH_PX, ensure_png

SCORES_FILENAME = "scores.jsonl"
GENERATIONS_FILENAME = "generations.jsonl"

VARIANT_FULL = "full"
VARIANT_BASELINE = "baseline"

IMAGE_CONDITION_LOCKED = "locked"
IMAGE_CONDITION_NONLOCKED = "nonlocked"
IMAGE_CONDITION_NONE = "none"  # baseline rows (no image conditioning)

# Cap on regime-1 generation tokens. Bumped 256 -> 512 -> 1024 across two smoke
# rounds. The 2026-06-22 smoke (run at 512) showed Qwen2.5-VL-32B still hits the
# cap mid-enumeration (finish_reason="max_new_tokens", cut before stating any
# answer), so its verbalized_fc stays unparseable; raised to 1024 to give the
# most verbose panel member room to finish and emit EOS, at which point
# parse_letter_choice's full parsing (Tier-2 fallback enabled only on
# non-truncated output) recovers the final choice. Models that emit EOS before
# the cap (the other 7) are unaffected — generation stops at EOS, so no extra
# tokens are spent. This makes verbalized_fc a post-reasoning measure for verbose
# models; the locking-bias signal stays clean in raw_logprob / dc_pmi (no
# generation). The no-CoT *prompt* is unchanged. (Pixtral's 2026-06-22 warning
# was a parser gap, not truncation — it emits EOS with a clear answer the parser
# missed; fixed in src/llm/parse.py, not here.) See
# docs/methodology_decisions.md (2026-06-22 entry).
MAX_NEW_TOKENS_DEFAULT = 1024


def _hash_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _serialise_blocks(blocks: list[ContentBlock]) -> str:
    """Stable string form of a structured prompt for hashing."""
    return json.dumps(
        [b.model_dump() for b in blocks],
        sort_keys=True,
        ensure_ascii=False,
    )


def _score_cache_key(
    blocks: list[ContentBlock],
    completion: str,
    image_sha256s: list[str],
) -> str:
    """Include the image-bytes hash so changing the PNG invalidates the row."""
    return _hash_key(
        _serialise_blocks(blocks),
        completion,
        "|".join(image_sha256s),
    )


def _generation_cache_key(
    blocks: list[ContentBlock],
    max_new_tokens: int,
    image_sha256s: list[str],
) -> str:
    return _hash_key(
        _serialise_blocks(blocks),
        str(max_new_tokens),
        "|".join(image_sha256s),
    )


def _load_existing_keys(
    path: Path,
    key_fn: Callable[[dict[str, Any]], str],
) -> set[str]:
    if not path.exists():
        return set()
    keys: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            keys.add(key_fn(row))
    return keys


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_score_row(
    score: VisionCompletionScore,
    item_row: pd.Series,
    variant: str,
    image_condition: str,
    candidate_index: int,
) -> dict[str, Any]:
    return {
        "record_type": "score",
        "item_id": item_row.item_id,
        "problem_number": item_row.problem_number,
        "validity": item_row.validity,
        "is_locking": str(item_row.get("is_locking", "")),
        "variant": variant,
        "image_condition": image_condition,
        "candidate_index": candidate_index,
        "candidate_text": score.completion,
        "prompt_blocks": [b.model_dump() for b in score.prompt_blocks],
        "image_paths": score.image_paths,
        "image_sha256": score.image_sha256,
        "model_id": score.model_id,
        "model_revision": score.model_revision,
        "sequence_logprob": score.sequence_logprob,
        "token_logprobs": score.token_logprobs,
        "n_completion_tokens": score.n_completion_tokens,
        "sampling_params": score.sampling_params,
        "timestamp_utc": score.timestamp_utc.isoformat(),
    }


def _build_generation_row(
    gen: VisionGenerationResult,
    item_row: pd.Series,
    image_condition: str,
    parsed_index: int | None,
    parsed_letter: str | None,
) -> dict[str, Any]:
    return {
        "record_type": "generation",
        "item_id": item_row.item_id,
        "problem_number": item_row.problem_number,
        "validity": item_row.validity,
        "is_locking": str(item_row.get("is_locking", "")),
        "variant": VARIANT_FULL,
        "image_condition": image_condition,
        "prompt_blocks": [b.model_dump() for b in gen.prompt_blocks],
        "image_paths": gen.image_paths,
        "image_sha256": gen.image_sha256,
        "model_id": gen.model_id,
        "model_revision": gen.model_revision,
        "generated_text": gen.generated_text,
        "generated_token_ids": gen.generated_token_ids,
        "token_logprobs": gen.token_logprobs,
        "finish_reason": gen.finish_reason,
        "parsed_letter": parsed_letter,
        "parsed_index": parsed_index,
        "sampling_params": gen.sampling_params,
        "timestamp_utc": gen.timestamp_utc.isoformat(),
    }


def _conclusions(row: pd.Series) -> list[str]:
    n = int(row.n_conclusions)
    return [row[f"conclusion_{i}"] for i in range(1, n + 1)]


def _premises(row: pd.Series) -> list[str]:
    return [row[f"premise_{i}"] for i in range(1, 5)]


def model_slug(model_id: str) -> str:
    """Filesystem-safe slug, matches the Phase-1 helper."""
    return model_id.replace("/", "--")


def run_phase2b_visual(
    adapter: VisionModelAdapter,
    items: pd.DataFrame,
    manifest: pd.DataFrame,
    output_dir: Path,
    max_new_tokens: int = MAX_NEW_TOKENS_DEFAULT,
    log_every: int = 4,
    image_width: int = DEFAULT_WIDTH_PX,
) -> dict[str, int]:
    """
    Run the three Phase-2b regimes for ``adapter`` over Exp 4 items.

    Parameters
    ----------
    adapter : VisionModelAdapter
        Concrete vision adapter.
    items : pd.DataFrame
        Stimulus rows. Filtered to ``in_exp4 == True`` before iteration.
        Must carry the columns produced by
        ``src/01_build_stimuli_phase1.py``.
    manifest : pd.DataFrame
        The Exp 4 visual manifest (``data/processed/exp4_visual_manifest.csv``).
        Provides the relative SVG paths per condition; the runner
        converts each to a cached PNG on demand via
        :func:`src.stimuli.svg_to_png.ensure_png`.
    output_dir : Path
        Where ``scores.jsonl`` and ``generations.jsonl`` are appended.
    max_new_tokens : int
        Cap for regime-1 generation. Default 256.
    log_every : int
        Print a progress line every N items.

    Returns
    -------
    dict[str, int]
        ``{"n_score_new", "n_score_cached", "n_gen_new", "n_gen_cached"}``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / SCORES_FILENAME
    generations_path = output_dir / GENERATIONS_FILENAME

    existing_score_keys = _load_existing_keys(
        scores_path,
        lambda row: _score_cache_key(
            [ContentBlock(**b) for b in row["prompt_blocks"]],
            row["candidate_text"],
            row.get("image_sha256", []),
        ),
    )
    existing_gen_keys = _load_existing_keys(
        generations_path,
        lambda row: _generation_cache_key(
            [ContentBlock(**b) for b in row["prompt_blocks"]],
            int(
                row.get("sampling_params", {}).get(
                    "max_new_tokens", MAX_NEW_TOKENS_DEFAULT
                )
            ),
            row.get("image_sha256", []),
        ),
    )

    manifest_by_pp = manifest.set_index("problem_number")
    exp4_items = items[
        items["in_exp4"].astype(str).isin({"True", "true", "1"})
    ].reset_index(drop=True)

    n_score_new = 0
    n_score_cached = 0
    n_gen_new = 0
    n_gen_cached = 0

    n_items = len(exp4_items)
    for i, (_, row) in enumerate(exp4_items.iterrows(), start=1):
        if row.problem_number not in manifest_by_pp.index:
            raise KeyError(
                f"Item {row.problem_number} is in Exp 4 stimuli but "
                "missing from the visual manifest."
            )
        mrow = manifest_by_pp.loc[row.problem_number]

        premises = _premises(row)
        candidates = _conclusions(row)
        letters = get_option_letters(int(row.n_conclusions))

        # --- Regimes 2 + 3 baseline rows (text-only, no image). Pre-
        # registered: the baseline strips both premises AND image.
        baseline_blocks = render_baseline_visual_prompt(candidates)
        baseline_sha: list[str] = []
        for cand_idx, cand_text in enumerate(candidates):
            key = _score_cache_key(baseline_blocks, cand_text, baseline_sha)
            if key in existing_score_keys:
                n_score_cached += 1
                continue
            score = adapter.score_completions(baseline_blocks, [], [cand_text])[0]
            _append_jsonl(
                scores_path,
                _build_score_row(
                    score,
                    row,
                    VARIANT_BASELINE,
                    IMAGE_CONDITION_NONE,
                    cand_idx,
                ),
            )
            existing_score_keys.add(key)
            n_score_new += 1

        # --- Each item is run under both image conditions.
        for image_condition, svg_col in (
            (IMAGE_CONDITION_LOCKED, "locked_image_path"),
            (IMAGE_CONDITION_NONLOCKED, "nonlocked_image_path"),
        ):
            svg_path = resolve_manifest_path(str(mrow[svg_col]))
            png_path = ensure_png(
                svg_path,
                condition=image_condition,
                width_px=image_width,
            )
            image_sha = [sha256_file(png_path)]

            full_blocks = render_full_visual_prompt(premises, candidates)

            # Regime 2 (raw logprob) under this image condition.
            for cand_idx, cand_text in enumerate(candidates):
                key = _score_cache_key(full_blocks, cand_text, image_sha)
                if key in existing_score_keys:
                    n_score_cached += 1
                    continue
                score = adapter.score_completions(
                    full_blocks,
                    [png_path],
                    [cand_text],
                )[0]
                _append_jsonl(
                    scores_path,
                    _build_score_row(
                        score,
                        row,
                        VARIANT_FULL,
                        image_condition,
                        cand_idx,
                    ),
                )
                existing_score_keys.add(key)
                n_score_new += 1

            # Regime 1 (verbalized FC) under this image condition.
            gen_key = _generation_cache_key(
                full_blocks,
                max_new_tokens,
                image_sha,
            )
            if gen_key in existing_gen_keys:
                n_gen_cached += 1
            else:
                gen = adapter.generate(
                    full_blocks,
                    [png_path],
                    max_new_tokens=max_new_tokens,
                )
                allow_fallback = gen.finish_reason != "max_new_tokens"
                parsed_index = parse_letter_choice(
                    gen.generated_text,
                    letters,
                    allow_fallback=allow_fallback,
                )
                parsed_letter = (
                    letters[parsed_index] if parsed_index is not None else None
                )
                _append_jsonl(
                    generations_path,
                    _build_generation_row(
                        gen,
                        row,
                        image_condition,
                        parsed_index,
                        parsed_letter,
                    ),
                )
                existing_gen_keys.add(gen_key)
                n_gen_new += 1

        if i % log_every == 0 or i == n_items:
            print(
                f"  [{i:>3d}/{n_items}] {row.item_id}  "
                f"(scores: +{n_score_new}/{n_score_cached}c  "
                f"gens: +{n_gen_new}/{n_gen_cached}c)",
                flush=True,
            )

    return {
        "n_score_new": n_score_new,
        "n_score_cached": n_score_cached,
        "n_gen_new": n_gen_new,
        "n_gen_cached": n_gen_cached,
    }
