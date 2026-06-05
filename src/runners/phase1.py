"""
src/runners/phase1.py

Phase-1 and Phase-2 runner: iterates over the stimulus set and, for each
item × model combination, runs the three pre-registered scoring regimes:

- Regime 1 (verbalized FC): one greedy generation against the FULL prompt;
  the generated text is parsed by ``src.llm.parse.parse_letter_choice``.
- Regime 2 (raw logprob): K candidate continuations scored against the
  FULL prompt; argmax is the prediction.
- Regime 3 (DC-PMI): K candidate continuations also scored against the
  BASELINE prompt; the DC-PMI score is ``logp_full − logp_baseline``,
  argmax of which is the prediction.

When ``include_cot=True``, the runner additionally runs the Phase 2
Lampinen-style CoT variant per item:

1. Generate a free reasoning trace from the zero-shot-CoT prompt
   (``render_full_cot_prompt``) with the larger CoT budget.
2. Append the trace + ``Answer:\\n`` to build the CoT scoring prompt
   (``render_full_cot_answer_prompt``).
3. Score each candidate option against that scoring prompt — emitting
   one ``scores.jsonl`` row per candidate with ``variant="full_cot"``.
4. Parse the trace itself with ``parse_letter_choice`` for the
   verbalized-FC reading under CoT — emitting one ``generations.jsonl``
   row with ``variant="full_cot"``.

DC-PMI under CoT re-uses the unchanged no-CoT ``baseline`` rows (per
``docs/methodology_decisions.md`` 2026-05-29 Phase 2 entry, decision
(4)) — no new baseline is generated.

Per-item-per-model output is appended to two JSONL files under the model's
output directory:

- ``scores.jsonl``       — one row per (item, variant, candidate);
  carries the full ``CompletionScore`` payload plus item-level provenance.
  ``variant ∈ {full, baseline, full_cot}``.
- ``generations.jsonl``  — one row per (item, variant); carries the
  ``GenerationResult`` payload plus the parsed letter / index.
  ``variant ∈ {full, full_cot}``.

The files are append-only with a hash-based cache-skip: re-running after a
partial failure resumes where the previous run left off, and changing the
prompt text (in ``src/llm/prompts.py``) automatically invalidates the
relevant cache rows.

Per ``docs/methodology_decisions.md``: one pass per (item, model, regime,
variant) — no replicates, since logprob scoring at ``temperature=0`` is
fully deterministic given the weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    LogprobUnavailableError,
    ModelAdapter,
)
from src.llm.parse import parse_letter_choice
from src.llm.prompts import (
    get_option_letters,
    render_baseline_prompt,
    render_full_cot_answer_prompt,
    render_full_cot_prompt,
    render_full_prompt,
)

SCORES_FILENAME = "scores.jsonl"
GENERATIONS_FILENAME = "generations.jsonl"

VARIANT_FULL = "full"
VARIANT_BASELINE = "baseline"
VARIANT_FULL_COT = "full_cot"

# CoT generation budget (per docs/methodology_decisions.md 2026-05-29
# Phase 2 entry, decision (3)). Larger than the no-CoT regime-1 cap
# (256) because the model must complete a reasoning trace AND a final
# commitment before truncation.
COT_MAX_NEW_TOKENS_DEFAULT = 512


def model_slug(model_id: str) -> str:
    """Filesystem-safe slug for a HF-style ``org/model`` identifier."""
    return model_id.replace("/", "--")


def _hash_key(*parts: str) -> str:
    """Stable SHA-256 of NUL-separated parts (avoids accidental collisions)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _score_cache_key(prompt: str, completion: str) -> str:
    return _hash_key(prompt, completion)


def _generation_cache_key(prompt: str, max_new_tokens: int) -> str:
    """
    Cache key for a regime-1 generation row.

    ``max_new_tokens`` is part of the key because changing the generation
    budget materially changes the output (a 64-token cap can truncate a
    CoT mid-sentence, while 256 lets it finish). Cached rows record the
    ``max_new_tokens`` they were generated under in ``sampling_params``;
    on cache lookup, the loader reads that field and rebuilds the key,
    so different budgets coexist as separate cache entries.
    """
    return _hash_key(prompt, str(max_new_tokens))


def _load_existing_keys(
    path: Path,
    key_fn: Callable[[dict[str, Any]], str],
) -> set[str]:
    """Read all rows from a JSONL file and return the set of cache keys."""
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
    """Append one JSON line, creating the parent directory on demand."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_cached_generation_text(
    path: Path,
    prompt: str,
    max_new_tokens: int,
) -> str:
    """
    Return the cached ``generated_text`` for a (prompt, max_new_tokens)
    pair, scanning ``generations.jsonl``.

    Used on resume for the CoT variant: the trace was generated and
    cached in a previous run, and the runner needs to rebuild the CoT
    scoring prompt deterministically without re-calling the adapter.

    Raises ``RuntimeError`` if the row is not found (a contract bug —
    the caller has already confirmed the cache key is present).
    """
    target_key = _generation_cache_key(prompt, max_new_tokens)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_mnt = int(row.get("sampling_params", {}).get("max_new_tokens", 64))
            if _generation_cache_key(row["prompt"], row_mnt) == target_key:
                return row["generated_text"]
    raise RuntimeError(
        f"cache key claimed present but not found in {path} for prompt "
        f"hash {target_key[:12]}..."
    )


def _premises(row: pd.Series) -> list[str]:
    return [row[f"premise_{i}"] for i in range(1, 5)]


def _candidates(row: pd.Series) -> list[str]:
    n = int(row.n_conclusions)
    return [row[f"conclusion_{i}"] for i in range(1, n + 1)]


def _build_score_row(
    score: CompletionScore,
    item_row: pd.Series,
    variant: str,
    candidate_index: int,
) -> dict[str, Any]:
    return {
        "record_type": "score",
        "item_id": item_row.item_id,
        "problem_number": item_row.problem_number,
        "inference_family": item_row.inference_family,
        "validity": item_row.validity,
        "variant": variant,
        "candidate_index": candidate_index,
        "candidate_text": score.completion,
        "prompt": score.prompt,
        "model_id": score.model_id,
        "model_revision": score.model_revision,
        "sequence_logprob": score.sequence_logprob,
        "token_logprobs": score.token_logprobs,
        "n_completion_tokens": score.n_completion_tokens,
        "sampling_params": score.sampling_params,
        "timestamp_utc": score.timestamp_utc.isoformat(),
    }


def _build_generation_row(
    gen: GenerationResult,
    item_row: pd.Series,
    parsed_index: int | None,
    parsed_letter: str | None,
    variant: str = VARIANT_FULL,
) -> dict[str, Any]:
    return {
        "record_type": "generation",
        "item_id": item_row.item_id,
        "problem_number": item_row.problem_number,
        "inference_family": item_row.inference_family,
        "validity": item_row.validity,
        "variant": variant,
        "prompt": gen.prompt,
        "model_id": gen.model_id,
        "model_revision": gen.model_revision,
        "generated_text": gen.generated_text,
        "generated_token_ids": gen.generated_token_ids,
        "token_logprobs": gen.token_logprobs,
        "finish_reason": gen.finish_reason,
        "parsed_letter": parsed_letter,
        "parsed_index": parsed_index,
        "sampling_params": gen.sampling_params,
        # Raw provider response, when the backend supplies one (hosted APIs
        # do; the local HF adapter leaves it None). Persisted so re-analysis
        # never needs to re-call a paid API. See CLAUDE.md §5.5.
        "raw_response": gen.raw_response,
        "timestamp_utc": gen.timestamp_utc.isoformat(),
    }


def run_phase1(
    adapter: ModelAdapter,
    items: pd.DataFrame,
    output_dir: Path,
    max_new_tokens: int = 256,
    log_every: int = 5,
    include_cot: bool = False,
    cot_max_new_tokens: int = COT_MAX_NEW_TOKENS_DEFAULT,
) -> dict[str, int]:
    """
    Run the three Phase-1 regimes for ``adapter`` over ``items``, and
    optionally the Phase-2 ``full_cot`` variant.

    Parameters
    ----------
    adapter : ModelAdapter
        Concrete adapter (e.g. ``HFTransformersAdapter``).
    items : pd.DataFrame
        Stimulus rows. Must carry the columns produced by
        ``src/01_build_stimuli_phase1.py``: ``item_id``,
        ``problem_number``, ``inference_family``, ``validity``,
        ``n_conclusions``, ``premise_1..4``, ``conclusion_1..5``.
    output_dir : Path
        Directory where ``scores.jsonl`` and ``generations.jsonl`` live.
        Created if missing. Append-only.
    max_new_tokens : int, default 256
        Cap for regime-1 (no-CoT) generation. 256 is large enough for
        1.5B-3B instruct models to finish a chain-of-thought enumeration
        of 4-5 options and reach a final commitment; smaller caps risk
        truncating before the commitment phrase. The cache key includes
        ``max_new_tokens`` so different budgets coexist as separate
        cache entries.
    log_every : int, default 5
        Print a one-line progress note every ``log_every`` items.
    include_cot : bool, default False
        When True, additionally run the Phase 2 ``full_cot`` variant per
        item: generate a free reasoning trace from the zero-shot-CoT
        prompt, append it + ``Answer:\\n`` to build the CoT scoring
        prompt, score each candidate against that prompt, and parse the
        trace itself for the verbalized-FC reading under CoT. The
        DC-PMI baseline is the unchanged no-CoT baseline; no
        ``baseline_cot`` variant exists (see ``docs/methodology_decisions.md``
        2026-05-29 Phase 2 entry).
    cot_max_new_tokens : int, default 512
        Cap for the CoT trace generation. Larger than ``max_new_tokens``
        because the model must complete a reasoning trace AND a final
        commitment before truncation. Truncated traces flow through the
        existing ``allow_fallback=False`` parser path.

    Returns
    -------
    dict[str, int]
        ``{"n_score_new", "n_score_cached", "n_gen_new", "n_gen_cached"}``.
        ``full_cot`` rows are counted alongside ``full``/``baseline``
        rows in the same totals — disambiguation is by the ``variant``
        column in the JSONL.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / SCORES_FILENAME
    generations_path = output_dir / GENERATIONS_FILENAME

    existing_score_keys = _load_existing_keys(
        scores_path,
        lambda row: _score_cache_key(row["prompt"], row["candidate_text"]),
    )
    existing_gen_keys = _load_existing_keys(
        generations_path,
        lambda row: _generation_cache_key(
            row["prompt"],
            int(
                row.get("sampling_params", {}).get(
                    "max_new_tokens",
                    # Fallback for any legacy row that pre-dates the
                    # cache-key change. Historically the runner default
                    # was 64; matching that here means legacy rows
                    # under-64 are reused only when the current call
                    # explicitly requests max_new_tokens=64.
                    64,
                )
            ),
        ),
    )

    n_score_new = 0
    n_score_cached = 0
    n_gen_new = 0
    n_gen_cached = 0

    # Some backends (hosted chat APIs, e.g. GeminiAdapter) cannot score an
    # arbitrary supplied completion and raise LogprobUnavailableError from
    # score_completions. For those, we run regime 1 (verbalized FC) only.
    # The flag flips False the first time scoring is attempted and fails,
    # and the regimes 2/3 + CoT-scoring blocks are skipped thereafter.
    scoring_available = True

    n_items = len(items)
    for i, (_, row) in enumerate(items.iterrows(), start=1):
        premises = _premises(row)
        candidates = _candidates(row)
        full_prompt = render_full_prompt(premises, candidates)
        baseline_prompt = render_baseline_prompt(candidates)

        # Regimes 2 + 3: per-candidate logprob scoring under both prompts.
        # Skipped entirely for generate-only backends (see scoring_available).
        if scoring_available:
            try:
                for variant, prompt in (
                    (VARIANT_FULL, full_prompt),
                    (VARIANT_BASELINE, baseline_prompt),
                ):
                    for cand_idx, cand_text in enumerate(candidates):
                        key = _score_cache_key(prompt, cand_text)
                        if key in existing_score_keys:
                            n_score_cached += 1
                            continue
                        score = adapter.score_completions(prompt, [cand_text])[0]
                        _append_jsonl(
                            scores_path,
                            _build_score_row(score, row, variant, cand_idx),
                        )
                        existing_score_keys.add(key)
                        n_score_new += 1
            except LogprobUnavailableError:
                scoring_available = False
                print(
                    "  [info] adapter cannot return logprobs "
                    "(LogprobUnavailableError); skipping regimes 2/3 "
                    "(raw logprob + DC-PMI). Running regime 1 only.",
                    flush=True,
                )

        # Regime 1: generate against the full prompt, then parse.
        letters = get_option_letters(int(row.n_conclusions))
        gen_key = _generation_cache_key(full_prompt, max_new_tokens)
        if gen_key in existing_gen_keys:
            n_gen_cached += 1
        else:
            gen = adapter.generate(full_prompt, max_new_tokens=max_new_tokens)
            # On a max-tokens truncation, refuse the Tier-2 fallback: the
            # parenthesized-letter pattern misfires on the first enumeration
            # label (``(a)`` from ``"Option (a):"``) when the model is still
            # cycling through options and never reaches its commitment.
            # See docs/methodology_decisions.md (2026-05-28 entry).
            allow_fallback = gen.finish_reason != "max_new_tokens"
            parsed_index = parse_letter_choice(
                gen.generated_text,
                letters,
                allow_fallback=allow_fallback,
            )
            parsed_letter = letters[parsed_index] if parsed_index is not None else None
            _append_jsonl(
                generations_path,
                _build_generation_row(
                    gen,
                    row,
                    parsed_index,
                    parsed_letter,
                    variant=VARIANT_FULL,
                ),
            )
            existing_gen_keys.add(gen_key)
            n_gen_new += 1

        # Phase 2: Lampinen-style CoT context extension. Generate a free
        # reasoning trace from the zero-shot-CoT prompt, then score each
        # candidate as a continuation of (CoT prompt + trace + Answer:\n).
        # Pre-registered in docs/methodology_decisions.md (2026-05-29
        # Phase 2 entry). No baseline_cot variant — DC-PMI under CoT
        # reuses the no-CoT baseline rows scored above.
        if include_cot:
            cot_prompt = render_full_cot_prompt(premises, candidates)
            cot_gen_key = _generation_cache_key(cot_prompt, cot_max_new_tokens)
            if cot_gen_key in existing_gen_keys:
                # Replay the cached trace from disk so we can build the
                # scoring prompt deterministically. The cache holds the
                # full trace text; no model call is needed.
                cot_trace = _load_cached_generation_text(
                    generations_path,
                    cot_prompt,
                    cot_max_new_tokens,
                )
                n_gen_cached += 1
            else:
                cot_gen = adapter.generate(
                    cot_prompt,
                    max_new_tokens=cot_max_new_tokens,
                )
                cot_trace = cot_gen.generated_text
                cot_allow_fallback = cot_gen.finish_reason != "max_new_tokens"
                cot_parsed_index = parse_letter_choice(
                    cot_trace,
                    letters,
                    allow_fallback=cot_allow_fallback,
                )
                cot_parsed_letter = (
                    letters[cot_parsed_index] if cot_parsed_index is not None else None
                )
                _append_jsonl(
                    generations_path,
                    _build_generation_row(
                        cot_gen,
                        row,
                        cot_parsed_index,
                        cot_parsed_letter,
                        variant=VARIANT_FULL_COT,
                    ),
                )
                existing_gen_keys.add(cot_gen_key)
                n_gen_new += 1

            # CoT candidate scoring (regimes 2/3 under CoT) — skipped for
            # generate-only backends. The CoT trace generation + parse above
            # is regime-1 and always runs.
            if scoring_available:
                cot_scoring_prompt = render_full_cot_answer_prompt(
                    premises,
                    candidates,
                    cot_trace,
                )
                for cand_idx, cand_text in enumerate(candidates):
                    key = _score_cache_key(cot_scoring_prompt, cand_text)
                    if key in existing_score_keys:
                        n_score_cached += 1
                        continue
                    score = adapter.score_completions(
                        cot_scoring_prompt,
                        [cand_text],
                    )[0]
                    _append_jsonl(
                        scores_path,
                        _build_score_row(
                            score,
                            row,
                            VARIANT_FULL_COT,
                            cand_idx,
                        ),
                    )
                    existing_score_keys.add(key)
                    n_score_new += 1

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
