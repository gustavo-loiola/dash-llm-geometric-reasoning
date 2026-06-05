"""
tests/test_runner.py

Unit tests for ``src.runners.phase1.run_phase1`` using a deterministic
mock adapter. The mock returns ``CompletionScore`` and ``GenerationResult``
objects without loading any model, so these tests run in the normal
pytest loop (no HF Hub access, no model weights).

Covered:

- First run: writes the expected number of score and generation rows.
- Re-run: skips everything via the hash-based cache; no extra adapter calls.
- Row schema: scores.jsonl and generations.jsonl have the expected fields.
- Cache invalidation: tampering with the prompt in a cached row forces a
  fresh computation on the next run (prompt-change protection).
- Variant balance: per item, every candidate is scored under both the
  ``full`` and ``baseline`` variants.
- Family awareness: 5-option and 4-option items both round-trip.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    LogprobUnavailableError,
    ModelAdapter,
)
from src.runners.phase1 import model_slug, run_phase1

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


class _DeterministicAdapter(ModelAdapter):
    """
    Mock adapter that returns deterministic logprobs and a fixed
    generation, and tallies its own call counts so cache-skip can be
    asserted at the adapter level too.
    """

    model_id = "test/mock"
    model_revision = "rev0"

    def __init__(self) -> None:
        self.n_score_calls = 0
        self.n_generate_calls = 0

    def score_completions(
        self, prompt: str, completions: list[str]
    ) -> list[CompletionScore]:
        self.n_score_calls += 1
        results: list[CompletionScore] = []
        for completion in completions:
            # Deterministic, prompt+completion-dependent logprob.
            logp = -(len(prompt) + len(completion)) / 100.0
            results.append(
                CompletionScore(
                    prompt=prompt,
                    completion=completion,
                    sequence_logprob=logp,
                    token_logprobs=[logp],
                    n_completion_tokens=1,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    timestamp_utc=_TS,
                )
            )
        return results

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        self.n_generate_calls += 1
        return GenerationResult(
            prompt=prompt,
            generated_text="(c)",
            finish_reason="eos_token",
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=_TS,
            # Mirror what the real HFTransformersAdapter records: the
            # cache key reads max_new_tokens from this field on reload.
            sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0},
        )


def _row(
    item_id: str,
    family: str,
    n_conclusions: int,
    correct_index: int,
) -> dict[str, object]:
    base = {
        "item_id": item_id,
        "problem_number": f"PPCC_{item_id.split('_')[-1].lstrip('0') or '0'}",
        "validity": "invalid",
        "inference_family": family,
        "n_conclusions": n_conclusions,
        "premise_1": "point A is inside circle α",
        "premise_2": "point A is inside circle β",
        "premise_3": "point B is inside circle α",
        "premise_4": (
            "point B is inside circle β"
            if family == "circle_conclusion"
            else "circle β is inside circle α"
        ),
        "correct_answer_index": correct_index,
    }
    if family == "circle_conclusion":
        base.update(
            {
                "conclusion_1": "circle α is inside circle β",
                "conclusion_2": "circle β is inside circle α",
                "conclusion_3": "circle α intersects circle β",
                "conclusion_4": "circle α is outside circle β",
                "conclusion_5": (
                    "None of the above is necessarily the case in this situation"
                ),
            }
        )
    else:
        base.update(
            {
                "conclusion_1": "point B is inside circle β",
                "conclusion_2": "point B is on circle β",
                "conclusion_3": "point B is outside circle β",
                "conclusion_4": (
                    "None of the above is necessarily the case in this situation"
                ),
                "conclusion_5": "",
            }
        )
    return base


@pytest.fixture
def items_two_families() -> pd.DataFrame:
    """One circle-conclusion (5 options) + one point-conclusion (4 options)."""
    return pd.DataFrame(
        [
            _row("inv_001", "circle_conclusion", 5, correct_index=4),
            _row("inv_019", "point_conclusion", 4, correct_index=3),
        ]
    )


# ----- core invariants -----


def test_model_slug_replaces_slash() -> None:
    assert model_slug("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen--Qwen2.5-1.5B-Instruct"


def test_first_run_writes_expected_row_counts(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """
    Fresh run, two items (5 + 4 options). Scores: 2 variants × (5 + 4)
    candidates = 18 rows. Generations: 1 per item = 2 rows.
    """
    adapter = _DeterministicAdapter()
    summary = run_phase1(adapter, items_two_families, tmp_path)

    assert summary == {
        "n_score_new": 18,
        "n_score_cached": 0,
        "n_gen_new": 2,
        "n_gen_cached": 0,
    }

    scores_path = tmp_path / "scores.jsonl"
    gens_path = tmp_path / "generations.jsonl"
    assert scores_path.exists() and gens_path.exists()
    assert sum(1 for _ in scores_path.open(encoding="utf-8")) == 18
    assert sum(1 for _ in gens_path.open(encoding="utf-8")) == 2


def test_rerun_is_idempotent(tmp_path: Path, items_two_families: pd.DataFrame) -> None:
    """Re-running the same items hits the cache exclusively; the adapter
    sees zero calls on the second run."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)

    adapter2 = _DeterministicAdapter()
    summary = run_phase1(adapter2, items_two_families, tmp_path)

    assert summary == {
        "n_score_new": 0,
        "n_score_cached": 18,
        "n_gen_new": 0,
        "n_gen_cached": 2,
    }
    assert adapter2.n_score_calls == 0
    assert adapter2.n_generate_calls == 0


# ----- schemas -----


_SCORE_FIELDS = {
    "record_type",
    "item_id",
    "problem_number",
    "inference_family",
    "validity",
    "variant",
    "candidate_index",
    "candidate_text",
    "prompt",
    "model_id",
    "model_revision",
    "sequence_logprob",
    "token_logprobs",
    "n_completion_tokens",
    "sampling_params",
    "timestamp_utc",
}

_GEN_FIELDS = {
    "record_type",
    "item_id",
    "problem_number",
    "inference_family",
    "validity",
    "variant",
    "prompt",
    "model_id",
    "model_revision",
    "generated_text",
    "generated_token_ids",
    "token_logprobs",
    "finish_reason",
    "parsed_letter",
    "parsed_index",
    "sampling_params",
    "raw_response",
    "timestamp_utc",
}


def test_score_row_schema(tmp_path: Path, items_two_families: pd.DataFrame) -> None:
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)
    with (tmp_path / "scores.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert set(row.keys()) == _SCORE_FIELDS
            assert row["record_type"] == "score"
            assert row["variant"] in {"full", "baseline"}


def test_generation_row_schema(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)
    with (tmp_path / "generations.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert set(row.keys()) == _GEN_FIELDS
            assert row["record_type"] == "generation"
            # Mock generates "(c)" → parsed at index 2 for 5-option,
            # also 2 for 4-option (both have "c" in allowed letters).
            assert row["parsed_letter"] == "c"
            assert row["parsed_index"] == 2


# ----- variant + candidate balance -----


def test_every_candidate_scored_under_both_variants(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)
    rows = [
        json.loads(line) for line in (tmp_path / "scores.jsonl").open(encoding="utf-8")
    ]
    # Per item, per variant, expect exactly n_conclusions distinct
    # candidate_indices.
    by_item_variant: dict[tuple[str, str], set[int]] = {}
    for r in rows:
        key = (r["item_id"], r["variant"])
        by_item_variant.setdefault(key, set()).add(r["candidate_index"])

    assert by_item_variant[("inv_001", "full")] == {0, 1, 2, 3, 4}
    assert by_item_variant[("inv_001", "baseline")] == {0, 1, 2, 3, 4}
    assert by_item_variant[("inv_019", "full")] == {0, 1, 2, 3}
    assert by_item_variant[("inv_019", "baseline")] == {0, 1, 2, 3}


def test_full_and_baseline_prompts_differ(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Sanity: the full and baseline prompts produce different logprobs
    (since the deterministic mock includes prompt length in the score)."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)
    rows = [
        json.loads(line) for line in (tmp_path / "scores.jsonl").open(encoding="utf-8")
    ]
    pairs: dict[tuple[str, int], dict[str, float]] = {}
    for r in rows:
        key = (r["item_id"], r["candidate_index"])
        pairs.setdefault(key, {})[r["variant"]] = r["sequence_logprob"]
    for key, scores in pairs.items():
        assert scores["full"] != scores["baseline"], key


# ----- cache invalidation -----


def test_prompt_tampering_invalidates_score_cache(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """If a cached score row's prompt is mutated, the cache key changes
    and the next run recomputes the row. This is the property that makes
    'change prompts.py without thinking' safe."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)

    scores_path = tmp_path / "scores.jsonl"
    lines = scores_path.read_text(encoding="utf-8").splitlines()
    mangled: list[str] = []
    for line in lines:
        row = json.loads(line)
        row["prompt"] = row["prompt"] + " /*tamper*/"
        mangled.append(json.dumps(row, ensure_ascii=False))
    scores_path.write_text("\n".join(mangled) + "\n", encoding="utf-8")

    adapter2 = _DeterministicAdapter()
    summary = run_phase1(adapter2, items_two_families, tmp_path)
    assert summary["n_score_new"] == 18  # all 18 recomputed under new prompt key
    # generations.jsonl was not touched, so its cache still hits.
    assert summary["n_gen_new"] == 0
    assert summary["n_gen_cached"] == 2


class _TruncatedEnumerationAdapter(_DeterministicAdapter):
    """Emits a CoT that mentions ``(a)`` but is cut off at max tokens."""

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        self.n_generate_calls += 1
        return GenerationResult(
            prompt=prompt,
            generated_text=(
                "Let's analyze each option.\n"
                "1. **Option (a): Circle α is inside circle β.** "
                "We need to check whether this is necessarily true given the"
            ),
            finish_reason="max_new_tokens",
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=_TS,
            sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0},
        )


class _CommittedEnumerationAdapter(_DeterministicAdapter):
    """Emits a CoT that enumerates and *commits* — finish_reason='eos_token'."""

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        self.n_generate_calls += 1
        return GenerationResult(
            prompt=prompt,
            generated_text=(
                "Option (a): possible. Option (b): impossible. "
                "Therefore, the answer is (a)."
            ),
            finish_reason="eos_token",
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=_TS,
            sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0},
        )


def test_truncated_enumeration_refuses_tier2(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """When generation hits max_new_tokens, the parser must not pick (a)
    from an enumeration label. parsed_index should be None for both items.
    This is the regression test for the 2026-05-28 false-positive fix."""
    run_phase1(_TruncatedEnumerationAdapter(), items_two_families, tmp_path)
    gens_path = tmp_path / "generations.jsonl"
    rows = [json.loads(line) for line in gens_path.open(encoding="utf-8")]
    assert len(rows) == 2
    for row in rows:
        assert row["finish_reason"] == "max_new_tokens"
        assert row["parsed_index"] is None
        assert row["parsed_letter"] is None


def test_committed_enumeration_keeps_tier1(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """An enumeration that ends with a Tier-1 commitment still parses,
    even when its text also contains an enumeration ``(a)`` label."""
    run_phase1(_CommittedEnumerationAdapter(), items_two_families, tmp_path)
    gens_path = tmp_path / "generations.jsonl"
    rows = [json.loads(line) for line in gens_path.open(encoding="utf-8")]
    assert len(rows) == 2
    for row in rows:
        assert row["finish_reason"] == "eos_token"
        assert row["parsed_index"] == 0
        assert row["parsed_letter"] == "a"


def test_changing_max_new_tokens_invalidates_gen_cache_only(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Re-running with a different ``max_new_tokens`` recomputes all
    generations (different cache entries per budget) but reuses every
    cached score row (scores are independent of the generation budget).
    Locks in the cache-key design from the parse-failure fix."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path, max_new_tokens=64)
    adapter2 = _DeterministicAdapter()
    summary = run_phase1(adapter2, items_two_families, tmp_path, max_new_tokens=256)

    assert summary["n_gen_new"] == 2  # recomputed under the new budget
    assert summary["n_gen_cached"] == 0
    assert summary["n_score_new"] == 0  # scores unchanged
    assert summary["n_score_cached"] == 18
    assert adapter2.n_generate_calls == 2
    assert adapter2.n_score_calls == 0


def test_generation_prompt_tampering_invalidates_gen_cache(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)

    gens_path = tmp_path / "generations.jsonl"
    lines = gens_path.read_text(encoding="utf-8").splitlines()
    mangled: list[str] = []
    for line in lines:
        row = json.loads(line)
        row["prompt"] = row["prompt"] + " /*tamper*/"
        mangled.append(json.dumps(row, ensure_ascii=False))
    gens_path.write_text("\n".join(mangled) + "\n", encoding="utf-8")

    adapter2 = _DeterministicAdapter()
    summary = run_phase1(adapter2, items_two_families, tmp_path)
    assert summary["n_gen_new"] == 2
    # scores.jsonl wasn't touched.
    assert summary["n_score_new"] == 0


# ----- Phase 2 CoT path -----


def test_no_cot_path_emits_no_full_cot_rows(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Default ``include_cot=False`` must not create any full_cot
    variant rows — regression guard so Phase 1 stays untouched."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)

    score_variants = {
        json.loads(line)["variant"]
        for line in (tmp_path / "scores.jsonl").open(encoding="utf-8")
    }
    gen_variants = {
        json.loads(line)["variant"]
        for line in (tmp_path / "generations.jsonl").open(encoding="utf-8")
    }
    assert score_variants == {"full", "baseline"}
    assert gen_variants == {"full"}


def test_include_cot_emits_full_cot_variant(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """With ``include_cot=True`` and 2 items (5 + 4 options) we expect:

    - 2× no-CoT generations (variant=full)
    - 2× CoT generations (variant=full_cot)
    - per item: 2 no-CoT score variants × n_options + 1 CoT scoring × n_options.

    Total scores: (5+5+5) + (4+4+4) = 27.
    Total generations: 4.
    """
    adapter = _DeterministicAdapter()
    summary = run_phase1(
        adapter,
        items_two_families,
        tmp_path,
        include_cot=True,
    )

    assert summary == {
        "n_score_new": 27,
        "n_score_cached": 0,
        "n_gen_new": 4,
        "n_gen_cached": 0,
    }

    score_variants = [
        json.loads(line)["variant"]
        for line in (tmp_path / "scores.jsonl").open(encoding="utf-8")
    ]
    gen_variants = [
        json.loads(line)["variant"]
        for line in (tmp_path / "generations.jsonl").open(encoding="utf-8")
    ]
    # 18 no-CoT score rows (as before) + 9 CoT score rows (5+4).
    assert score_variants.count("full") == 9
    assert score_variants.count("baseline") == 9
    assert score_variants.count("full_cot") == 9
    # 2 no-CoT generation rows + 2 CoT generation rows.
    assert gen_variants.count("full") == 2
    assert gen_variants.count("full_cot") == 2


def test_cot_prompt_differs_from_no_cot_prompt(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Sanity: the CoT-variant scoring prompt embeds the CoT cue and the
    trace, so it is strictly longer than the no-CoT full prompt and
    contains the cue substring."""
    run_phase1(
        _DeterministicAdapter(),
        items_two_families,
        tmp_path,
        include_cot=True,
    )
    rows_by_item_variant: dict[tuple[str, str], str] = {}
    for line in (tmp_path / "scores.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        rows_by_item_variant.setdefault((row["item_id"], row["variant"]), row["prompt"])

    for item_id in ("inv_001", "inv_019"):
        full_prompt = rows_by_item_variant[(item_id, "full")]
        cot_prompt = rows_by_item_variant[(item_id, "full_cot")]
        assert cot_prompt != full_prompt
        assert "explain your reasoning" in cot_prompt
        assert cot_prompt.endswith("Answer:\n")
        # The mock adapter generates "(c)"; that string must show up in
        # the CoT scoring prompt (the trace got appended).
        assert "(c)" in cot_prompt


def test_include_cot_does_not_create_baseline_cot_variant(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Pre-registered (decision 4): no ``baseline_cot`` variant —
    DC-PMI under CoT reuses the no-CoT baseline rows."""
    run_phase1(
        _DeterministicAdapter(),
        items_two_families,
        tmp_path,
        include_cot=True,
    )
    score_variants = {
        json.loads(line)["variant"]
        for line in (tmp_path / "scores.jsonl").open(encoding="utf-8")
    }
    assert "baseline_cot" not in score_variants
    assert score_variants == {"full", "baseline", "full_cot"}


def test_include_cot_rerun_is_idempotent(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """Second run with ``include_cot=True`` must hit the cache for both
    the no-CoT and CoT paths — no extra adapter calls."""
    run_phase1(
        _DeterministicAdapter(),
        items_two_families,
        tmp_path,
        include_cot=True,
    )
    adapter2 = _DeterministicAdapter()
    summary = run_phase1(
        adapter2,
        items_two_families,
        tmp_path,
        include_cot=True,
    )

    assert summary == {
        "n_score_new": 0,
        "n_score_cached": 27,
        "n_gen_new": 0,
        "n_gen_cached": 4,
    }
    assert adapter2.n_score_calls == 0
    assert adapter2.n_generate_calls == 0


def test_cot_added_on_top_of_existing_no_cot_run(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """The realistic workflow: Phase 1 runs first (no CoT), then a
    second pass adds CoT. The second pass must not re-run any no-CoT
    work; it only emits the new CoT rows."""
    run_phase1(_DeterministicAdapter(), items_two_families, tmp_path)
    adapter2 = _DeterministicAdapter()
    summary = run_phase1(
        adapter2,
        items_two_families,
        tmp_path,
        include_cot=True,
    )

    # No-CoT side: 18 score rows + 2 gen rows already cached.
    # CoT side: 9 new score rows + 2 new gen rows.
    assert summary == {
        "n_score_new": 9,
        "n_score_cached": 18,
        "n_gen_new": 2,
        "n_gen_cached": 2,
    }
    assert adapter2.n_generate_calls == 2  # only the CoT generations


# ----- generate-only backends (hosted APIs, e.g. GeminiAdapter) -----


class _GenerateOnlyAdapter(_DeterministicAdapter):
    """Mimics a hosted chat API: generates, but cannot score arbitrary
    completions (raises LogprobUnavailableError, as GeminiAdapter does)."""

    def score_completions(
        self, prompt: str, completions: list[str]
    ) -> list[CompletionScore]:
        self.n_score_calls += 1
        raise LogprobUnavailableError("this backend has no logprobs")


def test_generate_only_adapter_runs_regime1_only(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """A backend that raises LogprobUnavailableError must not crash the
    runner: regimes 2/3 are skipped, regime 1 still produces one
    generation per item, and no score rows are written."""
    adapter = _GenerateOnlyAdapter()
    summary = run_phase1(adapter, items_two_families, tmp_path)

    assert summary["n_score_new"] == 0
    assert summary["n_score_cached"] == 0
    assert summary["n_gen_new"] == 2

    # Scoring is attempted exactly once, then skipped for all later items.
    assert adapter.n_score_calls == 1
    assert adapter.n_generate_calls == 2

    # No scores file (nothing was ever written); generations are present.
    assert not (tmp_path / "scores.jsonl").exists()
    gens = [
        json.loads(line)
        for line in (tmp_path / "generations.jsonl").open(encoding="utf-8")
    ]
    assert len(gens) == 2
    assert {g["variant"] for g in gens} == {"full"}


def test_generate_only_adapter_with_cot_skips_cot_scoring(
    tmp_path: Path, items_two_families: pd.DataFrame
) -> None:
    """With include_cot=True, a generate-only backend still produces the
    no-CoT and CoT *generations* (regime 1) but no CoT *scores*."""
    adapter = _GenerateOnlyAdapter()
    summary = run_phase1(
        adapter,
        items_two_families,
        tmp_path,
        include_cot=True,
    )

    assert summary["n_score_new"] == 0
    assert summary["n_gen_new"] == 4  # 2 full + 2 full_cot

    gen_variants = [
        json.loads(line)["variant"]
        for line in (tmp_path / "generations.jsonl").open(encoding="utf-8")
    ]
    assert gen_variants.count("full") == 2
    assert gen_variants.count("full_cot") == 2
    assert not (tmp_path / "scores.jsonl").exists()
