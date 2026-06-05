"""
tests/test_phase2b_visual_runner.py

Unit tests for ``src.runners.phase2b_visual.run_phase2b_visual`` using
a deterministic ``MockVisionAdapter``. The mock returns
``VisionCompletionScore`` / ``VisionGenerationResult`` objects without
loading any model.

Covered:

- First run writes the expected number of score + generation rows per
  the 2×3 design (locked/nonlocked × full+baseline+gen).
- Re-run is a complete cache hit — adapter is never called.
- Baseline rows carry ``image_condition == "none"`` and empty
  ``image_paths``.
- Full rows carry ``image_condition ∈ {locked, nonlocked}`` and the
  exact image path the runner converted.
- Swapping the PNG bytes invalidates the cached rows (image-hash in
  cache key).
- Generations carry parsed letter / index when the trace contains one.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.llm.vision_adapter import (
    ContentBlock,
    VisionCompletionScore,
    VisionGenerationResult,
    VisionModelAdapter,
)
from src.runners.phase2b_visual import (
    GENERATIONS_FILENAME,
    IMAGE_CONDITION_LOCKED,
    IMAGE_CONDITION_NONE,
    IMAGE_CONDITION_NONLOCKED,
    SCORES_FILENAME,
    VARIANT_BASELINE,
    VARIANT_FULL,
    run_phase2b_visual,
)

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


class _MockVisionAdapter(VisionModelAdapter):
    """
    Deterministic mock: logprob is ``-(len(text) + len(completion))/100``,
    generation is the constant string ``"The answer is (a)."``.

    Tallies call counts on each method so cache-skip behavior can be
    asserted independently of the JSONL file scan.
    """

    model_id = "test/mock-vision"
    model_revision = "rev0"

    def __init__(self) -> None:
        self.n_score_calls = 0
        self.n_generate_calls = 0

    def _image_sha(self, images: list[Path]) -> list[str]:
        from src.llm.vision_adapter import sha256_file

        return [sha256_file(p) for p in images]

    def score_completions(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        completions: list[str],
    ) -> list[VisionCompletionScore]:
        self.n_score_calls += 1
        text_len = sum(len(b.text or "") for b in prompt_blocks)
        shas = self._image_sha(images)
        results: list[VisionCompletionScore] = []
        for c in completions:
            logp = -(text_len + len(c)) / 100.0
            results.append(
                VisionCompletionScore(
                    prompt_blocks=prompt_blocks,
                    completion=c,
                    sequence_logprob=logp,
                    token_logprobs=[logp],
                    n_completion_tokens=1,
                    image_paths=[str(p) for p in images],
                    image_sha256=shas,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    timestamp_utc=_TS,
                )
            )
        return results

    def generate(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> VisionGenerationResult:
        self.n_generate_calls += 1
        shas = self._image_sha(images)
        return VisionGenerationResult(
            prompt_blocks=prompt_blocks,
            generated_text="The answer is (a).",
            generated_token_ids=[1, 2, 3],
            token_logprobs=[-0.1, -0.2, -0.3],
            finish_reason="eos_token",
            image_paths=[str(p) for p in images],
            image_sha256=shas,
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=_TS,
            sampling_params={"max_new_tokens": max_new_tokens},
        )


def _write_png(path: Path, color: tuple[int, int, int] = (255, 255, 255)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")


def _make_stimuli_and_manifest(
    tmp_path: Path,
    n_items: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Two synthetic 5-option items (PPCC_T1, PPCC_T2) plus a manifest
    pointing at PNG fixtures (so the SVG-conversion branch is skipped
    via the .png passthrough in ``ensure_png``).
    """
    rows: list[dict] = []
    manifest_rows: list[dict] = []
    for idx in range(n_items):
        pp = f"PPCC_T{idx + 1}"
        item_id = f"inv_T{idx + 1}"
        locked_png = tmp_path / "img_locked" / f"{pp}.png"
        nonlocked_png = tmp_path / "img_nonlocked" / f"{pp}.png"
        # Distinct color per item so each PNG has a distinct SHA and
        # the cache key is per-item, not shared.
        _write_png(locked_png, color=(255, idx * 10, 0))
        _write_png(nonlocked_png, color=(0, idx * 10, 255))
        rows.append(
            {
                "item_id": item_id,
                "problem_number": pp,
                "in_exp4": True,
                "validity": "invalid",
                "n_conclusions": 5,
                # Distinct premise text per item so the prompt blocks
                # also differ — guards against false cache hits.
                "premise_1": f"point A is inside circle alpha (item {idx})",
                "premise_2": "point A is inside circle beta",
                "premise_3": "point B is inside circle alpha",
                "premise_4": "point B is inside circle beta",
                "conclusion_1": "circle alpha is inside circle beta",
                "conclusion_2": "circle beta is inside circle alpha",
                "conclusion_3": "circle alpha intersects circle beta",
                "conclusion_4": "circle alpha is outside circle beta",
                "conclusion_5": "none of the above",
                "is_locking": "True",
            }
        )
        manifest_rows.append(
            {
                "problem_number": pp,
                "locked_image_path": str(locked_png),
                "nonlocked_image_path": str(nonlocked_png),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(manifest_rows)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----- first-run row counts -----


def test_first_run_writes_expected_counts(tmp_path: Path) -> None:
    """For 2 items × 5 candidates:

    - **Baseline scores: 5 total, not 10.** All circle-conclusion items
      share the same 5 conclusion strings, so the DC-PMI baseline
      prompt (premises-stripped) is byte-identical across items and
      the cache correctly deduplicates them — a free win at real scale.
    - Full scores: 2 conditions × 2 items × 5 = 20.
    - Generations: 2 conditions × 2 items = 4.
    """
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=2)
    # Use ABS path stored as-is — resolve_manifest_path will treat it
    # as a relative-from-ROOT string and pass it on; since we built
    # the PNG inside tmp_path that's outside ROOT, we use the
    # !ABS: prefix to keep the round-trip honest.
    manifest = manifest.assign(
        locked_image_path=manifest.locked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
        nonlocked_image_path=manifest.nonlocked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
    )
    adapter = _MockVisionAdapter()
    out = run_phase2b_visual(
        adapter,
        items,
        manifest,
        output_dir=tmp_path / "out",
    )
    assert out["n_score_new"] == 5 + 20
    assert out["n_score_cached"] == 5  # item-2 baseline rows shared with item-1
    assert out["n_gen_new"] == 4
    assert out["n_gen_cached"] == 0


def test_rerun_is_full_cache_hit(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=2)
    manifest = manifest.assign(
        locked_image_path=manifest.locked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
        nonlocked_image_path=manifest.nonlocked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
    )
    adapter1 = _MockVisionAdapter()
    out_dir = tmp_path / "out"
    run_phase2b_visual(adapter1, items, manifest, output_dir=out_dir)
    n_calls_first = adapter1.n_score_calls + adapter1.n_generate_calls

    adapter2 = _MockVisionAdapter()
    out2 = run_phase2b_visual(adapter2, items, manifest, output_dir=out_dir)
    assert out2["n_score_new"] == 0
    assert out2["n_gen_new"] == 0
    # Cache counters are per-iteration, not per-unique-entry. Per item:
    # 5 baseline + 2 conditions × 5 full = 15; ×2 items = 30.
    assert out2["n_score_cached"] == 30
    assert out2["n_gen_cached"] == 4
    assert adapter2.n_score_calls == 0
    assert adapter2.n_generate_calls == 0
    assert n_calls_first > 0


# ----- schema correctness -----


def test_baseline_rows_have_no_image(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=1)
    manifest = manifest.assign(
        locked_image_path=manifest.locked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
        nonlocked_image_path=manifest.nonlocked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
    )
    out_dir = tmp_path / "out"
    run_phase2b_visual(_MockVisionAdapter(), items, manifest, output_dir=out_dir)
    scores = _read_jsonl(out_dir / SCORES_FILENAME)
    baselines = [r for r in scores if r["variant"] == VARIANT_BASELINE]
    assert len(baselines) == 5
    for r in baselines:
        assert r["image_condition"] == IMAGE_CONDITION_NONE
        assert r["image_paths"] == []
        assert r["image_sha256"] == []


def test_full_rows_carry_both_conditions(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=1)
    manifest = manifest.assign(
        locked_image_path=manifest.locked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
        nonlocked_image_path=manifest.nonlocked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
    )
    out_dir = tmp_path / "out"
    run_phase2b_visual(_MockVisionAdapter(), items, manifest, output_dir=out_dir)
    scores = _read_jsonl(out_dir / SCORES_FILENAME)
    full = [r for r in scores if r["variant"] == VARIANT_FULL]
    conds = {r["image_condition"] for r in full}
    assert conds == {IMAGE_CONDITION_LOCKED, IMAGE_CONDITION_NONLOCKED}
    for r in full:
        assert len(r["image_paths"]) == 1
        assert len(r["image_sha256"]) == 1
        assert r["image_sha256"][0]  # non-empty
    # Locked and non-locked PNGs differ in pixel color, so their SHAs differ.
    locked_shas = {
        tuple(r["image_sha256"])
        for r in full
        if r["image_condition"] == IMAGE_CONDITION_LOCKED
    }
    nonlocked_shas = {
        tuple(r["image_sha256"])
        for r in full
        if r["image_condition"] == IMAGE_CONDITION_NONLOCKED
    }
    assert locked_shas.isdisjoint(nonlocked_shas)


def test_generation_rows_parse_letter(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=1)
    manifest = manifest.assign(
        locked_image_path=manifest.locked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
        nonlocked_image_path=manifest.nonlocked_image_path.map(
            lambda p: "!ABS:" + Path(p).as_posix()
        ),
    )
    out_dir = tmp_path / "out"
    run_phase2b_visual(_MockVisionAdapter(), items, manifest, output_dir=out_dir)
    gens = _read_jsonl(out_dir / GENERATIONS_FILENAME)
    assert len(gens) == 2  # one per condition
    for r in gens:
        assert r["parsed_letter"] == "a"
        assert r["parsed_index"] == 0


# ----- image-hash cache invalidation -----


def test_swapping_png_invalidates_cache(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=1)
    locked_path = Path(manifest.iloc[0]["locked_image_path"])
    nonlocked_path = Path(manifest.iloc[0]["nonlocked_image_path"])
    manifest = manifest.assign(
        locked_image_path="!ABS:" + locked_path.as_posix(),
        nonlocked_image_path="!ABS:" + nonlocked_path.as_posix(),
    )
    out_dir = tmp_path / "out"

    run_phase2b_visual(_MockVisionAdapter(), items, manifest, output_dir=out_dir)

    # Tamper with the locked PNG bytes — same path, different content.
    _write_png(locked_path, color=(0, 255, 0))

    adapter2 = _MockVisionAdapter()
    out = run_phase2b_visual(adapter2, items, manifest, output_dir=out_dir)
    # The locked rows (1 generation + 5 scores under FULL) must be
    # recomputed; the nonlocked + baseline rows stay cached.
    assert out["n_gen_new"] == 1
    assert out["n_gen_cached"] == 1
    assert out["n_score_new"] == 5  # locked-full × 5 candidates
    assert out["n_score_cached"] == 5 + 5  # baseline × 5 + nonlocked-full × 5


# ----- key contract -----


def test_missing_manifest_entry_raises(tmp_path: Path) -> None:
    items, manifest = _make_stimuli_and_manifest(tmp_path, n_items=1)
    # Manifest has PPCC_T1 only; stimulus references PPCC_MISSING.
    items.loc[0, "problem_number"] = "PPCC_MISSING"
    with pytest.raises(KeyError, match="PPCC_MISSING"):
        run_phase2b_visual(
            _MockVisionAdapter(),
            items,
            manifest,
            output_dir=tmp_path / "out",
        )
