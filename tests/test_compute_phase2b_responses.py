"""
tests/test_compute_phase2b_responses.py

Tests for ``src.13_compute_phase2b_visual_responses``: the Phase-2b
JSONL → CSV aggregator.

Covered:

- ``discover_model_dirs`` finds ``<slug>/exp4_visual/`` directories
  and ignores top-level Phase-1 ``scores.jsonl`` files.
- The aggregator emits one row per (item, regime, image_condition).
- DC-PMI = full_logprob - baseline_logprob (verified arithmetically).
- Raw-logprob argmax respects the candidate count per item.
- Verbalized-FC row picks up the parsed_index from the generations
  file and produces NaN when the parser couldn't commit.
- Items without complete scoring (fewer rows than n_conclusions) are
  dropped from logprob-based regimes.
- correct_bool is True/False/None matching predicted_index vs
  correct_answer_index.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "13_compute_phase2b_visual_responses.py"
)
_SPEC = importlib.util.spec_from_file_location("phase2b_aggr", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
agg = importlib.util.module_from_spec(_SPEC)
sys.modules["phase2b_aggr"] = agg
_SPEC.loader.exec_module(agg)

discover_model_dirs = agg.discover_model_dirs
compute_responses_for_model = agg.compute_responses_for_model


_CANDIDATES = [
    "circle alpha is inside circle beta",
    "circle beta is inside circle alpha",
    "circle alpha intersects circle beta",
    "circle alpha is outside circle beta",
    "none of the above",
]


def _stim_row(
    item_id: str,
    *,
    validity: str = "invalid",
    is_locking: str = "True",
    correct_idx: int = 4,
    locked_cfg_idx: str = "2",
) -> dict:
    return {
        "item_id": item_id,
        "problem_number": item_id.replace("inv_", "PPCC_T"),
        "validity": validity,
        "is_locking": is_locking,
        "paper_number": "1",
        "locked_config_index": locked_cfg_idx,
        "n_conclusions": 5,
        "correct_answer_index": correct_idx,
        "inference_family": "circle_conclusion",
    }


def _score_row(
    item_id: str,
    candidate_index: int,
    sequence_logprob: float,
    *,
    variant: str = "full",
    image_condition: str = "locked",
) -> dict:
    return {
        "record_type": "score",
        "item_id": item_id,
        "problem_number": item_id.replace("inv_", "PPCC_T"),
        "validity": "invalid",
        "is_locking": "True",
        "variant": variant,
        "image_condition": image_condition,
        "candidate_index": candidate_index,
        "candidate_text": _CANDIDATES[candidate_index],
        "prompt_blocks": [{"type": "text", "text": "p", "image_index": None}],
        "image_paths": ["/some/path.png"] if image_condition != "none" else [],
        "image_sha256": ["deadbeef"] if image_condition != "none" else [],
        "model_id": "test/mock-vision",
        "model_revision": "rev0",
        "sequence_logprob": sequence_logprob,
        "token_logprobs": [sequence_logprob],
        "n_completion_tokens": 1,
        "sampling_params": {},
        "timestamp_utc": "2026-05-31T00:00:00+00:00",
    }


def _gen_row(
    item_id: str, parsed_index: int | None, *, image_condition: str = "locked"
) -> dict:
    return {
        "record_type": "generation",
        "item_id": item_id,
        "problem_number": item_id.replace("inv_", "PPCC_T"),
        "validity": "invalid",
        "is_locking": "True",
        "variant": "full",
        "image_condition": image_condition,
        "prompt_blocks": [{"type": "text", "text": "p", "image_index": None}],
        "image_paths": ["/some/path.png"],
        "image_sha256": ["deadbeef"],
        "model_id": "test/mock-vision",
        "model_revision": "rev0",
        "generated_text": (
            f"({chr(ord('a') + parsed_index)})" if parsed_index is not None else "??"
        ),
        "generated_token_ids": [1],
        "token_logprobs": [-0.1],
        "finish_reason": "eos_token",
        "parsed_letter": (
            chr(ord("a") + parsed_index) if parsed_index is not None else None
        ),
        "parsed_index": parsed_index,
        "sampling_params": {"max_new_tokens": 64},
        "timestamp_utc": "2026-05-31T00:00:00+00:00",
    }


def _write_model_dir(
    base: Path,
    slug: str,
    scores: list[dict],
    gens: list[dict],
) -> Path:
    model_dir = base / slug / "exp4_visual"
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for r in scores:
            f.write(json.dumps(r) + "\n")
    with (model_dir / "generations.jsonl").open("w", encoding="utf-8") as f:
        for r in gens:
            f.write(json.dumps(r) + "\n")
    return model_dir


# ----- discover_model_dirs -----


def test_discover_finds_exp4_visual_subdirs(tmp_path: Path) -> None:
    _write_model_dir(tmp_path, "foo-model", [], [])
    _write_model_dir(tmp_path, "bar-model", [], [])
    # A Phase-1-style top-level scores.jsonl should NOT be picked up
    # (it's not under exp4_visual/).
    (tmp_path / "baz-model").mkdir(parents=True, exist_ok=True)
    (tmp_path / "baz-model" / "scores.jsonl").write_text("", encoding="utf-8")

    dirs = discover_model_dirs(tmp_path)
    assert len(dirs) == 2
    assert all(p.name == "exp4_visual" for p in dirs)


def test_discover_empty_root(tmp_path: Path) -> None:
    assert discover_model_dirs(tmp_path / "nonexistent") == []


# ----- aggregator -----


def _make_complete_scores(
    item_id: str,
    image_condition: str,
    full_logprobs: list[float],
    baseline_logprobs: list[float],
) -> list[dict]:
    """Build 5 full + 5 baseline scoring rows for one (item, condition)."""
    rows: list[dict] = []
    for i, lp in enumerate(full_logprobs):
        rows.append(
            _score_row(item_id, i, lp, variant="full", image_condition=image_condition)
        )
    # Baseline is shared across items + conditions; image_condition='none'.
    for i, lp in enumerate(baseline_logprobs):
        rows.append(
            _score_row(item_id, i, lp, variant="baseline", image_condition="none")
        )
    return rows


def test_aggregator_emits_all_three_regimes(tmp_path: Path) -> None:
    """One item, one condition, complete scoring + generation → 3 rows
    (one per regime)."""
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        full_logprobs=[-5, -3, -1, -2, -10],  # raw-argmax → idx 2
        baseline_logprobs=[-4, -4, -4, -4, -4],
    )
    gens = [_gen_row("inv_001", parsed_index=3)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)

    stimuli = pd.DataFrame([_stim_row("inv_001")])
    out = compute_responses_for_model(model_dir, stimuli)
    assert len(out) == 3
    assert set(out["regime"]) == {"raw_logprob", "dc_pmi", "verbalized_fc"}


def test_aggregator_raw_logprob_argmax(tmp_path: Path) -> None:
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        full_logprobs=[-5, -3, -1, -2, -10],
        baseline_logprobs=[-4, -4, -4, -4, -4],
    )
    gens = [_gen_row("inv_001", parsed_index=0)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    raw = out[out["regime"] == "raw_logprob"].iloc[0]
    assert int(raw["predicted_index"]) == 2  # argmax of [-5,-3,-1,-2,-10]


def test_aggregator_dc_pmi_uses_subtracted_score(tmp_path: Path) -> None:
    """DC-PMI subtracts baseline — different baselines → different argmax."""
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        full_logprobs=[-5, -3, -1, -2, -10],  # raw-argmax = 2
        # Baseline strongly prefers option 2 (=-0.5) → DC-PMI: -1-(-0.5)=-0.5
        # vs option 3: -2-(-4)=+2 ← DC-PMI winner = 3
        baseline_logprobs=[-4, -4, -0.5, -4, -4],
    )
    gens = [_gen_row("inv_001", parsed_index=0)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    dcpmi = out[out["regime"] == "dc_pmi"].iloc[0]
    assert int(dcpmi["predicted_index"]) == 3


def test_aggregator_verbalized_fc_from_gens(tmp_path: Path) -> None:
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        full_logprobs=[-5, -3, -1, -2, -10],
        baseline_logprobs=[-4, -4, -4, -4, -4],
    )
    gens = [_gen_row("inv_001", parsed_index=4)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    vfc = out[out["regime"] == "verbalized_fc"].iloc[0]
    assert int(vfc["predicted_index"]) == 4


def test_aggregator_verbalized_fc_handles_unparsed_traces(tmp_path: Path) -> None:
    """When the parser couldn't commit, predicted_index is NaN and
    correct_bool is None — NOT False."""
    scores: list[dict] = []
    gens = [_gen_row("inv_001", parsed_index=None)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    vfc = out[out["regime"] == "verbalized_fc"].iloc[0]
    assert pd.isna(vfc["predicted_index"])
    assert vfc["correct_bool"] is None


def test_aggregator_drops_incomplete_scoring(tmp_path: Path) -> None:
    """If a 5-option item has only 4 score rows, the argmax-based
    regimes drop it — argmax over a partial set is misleading."""
    scores = [
        _score_row("inv_001", 0, -5, variant="full", image_condition="locked"),
        _score_row("inv_001", 1, -3, variant="full", image_condition="locked"),
        _score_row("inv_001", 2, -1, variant="full", image_condition="locked"),
        _score_row("inv_001", 3, -2, variant="full", image_condition="locked"),
        # candidate 4 missing
    ]
    gens = [_gen_row("inv_001", parsed_index=0)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    # Only verbalized_fc should be present.
    assert set(out["regime"]) == {"verbalized_fc"}


def test_aggregator_correct_bool(tmp_path: Path) -> None:
    """correct_bool tracks predicted_index vs correct_answer_index."""
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        # raw-argmax = 4 (NOTA = correct for invalid)
        full_logprobs=[-5, -3, -1, -2, 0],
        baseline_logprobs=[-4, -4, -4, -4, -4],
    )
    gens = [_gen_row("inv_001", parsed_index=0)]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(
        model_dir, pd.DataFrame([_stim_row("inv_001", correct_idx=4)])
    )
    raw = out[out["regime"] == "raw_logprob"].iloc[0]
    vfc = out[out["regime"] == "verbalized_fc"].iloc[0]
    # pandas may upcast booleans to numpy.bool_, so compare by value
    # rather than identity.
    assert bool(raw["correct_bool"]) is True
    assert bool(vfc["correct_bool"]) is False


def test_aggregator_paired_locked_and_nonlocked(tmp_path: Path) -> None:
    """Same item, both image conditions → two rows per regime."""
    scores = _make_complete_scores(
        "inv_001",
        "locked",
        full_logprobs=[-5, -3, -1, -2, -10],
        baseline_logprobs=[-4, -4, -4, -4, -4],
    ) + [
        _score_row("inv_001", i, lp, variant="full", image_condition="nonlocked")
        for i, lp in enumerate([-10, -1, -3, -5, -2])
    ]
    gens = [
        _gen_row("inv_001", parsed_index=2, image_condition="locked"),
        _gen_row("inv_001", parsed_index=1, image_condition="nonlocked"),
    ]
    model_dir = _write_model_dir(tmp_path, "test-model", scores, gens)
    out = compute_responses_for_model(model_dir, pd.DataFrame([_stim_row("inv_001")]))
    by_cond = out.groupby(["regime", "image_condition"]).size().to_dict()
    assert by_cond[("raw_logprob", "locked")] == 1
    assert by_cond[("raw_logprob", "nonlocked")] == 1
    assert by_cond[("verbalized_fc", "locked")] == 1
    assert by_cond[("verbalized_fc", "nonlocked")] == 1
