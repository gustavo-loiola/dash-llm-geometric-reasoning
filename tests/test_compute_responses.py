"""
tests/test_compute_responses.py

Unit tests for ``src.03_compute_phase1_responses`` — the script that
aggregates raw ``scores.jsonl`` + ``generations.jsonl`` into the
per-(item, model, regime) responses table.

Covered:

- Regime 2 (raw_logprob) picks the argmax over full-prompt logprobs.
- Regime 3 (dc_pmi) joins baseline by ``(family, candidate_text)``,
  picking up the runner's intentional cache-dedup.
- Regime 1 (verbalized_fc) carries through ``parsed_index`` and
  ``finish_reason``.
- Items with incomplete score rows are dropped (no argmax over a
  partial candidate set).
- The summary table reports n_predicted, n_correct, accuracy_over_predicted.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# 03_compute_phase1_responses.py starts with a digit so a normal `import` is
# illegal. Load it by spec, matching how the other scripts are tested.
_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "03_compute_phase1_responses.py"
)
_SPEC = importlib.util.spec_from_file_location("compute_phase1_responses", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
compute_phase1_responses = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compute_phase1_responses)

compute_responses_for_model = compute_phase1_responses.compute_responses_for_model
discover_model_dirs = compute_phase1_responses.discover_model_dirs
_summary_table = compute_phase1_responses._summary_table

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat()

_CIRCLE_CONCLUSIONS = [
    "circle a is inside circle b",
    "circle b is inside circle a",
    "circle a intersects circle b",
    "circle a is outside circle b",
    "None of the above is necessarily the case in this situation",
]


def _stimuli_fixture() -> pd.DataFrame:
    """Two circle-conclusion items: one invalid (correct=4=NOTA), one valid (correct=2).

    Carries the full set of stimulus columns the responses joiner now
    pulls in, including ``is_locking`` and ``locked_config_index``
    (both blank here — these synthetic items aren't paper-mapped)."""
    return pd.DataFrame(
        [
            {
                "item_id": "inv_001",
                "problem_number": "PPCC_1",
                "inference_family": "circle_conclusion",
                "validity": "invalid",
                "n_conclusions": 5,
                "correct_answer_index": 4,
                "is_locking": "",
                "locked_config_index": "",
            },
            {
                "item_id": "val_001",
                "problem_number": "PPCC_61",
                "inference_family": "circle_conclusion",
                "validity": "valid",
                "n_conclusions": 5,
                "correct_answer_index": 2,
                "is_locking": "",
                "locked_config_index": "",
            },
        ]
    )


def _score_row(
    item_id: str,
    variant: str,
    candidate_index: int,
    logprob: float,
    model_id: str = "test/mock",
) -> dict:
    return {
        "record_type": "score",
        "item_id": item_id,
        "problem_number": f"PPCC_{item_id.split('_')[-1].lstrip('0') or '0'}",
        "inference_family": "circle_conclusion",
        "validity": "invalid" if item_id.startswith("inv") else "valid",
        "variant": variant,
        "candidate_index": candidate_index,
        "candidate_text": _CIRCLE_CONCLUSIONS[candidate_index],
        "prompt": f"PROMPT_{variant}_{item_id}",
        "model_id": model_id,
        "model_revision": "rev0",
        "sequence_logprob": logprob,
        "token_logprobs": [logprob],
        "n_completion_tokens": 1,
        "sampling_params": {"temperature": 0.0},
        "timestamp_utc": _TS,
    }


def _gen_row(
    item_id: str,
    parsed_index: int | None,
    finish_reason: str,
    model_id: str = "test/mock",
    variant: str = "full",
) -> dict:
    return {
        "record_type": "generation",
        "item_id": item_id,
        "problem_number": f"PPCC_{item_id.split('_')[-1].lstrip('0') or '0'}",
        "inference_family": "circle_conclusion",
        "validity": "invalid" if item_id.startswith("inv") else "valid",
        "variant": variant,
        "prompt": f"FULL_PROMPT_{item_id}_{variant}",
        "model_id": model_id,
        "model_revision": "rev0",
        "generated_text": "stub",
        "generated_token_ids": [],
        "token_logprobs": [],
        "finish_reason": finish_reason,
        "parsed_letter": None if parsed_index is None else "abcde"[parsed_index],
        "parsed_index": parsed_index,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 256},
        "timestamp_utc": _TS,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ----- core regime computations -----


def test_regime_raw_logprob_picks_argmax(tmp_path: Path) -> None:
    """Regime 2 should select the candidate with the highest full-prompt logprob."""
    # inv_001 full logprobs: (a)=-5, (b)=-4, (c)=-3, (d)=-2, (e)=-1 → argmax=(e)=4
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline)
    _write_jsonl(tmp_path / "generations.jsonl", [])

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    raw = df[df["regime"] == "raw_logprob"]
    assert len(raw) == 1
    row = raw.iloc[0]
    assert int(row["predicted_index"]) == 4
    assert row["predicted_letter"] == "e"
    assert bool(row["correct_bool"]) is True  # correct_answer_index=4


def test_regime_dc_pmi_joins_baseline_by_family_and_candidate_text(
    tmp_path: Path,
) -> None:
    """
    The baseline lookup must join by (inference_family, candidate_text)
    — not by item_id — because the runner caches one baseline row per
    family-candidate combination. Without that join, items 2..N would
    have no baseline scores and regime 3 would be empty for them.
    """
    # inv_001 has full + baseline; val_001 has only full (mimics the
    # runner's cache dedup observed in the smoke test).
    full_inv = [_score_row("inv_001", "full", i, -1.0) for i in range(5)]
    baseline_inv = [_score_row("inv_001", "baseline", i, -2.0) for i in range(5)]
    full_val = [_score_row("val_001", "full", i, -1.0) for i in range(5)]
    full_val[2]["sequence_logprob"] = -0.5  # make (c) the dcpmi winner

    _write_jsonl(tmp_path / "scores.jsonl", full_inv + baseline_inv + full_val)
    _write_jsonl(tmp_path / "generations.jsonl", [])

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    dcpmi = df[df["regime"] == "dc_pmi"]
    # Both items should appear in regime 3 even though val_001 had no
    # baseline rows tagged to its own item_id.
    assert set(dcpmi["item_id"]) == {"inv_001", "val_001"}
    val_row = dcpmi[dcpmi["item_id"] == "val_001"].iloc[0]
    assert int(val_row["predicted_index"]) == 2  # full=-0.5 - baseline=-2 = 1.5
    assert bool(val_row["correct_bool"]) is True  # correct=2


def test_regime_verbalized_fc_carries_parsed_index_and_finish_reason(
    tmp_path: Path,
) -> None:
    full = [_score_row("inv_001", "full", i, -1.0) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline)
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [_gen_row("inv_001", parsed_index=4, finish_reason="eos_token")],
    )

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    verb = df[df["regime"] == "verbalized_fc"]
    assert len(verb) == 1
    row = verb.iloc[0]
    assert int(row["predicted_index"]) == 4
    assert row["predicted_letter"] == "e"
    assert row["finish_reason"] == "eos_token"
    assert bool(row["correct_bool"]) is True


def test_verbalized_fc_handles_unparsed_rows(tmp_path: Path) -> None:
    """parsed_index=None propagates as predicted_index=NaN, correct_bool=None."""
    _write_jsonl(tmp_path / "scores.jsonl", [])
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [_gen_row("inv_001", parsed_index=None, finish_reason="max_new_tokens")],
    )
    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    verb = df[df["regime"] == "verbalized_fc"]
    assert len(verb) == 1
    row = verb.iloc[0]
    assert pd.isna(row["predicted_index"])
    assert row["predicted_letter"] is None
    assert row["correct_bool"] is None
    assert row["finish_reason"] == "max_new_tokens"


def test_incomplete_score_rows_for_item_are_dropped(tmp_path: Path) -> None:
    """An item with only 3 of 5 candidate score rows shouldn't get a regime 2/3 prediction."""
    partial = [_score_row("inv_001", "full", i, -1.0) for i in range(3)]
    _write_jsonl(tmp_path / "scores.jsonl", partial)
    _write_jsonl(tmp_path / "generations.jsonl", [])
    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    assert (
        df.empty or "inv_001" not in df[df["regime"] == "raw_logprob"]["item_id"].values
    )


# ----- summary table -----


def test_summary_reports_n_predicted_n_correct_accuracy(tmp_path: Path) -> None:
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline)
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [_gen_row("inv_001", parsed_index=None, finish_reason="max_new_tokens")],
    )

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    summary = _summary_table(df)
    raw_row = summary[
        (summary["regime"] == "raw_logprob") & (summary["validity"] == "invalid")
    ].iloc[0]
    assert int(raw_row["n_items"]) == 1
    assert int(raw_row["n_predicted"]) == 1
    assert int(raw_row["n_correct"]) == 1
    assert raw_row["accuracy_over_predicted"] == 1.0

    verb_row = summary[
        (summary["regime"] == "verbalized_fc") & (summary["validity"] == "invalid")
    ].iloc[0]
    assert int(verb_row["n_predicted"]) == 0
    assert pd.isna(verb_row["accuracy_over_predicted"])


# ----- discover_model_dirs -----


def test_discover_model_dirs_finds_subdirs(tmp_path: Path) -> None:
    d1 = tmp_path / "Qwen--Qwen2.5-1.5B-Instruct"
    d2 = tmp_path / "Qwen--Qwen2.5-3B-Instruct"
    _write_jsonl(d1 / "scores.jsonl", [])
    _write_jsonl(d2 / "scores.jsonl", [])
    dirs = discover_model_dirs(tmp_path)
    assert d1 in dirs and d2 in dirs


def test_discover_model_dirs_missing_root_returns_empty(tmp_path: Path) -> None:
    assert discover_model_dirs(tmp_path / "does_not_exist") == []


# ----- Phase 2 cot_condition -----


def test_no_cot_data_yields_only_no_cot_rows(tmp_path: Path) -> None:
    """Without any full_cot variant rows in the raw data, every response
    row carries ``cot_condition="no_cot"`` — backwards-compatible with
    Phase 1 caches."""
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline)
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [_gen_row("inv_001", parsed_index=4, finish_reason="eos_token")],
    )

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    assert "cot_condition" in df.columns
    assert set(df["cot_condition"]) == {"no_cot"}


def test_cot_data_yields_both_conditions(tmp_path: Path) -> None:
    """A model with both full and full_cot raw outputs produces responses
    under both ``cot_condition`` values with the three regimes inside each.
    """
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    # full_cot makes (a) the argmax under raw logprob (-0.1 beats the rest).
    cot = [_score_row("inv_001", "full_cot", i, -(i + 1.0)) for i in range(5)]
    cot[0]["sequence_logprob"] = -0.1
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline + cot)
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [
            _gen_row(
                "inv_001",
                parsed_index=4,
                finish_reason="eos_token",
                variant="full",
            ),
            _gen_row(
                "inv_001",
                parsed_index=0,
                finish_reason="eos_token",
                variant="full_cot",
            ),
        ],
    )

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    assert set(df["cot_condition"]) == {"no_cot", "cot"}
    by_cond = {c: df[df["cot_condition"] == c] for c in ("no_cot", "cot")}
    # Three regimes per condition for the single item.
    assert set(by_cond["no_cot"]["regime"]) == {
        "verbalized_fc",
        "raw_logprob",
        "dc_pmi",
    }
    assert set(by_cond["cot"]["regime"]) == {
        "verbalized_fc",
        "raw_logprob",
        "dc_pmi",
    }


def test_cot_dc_pmi_reuses_no_cot_baseline(tmp_path: Path) -> None:
    """DC-PMI under CoT subtracts the unchanged no-CoT ``baseline``
    rows. Pre-registered: decision (4) of the Phase 2 methodology entry.

    With identical CoT full logprobs (-1.0) across candidates and a
    baseline that gives (c) a +1.0 advantage, the DC-PMI argmax under
    both no_cot and cot picks (c) by construction.
    """
    # Under no_cot, full = -1.0 for all i; under cot, also -1.0 for all i.
    full = [_score_row("inv_001", "full", i, -1.0) for i in range(5)]
    cot = [_score_row("inv_001", "full_cot", i, -1.0) for i in range(5)]
    # Baseline: (c) is highly improbable as a sequence (=more negative),
    # so dcpmi = full_logp - baseline_logp is largest for (c).
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    baseline[2]["sequence_logprob"] = -2.0
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline + cot)
    _write_jsonl(tmp_path / "generations.jsonl", [])

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    dcpmi = df[df["regime"] == "dc_pmi"]
    assert set(dcpmi["cot_condition"]) == {"no_cot", "cot"}
    for cond in ("no_cot", "cot"):
        row = dcpmi[dcpmi["cot_condition"] == cond].iloc[0]
        assert int(row["predicted_index"]) == 2
        # DC-PMI value is the SAME under both conditions because both
        # full prompts have identical logprobs and the baseline is shared.
    no_cot_row = dcpmi[dcpmi["cot_condition"] == "no_cot"].iloc[0]
    cot_row = dcpmi[dcpmi["cot_condition"] == "cot"].iloc[0]
    assert float(no_cot_row["dcpmi"]) == float(cot_row["dcpmi"])


def test_legacy_generations_without_variant_column_default_to_full(
    tmp_path: Path,
) -> None:
    """Legacy generation rows that pre-date the ``variant`` field should
    be treated as no-CoT (variant="full"). Guarantees the responses CSV
    stays consistent when re-running against an older cache."""
    legacy = _gen_row(
        "inv_001",
        parsed_index=4,
        finish_reason="eos_token",
        variant="full",
    )
    del legacy["variant"]  # simulate a pre-Phase-2 cache row
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline)
    _write_jsonl(tmp_path / "generations.jsonl", [legacy])

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    verb = df[df["regime"] == "verbalized_fc"]
    assert len(verb) == 1
    assert verb.iloc[0]["cot_condition"] == "no_cot"


def test_summary_table_breaks_down_by_cot_condition(tmp_path: Path) -> None:
    """The summary stratifies by (model, regime, cot_condition, validity)."""
    full = [_score_row("inv_001", "full", i, -(5 - i)) for i in range(5)]
    baseline = [_score_row("inv_001", "baseline", i, -1.0) for i in range(5)]
    cot = [_score_row("inv_001", "full_cot", i, -(5 - i)) for i in range(5)]
    _write_jsonl(tmp_path / "scores.jsonl", full + baseline + cot)
    _write_jsonl(tmp_path / "generations.jsonl", [])

    df = compute_responses_for_model(tmp_path, _stimuli_fixture())
    summary = _summary_table(df)
    assert "cot_condition" in summary.columns
    conds = set(summary["cot_condition"])
    assert conds == {"no_cot", "cot"}
