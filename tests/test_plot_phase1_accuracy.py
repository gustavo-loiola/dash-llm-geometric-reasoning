"""
tests/test_plot_phase1_accuracy.py

Lightweight tests for ``src.04_plot_phase1_accuracy``. These do not
inspect pixel content — they verify that the figure functions run
without error on representative synthetic data, produce both PNG and
PDF outputs at the requested paths, and that ``_count_table`` reports
the right per-cell counts and accuracies.

Using matplotlib's non-interactive backend so the suite stays headless.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "04_plot_phase1_accuracy.py"
)
_SPEC = importlib.util.spec_from_file_location("plot_phase1_accuracy", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
plot_phase1_accuracy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plot_phase1_accuracy)

_prepare = plot_phase1_accuracy._prepare
_count_table = plot_phase1_accuracy._count_table
_draw_overall = plot_phase1_accuracy._draw_overall
_draw_by_family = plot_phase1_accuracy._draw_by_family


def _synthetic_responses() -> pd.DataFrame:
    """
    Two models × three regimes × two validities × two families.
    Some cells empty, some perfect, some 50%.
    """
    rows: list[dict] = []
    base = {
        "problem_number": "PPCC_X",
        "n_conclusions": 5,
        "model_revision": "rev0",
        "logprob_full": -1.0,
        "logprob_baseline": -2.0,
        "dcpmi": 1.0,
        "finish_reason": "eos_token",
    }
    # Model A: regime 1 fully unparsed; regimes 2/3 perfect on invalid,
    # 50% on valid; both families.
    for family in ("circle_conclusion", "point_conclusion"):
        for validity, correct, predicted_invalid, predicted_valid in [
            ("invalid", 4, [4, 4, 4, 4, 4], None),
            ("valid", 2, None, [2, 2, 0, 0, 2]),
        ]:
            predicted = predicted_invalid if validity == "invalid" else predicted_valid
            for i, pi in enumerate(predicted):
                # Regime 1 stays NaN for model A.
                rows.append(
                    {
                        **base,
                        "item_id": f"{validity[:3]}_{family[0]}_{i:03d}",
                        "inference_family": family,
                        "validity": validity,
                        "correct_answer_index": correct,
                        "model_id": "test/modelA",
                        "regime": "verbalized_fc",
                        "predicted_index": None,
                        "predicted_letter": None,
                        "correct_bool": None,
                    }
                )
                # Regimes 2 and 3 with concrete predictions.
                for regime in ("raw_logprob", "dc_pmi"):
                    rows.append(
                        {
                            **base,
                            "item_id": f"{validity[:3]}_{family[0]}_{i:03d}",
                            "inference_family": family,
                            "validity": validity,
                            "correct_answer_index": correct,
                            "model_id": "test/modelA",
                            "regime": regime,
                            "predicted_index": pi,
                            "predicted_letter": "abcde"[pi],
                            "correct_bool": pi == correct,
                        }
                    )
    return pd.DataFrame(rows)


# ----- _prepare -----


def test_prepare_drops_nan_predictions_and_casts_bool() -> None:
    df = _synthetic_responses()
    prepared = _prepare(df)
    assert prepared["predicted_index"].notna().all()
    assert prepared["correct_int"].dtype.kind in ("i", "u")
    # Regime 1 had only NaN predictions; should be absent in prepared.
    assert "verbalized_fc" not in prepared["regime"].unique()


# ----- _count_table -----


def test_count_table_reports_per_cell_n_and_accuracy() -> None:
    df = _synthetic_responses()
    prepared = _prepare(df)
    counts = _count_table(prepared)

    # Model A, raw_logprob, circle_conclusion, invalid: 5 / 5 correct.
    cell = counts[
        (counts["model_id"] == "test/modelA")
        & (counts["regime"] == "raw_logprob")
        & (counts["family"] == "circle_conclusion")
        & (counts["validity"] == "invalid")
    ].iloc[0]
    assert int(cell["n_predicted"]) == 5
    assert int(cell["n_correct"]) == 5
    assert cell["accuracy"] == 1.0

    # Same cell but valid: 5 predicted, 3 correct (indices 2, 2, 0, 0, 2 vs correct=2).
    cell = counts[
        (counts["model_id"] == "test/modelA")
        & (counts["regime"] == "raw_logprob")
        & (counts["family"] == "circle_conclusion")
        & (counts["validity"] == "valid")
    ].iloc[0]
    assert int(cell["n_predicted"]) == 5
    assert int(cell["n_correct"]) == 3
    assert cell["accuracy"] == 0.6


# ----- figure functions ---


def test_draw_overall_writes_png_and_pdf(tmp_path: Path) -> None:
    df = _synthetic_responses()
    prepared = _prepare(df)
    base = tmp_path / "fig01_test"
    _draw_overall(prepared, base)
    assert (base.with_suffix(".png")).exists()
    assert (base.with_suffix(".pdf")).exists()


def test_draw_by_family_writes_png_and_pdf(tmp_path: Path) -> None:
    df = _synthetic_responses()
    prepared = _prepare(df)
    base = tmp_path / "fig02_test"
    _draw_by_family(prepared, base)
    assert (base.with_suffix(".png")).exists()
    assert (base.with_suffix(".pdf")).exists()


def test_draw_overall_runs_on_single_model_subset(tmp_path: Path) -> None:
    """A single-model dataset shouldn't break the loop that builds subplots."""
    df = _synthetic_responses()
    df = df[df["model_id"] == "test/modelA"]
    prepared = _prepare(df)
    base = tmp_path / "fig01_single"
    _draw_overall(prepared, base)
    assert (base.with_suffix(".png")).exists()


def test_draw_handles_a_model_with_only_invalid_items(tmp_path: Path) -> None:
    """Mirrors the smoke-test shape — one model with 5 invalid items only."""
    df = _synthetic_responses()
    df = df[(df["model_id"] == "test/modelA") & (df["validity"] == "invalid")]
    prepared = _prepare(df)
    base = tmp_path / "fig01_invalid_only"
    _draw_overall(prepared, base)
    _draw_by_family(prepared, base.with_name("fig02_invalid_only"))
    assert (base.with_suffix(".png")).exists()


def test_prepare_empty_returns_empty() -> None:
    """All-NaN predictions should yield an empty prepared frame, not crash."""
    df = _synthetic_responses()
    df = df[df["regime"] == "verbalized_fc"]
    prepared = _prepare(df)
    assert prepared.empty


@pytest.mark.parametrize("backend", ["Agg"])
def test_module_loads_under_headless_backend(backend: str) -> None:
    """Loading the module under the Agg backend should not raise."""
    assert plot_phase1_accuracy is not None


# ----- cot_condition handling -----


def test_prepare_backfills_missing_cot_condition() -> None:
    """A pre-Phase-2 responses CSV (no ``cot_condition`` column) flows
    through unchanged: every prepared row is treated as ``no_cot``."""
    df = _synthetic_responses()
    assert "cot_condition" not in df.columns
    prepared = _prepare(df)
    assert "cot_condition" in prepared.columns
    assert set(prepared["cot_condition"]) == {"no_cot"}


def test_count_table_breaks_down_by_cot_condition() -> None:
    """When the input mixes both conditions, the count table separates
    them so a reader sees the per-condition n_predicted."""
    df = _synthetic_responses()
    df["cot_condition"] = "no_cot"
    cot_half = df.copy()
    cot_half["cot_condition"] = "cot"
    mixed = pd.concat([df, cot_half], ignore_index=True)
    prepared = _prepare(mixed)
    counts = _count_table(prepared)
    assert set(counts["cot_condition"]) == {"no_cot", "cot"}
