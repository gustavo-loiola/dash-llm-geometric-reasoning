"""
tests/test_human_llm_correlation.py

Tests for ``src.10_human_llm_correlation``: per-item human↔LLM
correlation analysis.

Covered:

- ``_llm_per_item_accuracy`` correctly coerces string ``correct_bool``
  values from a CSV round-trip and drops unparsed predictions.
- ``compute_correlations`` returns one row per
  ``(model, regime, cot_condition, experiment)`` cell with the right
  n_items and a correctly-signed Pearson r on synthetic data.
- Cells with zero variance on either side are reported with NaN
  r-values and a non-empty ``note``.
- The Fisher-z CI is bracketed correctly.
- The scatter-grid figure writes PNG + PDF without error.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "10_human_llm_correlation.py"
)
_SPEC = importlib.util.spec_from_file_location("human_llm_correlation", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
hlc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hlc)

compute_correlations = hlc.compute_correlations
_llm_per_item_accuracy = hlc._llm_per_item_accuracy
_pearson_fisher_ci = hlc._pearson_fisher_ci
_draw_scatter_grid = hlc._draw_scatter_grid


def _llm_row(
    problem_number: str,
    correct_bool: bool,
    *,
    model_id: str = "test/mock",
    regime: str = "raw_logprob",
    cot: str = "no_cot",
) -> dict:
    return {
        "item_id": problem_number.replace("PPCC_", "inv_"),
        "problem_number": problem_number,
        "model_id": model_id,
        "regime": regime,
        "cot_condition": cot,
        "predicted_index": 0,
        "correct_bool": correct_bool,
    }


def _human_row(
    problem_number: str,
    experiment: int,
    accuracy: float,
) -> dict:
    return {
        "experiment": experiment,
        "problem_number": problem_number,
        "accuracy": accuracy,
        "validity": "invalid",
    }


# ----- _llm_per_item_accuracy -----


def test_llm_per_item_accuracy_handles_string_correct_bool() -> None:
    """CSV round-trip stores ``correct_bool`` as 'True' / 'False' /
    empty strings. The function must coerce all three correctly."""
    df = pd.DataFrame(
        [
            {**_llm_row("PPCC_1", True), "correct_bool": "True"},
            {**_llm_row("PPCC_2", False), "correct_bool": "False"},
            # Unparsed prediction → empty correct_bool. Drop.
            {
                **_llm_row("PPCC_3", False),
                "predicted_index": np.nan,
                "correct_bool": "",
            },
        ]
    )
    out = _llm_per_item_accuracy(df)
    assert len(out) == 2
    assert out.set_index("problem_number")["accuracy"].to_dict() == {
        "PPCC_1": 1,
        "PPCC_2": 0,
    }


def test_llm_per_item_accuracy_handles_native_bool() -> None:
    """An in-memory frame (not from CSV) carries native booleans."""
    df = pd.DataFrame(
        [
            _llm_row("PPCC_1", True),
            _llm_row("PPCC_2", False),
        ]
    )
    out = _llm_per_item_accuracy(df)
    assert out["accuracy"].tolist() == [1, 0]


# ----- compute_correlations -----


def _make_responses_and_humans(
    accuracies_llm: list[bool],
    accuracies_human: list[float],
    *,
    model_id: str = "test/mock",
    regime: str = "raw_logprob",
    experiment: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert len(accuracies_llm) == len(accuracies_human)
    ppccs = [f"PPCC_{i+1}" for i in range(len(accuracies_llm))]
    llm = pd.DataFrame(
        [
            _llm_row(p, c, model_id=model_id, regime=regime)
            for p, c in zip(ppccs, accuracies_llm)
        ]
    )
    human = pd.DataFrame(
        [_human_row(p, experiment, a) for p, a in zip(ppccs, accuracies_human)]
    )
    return llm, human


def test_correlation_perfect_positive() -> None:
    """LLM 1/0 vector perfectly tracks the human accuracy ranking.
    With 5 ones mapped to the top-5 human accuracies and 5 zeros to
    the bottom-5, both Pearson and Spearman cap at ~0.87 (the
    point-biserial ceiling at this configuration; Spearman ties on the
    binary side reduce 1.0 to the same value)."""
    llm, human = _make_responses_and_humans(
        accuracies_llm=[True] * 5 + [False] * 5,
        accuracies_human=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
    )
    out = compute_correlations(llm, human)
    assert len(out) == 1
    row = out.iloc[0]
    assert int(row["n_items"]) == 10
    assert row["pearson_r"] > 0.80
    assert row["spearman_rho"] > 0.80


def test_correlation_perfect_negative() -> None:
    """LLM right on the items humans get wrong, and vice versa → strong
    negative correlation (same point-biserial ceiling as the positive case)."""
    llm, human = _make_responses_and_humans(
        accuracies_llm=[False] * 5 + [True] * 5,
        accuracies_human=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
    )
    out = compute_correlations(llm, human)
    row = out.iloc[0]
    assert row["pearson_r"] < -0.80
    assert row["spearman_rho"] < -0.80


def test_correlation_dropped_when_zero_variance_on_llm_side() -> None:
    """LLM always correct → no LLM variance → correlation is NaN with
    a non-empty ``note``."""
    llm, human = _make_responses_and_humans(
        accuracies_llm=[True] * 10,
        accuracies_human=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )
    out = compute_correlations(llm, human)
    row = out.iloc[0]
    assert pd.isna(row["pearson_r"])
    assert "constant" in str(row["note"])


def test_correlation_only_uses_common_items() -> None:
    """If LLM has 8 items and human has 6, the intersection rules
    n_items."""
    llm_full, human_full = _make_responses_and_humans(
        accuracies_llm=[True, True, False, True, False, True, False, False],
        accuracies_human=[0.9, 0.7, 0.4, 0.8, 0.2, 0.5, 0.3, 0.1],
    )
    # Drop two human rows.
    human = human_full[
        human_full["problem_number"].isin(
            ["PPCC_1", "PPCC_2", "PPCC_3", "PPCC_4", "PPCC_5", "PPCC_6"]
        )
    ]
    out = compute_correlations(llm_full, human)
    assert int(out.iloc[0]["n_items"]) == 6


def test_correlation_below_min_n_is_dropped() -> None:
    """Fewer than 4 common items → cell omitted."""
    llm, human = _make_responses_and_humans(
        accuracies_llm=[True, False, True],
        accuracies_human=[0.5, 0.7, 0.3],
    )
    out = compute_correlations(llm, human)
    assert out.empty


def test_correlation_emits_one_row_per_experiment() -> None:
    """A model evaluated on items spanning two experiments emits
    two correlation rows."""
    llm, human1 = _make_responses_and_humans(
        accuracies_llm=[True, False, True, False, True, False, True, False],
        accuracies_human=[0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4],
        experiment=1,
    )
    _, human2 = _make_responses_and_humans(
        accuracies_llm=[True, False, True, False, True, False, True, False],
        accuracies_human=[0.7, 0.3, 0.9, 0.1, 0.6, 0.4, 0.8, 0.2],
        experiment=2,
    )
    humans = pd.concat([human1, human2], ignore_index=True)
    out = compute_correlations(llm, humans)
    assert set(out["experiment"]) == {1, 2}


# ----- Fisher z CI -----


def test_fisher_ci_brackets_r() -> None:
    lo, hi = _pearson_fisher_ci(r=0.5, n=20)
    assert lo < 0.5 < hi
    assert -1.0 < lo and hi < 1.0


def test_fisher_ci_nan_on_tiny_n() -> None:
    lo, hi = _pearson_fisher_ci(r=0.5, n=2)
    assert pd.isna(lo) and pd.isna(hi)


def test_fisher_ci_nan_at_r_one() -> None:
    """At r = ±1 the Fisher z is infinite; we return NaN."""
    lo, hi = _pearson_fisher_ci(r=1.0, n=20)
    assert pd.isna(lo) and pd.isna(hi)


# ----- Figure -----


def test_draw_scatter_grid_writes_png_and_pdf(tmp_path: Path) -> None:
    llm, human = _make_responses_and_humans(
        accuracies_llm=[True, False, True, False, True, False],
        accuracies_human=[0.8, 0.2, 0.7, 0.3, 0.9, 0.1],
    )
    corr = compute_correlations(llm, human)
    base = tmp_path / "fig08_test"
    _draw_scatter_grid(corr, llm, human, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_scatter_grid_silent_on_empty(tmp_path: Path) -> None:
    base = tmp_path / "fig08_empty"
    _draw_scatter_grid(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        base,
    )
    assert not base.with_suffix(".png").exists()
