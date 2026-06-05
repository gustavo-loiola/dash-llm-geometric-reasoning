"""
tests/test_phase1_regime_agreement.py

Unit tests for ``src.07_phase1_regime_agreement``: pairwise inter-regime
agreement with Cohen's kappa.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "07_phase1_regime_agreement.py"
)
_SPEC = importlib.util.spec_from_file_location("regime_agreement", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
regime_agreement = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(regime_agreement)

cohen_kappa = regime_agreement.cohen_kappa
compute_agreement = regime_agreement.compute_agreement
_wide_predictions = regime_agreement._wide_predictions
_draw_figure = regime_agreement._draw_figure


def _row(
    item_id: str, regime: str, predicted_index: int | None, model_id: str = "test/mock"
) -> dict:
    return {
        "item_id": item_id,
        "model_id": model_id,
        "inference_family": "circle_conclusion",
        "regime": regime,
        "predicted_index": predicted_index,
    }


# ----- cohen_kappa -----


def test_kappa_perfect_agreement_is_one() -> None:
    a = np.array([0, 1, 2, 3, 4])
    assert cohen_kappa(a, a) == 1.0


def test_kappa_chance_agreement_is_near_zero() -> None:
    """Random pairings should give kappa near zero (not exact at small N)."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, size=200)
    b = rng.integers(0, 5, size=200)
    k = cohen_kappa(a, b)
    assert abs(k) < 0.15


def test_kappa_perfect_disagreement_is_negative() -> None:
    """If raters always disagree by shifting one class, kappa < 0."""
    a = np.array([0, 1, 2, 0, 1, 2])
    b = np.array([1, 2, 0, 1, 2, 0])
    assert cohen_kappa(a, b) < 0


def test_kappa_undefined_returns_nan() -> None:
    """A single-category rating on both sides → p_e = 1 → kappa undefined."""
    a = np.array([3, 3, 3, 3])
    b = np.array([3, 3, 3, 3])
    assert np.isnan(cohen_kappa(a, b))


def test_kappa_empty_returns_nan() -> None:
    assert np.isnan(cohen_kappa(np.array([], dtype=int), np.array([], dtype=int)))


# ----- _wide_predictions -----


def test_wide_predictions_pivots_correctly() -> None:
    rows = [
        _row("inv_001", "raw_logprob", 0),
        _row("inv_001", "dc_pmi", 1),
        _row("inv_002", "raw_logprob", 2),
        _row("inv_002", "dc_pmi", 2),
    ]
    wide = _wide_predictions(pd.DataFrame(rows))
    assert set(wide.columns) >= {
        "model_id",
        "item_id",
        "inference_family",
        "verbalized_fc",
        "raw_logprob",
        "dc_pmi",
    }
    inv1 = wide[wide["item_id"] == "inv_001"].iloc[0]
    assert inv1["raw_logprob"] == 0
    assert inv1["dc_pmi"] == 1
    assert pd.isna(inv1["verbalized_fc"])


# ----- compute_agreement -----


def test_agreement_diagonal_is_one() -> None:
    rows = [
        _row("inv_001", "raw_logprob", 0),
        _row("inv_002", "raw_logprob", 1),
    ]
    out = compute_agreement(pd.DataFrame(rows))
    diag = out[(out["regime_a"] == "raw_logprob") & (out["regime_b"] == "raw_logprob")]
    assert diag.iloc[0]["rate_agree"] == 1.0
    assert diag.iloc[0]["cohen_kappa"] == 1.0


def test_agreement_only_counts_items_with_both_predictions() -> None:
    """An item missing one regime's prediction must not enter n_both."""
    rows = [
        _row("inv_001", "raw_logprob", 0),
        _row("inv_001", "dc_pmi", 0),
        _row("inv_002", "raw_logprob", 1),  # no dc_pmi for inv_002
        _row("inv_003", "raw_logprob", 2),
        _row("inv_003", "dc_pmi", 3),
    ]
    out = compute_agreement(pd.DataFrame(rows))
    cell = out[(out["regime_a"] == "raw_logprob") & (out["regime_b"] == "dc_pmi")].iloc[
        0
    ]
    assert int(cell["n_both"]) == 2  # only inv_001 and inv_003
    assert int(cell["n_agree"]) == 1  # only inv_001
    assert cell["rate_agree"] == 0.5


def test_agreement_zero_pairs_reports_nan(tmp_path: Path) -> None:
    """No items predicted under both → rate=NaN, n_both=0."""
    rows = [
        _row("inv_001", "raw_logprob", 0),  # only raw_logprob predicted anything
    ]
    out = compute_agreement(pd.DataFrame(rows))
    cell = out[(out["regime_a"] == "raw_logprob") & (out["regime_b"] == "dc_pmi")].iloc[
        0
    ]
    assert int(cell["n_both"]) == 0
    assert pd.isna(cell["rate_agree"])


# ----- _draw_figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    rows = [
        _row(f"inv_{i:03d}", regime, i % 5)
        for i in range(15)
        for regime in ("raw_logprob", "dc_pmi")
    ]
    out = compute_agreement(pd.DataFrame(rows))
    base = tmp_path / "fig05_test"
    _draw_figure(out, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_silent_on_empty(tmp_path: Path) -> None:
    base = tmp_path / "fig05_empty"
    _draw_figure(pd.DataFrame(), base)
    # Should not raise; no file produced.
    assert not base.with_suffix(".png").exists()


# ----- cot_condition handling -----


def test_agreement_backfills_missing_cot_condition() -> None:
    """Pre-Phase-2 responses (no ``cot_condition`` column) get treated
    as ``no_cot`` — the output rows still carry the column."""
    rows = []
    for i in range(8):
        for regime in ("raw_logprob", "dc_pmi"):
            rows.append(_row(f"inv_{i:03d}", regime, predicted_index=i % 5))
    df = pd.DataFrame(rows)
    assert "cot_condition" not in df.columns
    out = compute_agreement(df)
    assert "cot_condition" in out.columns
    assert set(out["cot_condition"]) == {"no_cot"}


def test_agreement_separates_by_cot_condition() -> None:
    """A model with both no_cot and cot rows produces separate
    agreement rows per condition."""
    rows = []
    for cot in ("no_cot", "cot"):
        for i in range(10):
            for regime in ("raw_logprob", "dc_pmi"):
                # cot condition: regimes always agree (both pick 0).
                # no_cot: regimes disagree on odd items.
                pred = (
                    0 if cot == "cot" else (0 if regime == "raw_logprob" else (i % 2))
                )
                r = _row(f"inv_{i:03d}", regime, predicted_index=pred)
                r["cot_condition"] = cot
                rows.append(r)
    out = compute_agreement(pd.DataFrame(rows))
    assert set(out["cot_condition"]) == {"no_cot", "cot"}
    cot_pair = out[
        (out["cot_condition"] == "cot")
        & (out["regime_a"] == "raw_logprob")
        & (out["regime_b"] == "dc_pmi")
    ].iloc[0]
    no_cot_pair = out[
        (out["cot_condition"] == "no_cot")
        & (out["regime_a"] == "raw_logprob")
        & (out["regime_b"] == "dc_pmi")
    ].iloc[0]
    assert cot_pair["rate_agree"] == 1.0
    assert no_cot_pair["rate_agree"] < 1.0
