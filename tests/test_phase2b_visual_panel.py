"""
tests/test_phase2b_visual_panel.py

Tests for ``src.14b_phase2b_visual_panel``: the panel-level headline
(logistic mixed-effects on locked-config commitment) and the pooled
exact-McNemar robustness companion.

Covered:

- ``build_panel_pairs`` keeps only locking-invalid items with both image
  conditions complete, and computes the commitment flag correctly.
- ``_pooled_mcnemar`` counts discordant pairs (b/c) and reports per-model
  stratification.
- A synthetic panel with a known negative effect (non-locked moves
  predictions away from the locked config) yields a negative mixed-effects
  coefficient and ``b > c`` with a significant pooled McNemar — power that
  the per-model N=4 test cannot reach.
- Non-locking items are excluded.
- The fit is skipped (recorded, not crashed) with a single model.
- The figure writer produces PNG + PDF and no-ops when no coefficient fit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "14b_phase2b_visual_panel.py"
)
_SPEC = importlib.util.spec_from_file_location("phase2b_panel", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
panel_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["phase2b_panel"] = panel_mod
_SPEC.loader.exec_module(panel_mod)

build_panel_pairs = panel_mod.build_panel_pairs
_pooled_mcnemar = panel_mod._pooled_mcnemar
compute_panel = panel_mod.compute_panel
_draw_figure = panel_mod._draw_figure


def _response_row(
    model_id: str,
    item_id: str,
    image_condition: str,
    predicted_index: int,
    *,
    regime: str = "raw_logprob",
    validity: str = "invalid",
    is_locking: str = "True",
    locked_cfg: float = 2.0,
) -> dict:
    return {
        "model_id": model_id,
        "item_id": item_id,
        "image_condition": image_condition,
        "regime": regime,
        "predicted_index": predicted_index,
        "validity": validity,
        "is_locking": is_locking,
        "locked_config_index": locked_cfg,
    }


def _strong_negative_panel() -> pd.DataFrame:
    """3 models × 4 locking-invalid items. Default: locked → commit
    (pred == locked_cfg=2), nonlocked → not (pred=4). Two flips break
    perfect separation so both conditions vary."""
    rows: list[dict] = []
    models = ["fam/3B", "fam/7B", "fam/32B"]
    items = ["inv_001", "inv_002", "inv_003", "inv_004"]
    for m in models:
        for it in items:
            rows.append(_response_row(m, it, "locked", 2))
            rows.append(_response_row(m, it, "nonlocked", 4))
    df = pd.DataFrame(rows)
    # Flip 1: (fam/3B, inv_001) locked does NOT commit → a 0 on the locked side.
    mask_l = (
        (df["model_id"] == "fam/3B")
        & (df["item_id"] == "inv_001")
        & (df["image_condition"] == "locked")
    )
    df.loc[mask_l, "predicted_index"] = 4
    # Flip 2: (fam/7B, inv_002) nonlocked DOES commit → a 1 on the nonlocked side.
    mask_n = (
        (df["model_id"] == "fam/7B")
        & (df["item_id"] == "inv_002")
        & (df["image_condition"] == "nonlocked")
    )
    df.loc[mask_n, "predicted_index"] = 2
    return df


# ----- build_panel_pairs -----


def test_build_panel_pairs_commitment_flags() -> None:
    df = _strong_negative_panel()
    pairs = build_panel_pairs(df, "raw_logprob")
    # 3 models × 4 items = 12 complete pairs.
    assert len(pairs) == 12
    # The unflipped majority: locked commits (1), nonlocked does not (0).
    typical = pairs[(pairs["model_id"] == "fam/32B")]
    assert (typical["locked"] == 1).all()
    assert (typical["nonlocked"] == 0).all()


def test_build_panel_pairs_excludes_nonlocking() -> None:
    df = pd.DataFrame(
        [
            _response_row("m/1", "inv_001", "locked", 2),
            _response_row("m/1", "inv_001", "nonlocked", 4),
            _response_row(
                "m/1",
                "inv_999",
                "locked",
                2,
                is_locking="False",
                locked_cfg=float("nan"),
            ),
            _response_row(
                "m/1",
                "inv_999",
                "nonlocked",
                4,
                is_locking="False",
                locked_cfg=float("nan"),
            ),
        ]
    )
    pairs = build_panel_pairs(df, "raw_logprob")
    assert list(pairs["item_id"]) == ["inv_001"]


def test_build_panel_pairs_drops_incomplete_pairs() -> None:
    """An item with only the locked condition for a model is dropped."""
    df = pd.DataFrame(
        [
            _response_row("m/1", "inv_001", "locked", 2),
            _response_row("m/1", "inv_001", "nonlocked", 4),
            _response_row("m/1", "inv_002", "locked", 2),  # no nonlocked
        ]
    )
    pairs = build_panel_pairs(df, "raw_logprob")
    assert len(pairs) == 1


# ----- _pooled_mcnemar -----


def test_pooled_mcnemar_counts_discordants() -> None:
    df = _strong_negative_panel()
    pairs = build_panel_pairs(df, "raw_logprob")
    res = _pooled_mcnemar(pairs)
    # 12 pairs, 2 flips: 10 are b-type (locked-only commit). Flip 1 made one
    # pair concordant-0 (neither commits); flip 2 made one pair concordant-1
    # (both commit). So b=10, c=0.
    assert res["mcnemar_pooled_b"] == 10
    assert res["mcnemar_pooled_c"] == 0
    assert res["mcnemar_pooled_p"] < 0.05
    # Per-model stratification uses the short model name (after the slash).
    assert "3B:" in res["mcnemar_per_model"]


# ----- compute_panel (mixed-effects headline) -----


def test_compute_panel_negative_effect_direction() -> None:
    df = _strong_negative_panel()
    panel = compute_panel(df)
    row = panel[panel["regime"] == "raw_logprob"].iloc[0]
    assert row["estimator"] == "binomial_bayes_mixed_glm"
    # Non-locked reduces locked-config commitment → negative log-odds.
    assert row["coef_mean"] < 0
    assert row["odds_ratio"] < 1.0
    assert row["rate_locked"] > row["rate_nonlocked"]
    assert int(row["n_pairs"]) == 12


def test_compute_panel_skips_single_model() -> None:
    """With one model the (1|model) effect is unidentifiable; the fit is
    recorded as skipped rather than crashing."""
    rows: list[dict] = []
    for it in ["inv_001", "inv_002", "inv_003", "inv_004"]:
        rows.append(_response_row("only/model", it, "locked", 2))
        rows.append(_response_row("only/model", it, "nonlocked", 4))
    panel = compute_panel(pd.DataFrame(rows))
    row = panel.iloc[0]
    assert row["estimator"].startswith("skipped")
    # Pooled McNemar is still reported even when the mixed fit is skipped.
    assert row["mcnemar_pooled_b"] == 4


# ----- figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    panel = compute_panel(_strong_negative_panel())
    base = tmp_path / "fig11_test"
    _draw_figure(panel, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_silent_when_no_fit(tmp_path: Path) -> None:
    base = tmp_path / "fig11_empty"
    _draw_figure(pd.DataFrame(columns=["coef_mean"]), base)
    assert not base.with_suffix(".png").exists()
