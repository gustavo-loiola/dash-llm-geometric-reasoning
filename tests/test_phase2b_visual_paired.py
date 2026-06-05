"""
tests/test_phase2b_visual_paired.py

Tests for ``src.14_phase2b_visual_paired``: paired McNemar on
``locked_config_commitment`` and the secondary metrics.

Covered:

- ``_bias_flag`` returns the right 0/1/None for each metric.
- ``_paired_wald_ci`` brackets the rate-difference and degenerates to
  zero-width when n=0.
- ``compute_paired`` emits one row per (model, regime, metric) over
  the items where both conditions have a predicted_index.
- A synthetic dataset with a known sign of the effect produces the
  expected ``rate_diff`` direction and McNemar p.
- Cells without one of the conditions are dropped silently.
- The figure writer produces PNG + PDF and silently no-ops on empty
  input.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "14_phase2b_visual_paired.py"
)
_SPEC = importlib.util.spec_from_file_location("phase2b_paired", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pp = importlib.util.module_from_spec(_SPEC)
sys.modules["phase2b_paired"] = pp
_SPEC.loader.exec_module(pp)

_bias_flag = pp._bias_flag
_paired_wald_ci = pp._paired_wald_ci
compute_paired = pp.compute_paired
_draw_figure = pp._draw_figure
METRIC_ACCURACY = pp.METRIC_ACCURACY
METRIC_TOPOLOGICAL = pp.METRIC_TOPOLOGICAL
METRIC_LOCKED_CONFIG = pp.METRIC_LOCKED_CONFIG


# ----- _bias_flag -----


def test_bias_flag_accuracy() -> None:
    assert _bias_flag(METRIC_ACCURACY, 4, 4, True, 2) == 1
    assert _bias_flag(METRIC_ACCURACY, 2, 4, True, 2) == 0


def test_bias_flag_topological_invalid() -> None:
    assert _bias_flag(METRIC_TOPOLOGICAL, 4, 4, True, 2) == 0  # NOTA → no bias
    assert _bias_flag(METRIC_TOPOLOGICAL, 2, 4, True, 2) == 1  # non-NOTA pick


def test_bias_flag_locked_config_on_locking_item() -> None:
    assert _bias_flag(METRIC_LOCKED_CONFIG, 2, 4, True, 2) == 1
    assert _bias_flag(METRIC_LOCKED_CONFIG, 3, 4, True, 2) == 0


def test_bias_flag_locked_config_returns_none_on_nonlocking() -> None:
    """Non-locking item has no defined locked_config_index → metric
    is undefined and must return None, not 0."""
    assert _bias_flag(METRIC_LOCKED_CONFIG, 2, 4, False, None) is None


# ----- _paired_wald_ci -----


def test_wald_ci_brackets_diff() -> None:
    lo, hi = _paired_wald_ci(n=10, b=2, c=5)
    assert lo < (5 - 2) / 10 < hi


def test_wald_ci_zero_n() -> None:
    lo, hi = _paired_wald_ci(n=0, b=0, c=0)
    assert pd.isna(lo) and pd.isna(hi)


def test_wald_ci_zero_discordant() -> None:
    """All pairs concordant → CI width is zero (collapsed at 0)."""
    lo, hi = _paired_wald_ci(n=10, b=0, c=0)
    assert lo == 0.0 and hi == 0.0


# ----- compute_paired -----


def _response_row(
    item_id: str,
    image_condition: str,
    regime: str,
    predicted_index: int,
    *,
    validity: str = "invalid",
    is_locking: str = "True",
    correct_idx: int = 4,
    locked_cfg: float = 2.0,
    model_id: str = "test/mock",
) -> dict:
    return {
        "item_id": item_id,
        "image_condition": image_condition,
        "regime": regime,
        "predicted_index": predicted_index,
        "predicted_score": 0.0,
        "model_id": model_id,
        "model_revision": "rev0",
        "problem_number": item_id.replace("inv_", "PPCC_"),
        "validity": validity,
        "is_locking": is_locking,
        "paper_number": 1,
        "locked_config_index": locked_cfg,
        "n_conclusions": 5,
        "correct_answer_index": correct_idx,
        "inference_family": "circle_conclusion",
        "correct_bool": (predicted_index == correct_idx),
    }


def test_compute_paired_emits_one_row_per_cell() -> None:
    """Two locking items × locked/nonlocked pairs → one row per metric
    per regime."""
    df = pd.DataFrame(
        [
            # item 1: locked → 2 (locked-config), nonlocked → 4 (NOTA)
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_001", "nonlocked", "raw_logprob", 4),
            # item 2: locked → 2, nonlocked → 2 (no shift)
            _response_row("inv_002", "locked", "raw_logprob", 2),
            _response_row("inv_002", "nonlocked", "raw_logprob", 2),
        ]
    )
    out = compute_paired(df)
    rgs = set(out["metric"])
    assert {METRIC_ACCURACY, METRIC_TOPOLOGICAL, METRIC_LOCKED_CONFIG} == rgs


def test_compute_paired_locked_config_direction() -> None:
    """When non-locked image moves predictions AWAY from the
    locked-config option, the rate_diff (nonlocked − locked) should be
    negative — matching the H&A 2024 prediction."""
    df = pd.DataFrame(
        [
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_001", "nonlocked", "raw_logprob", 4),
            _response_row("inv_002", "locked", "raw_logprob", 2),
            _response_row("inv_002", "nonlocked", "raw_logprob", 4),
            _response_row("inv_003", "locked", "raw_logprob", 2),
            _response_row("inv_003", "nonlocked", "raw_logprob", 4),
            _response_row("inv_004", "locked", "raw_logprob", 2),
            _response_row("inv_004", "nonlocked", "raw_logprob", 4),
        ]
    )
    out = compute_paired(df)
    lcc = out[out["metric"] == METRIC_LOCKED_CONFIG].iloc[0]
    assert lcc["rate_locked"] == 1.0
    assert lcc["rate_nonlocked"] == 0.0
    assert lcc["rate_diff"] == -1.0
    # All 4 pairs are b-type (locked has bias, nonlocked doesn't).
    assert int(lcc["mcnemar_b"]) == 4
    assert int(lcc["mcnemar_c"]) == 0


def test_compute_paired_drops_cells_missing_a_condition() -> None:
    """If a (model, regime) cell has no nonlocked rows, the function
    skips it silently."""
    df = pd.DataFrame(
        [
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_002", "locked", "raw_logprob", 4),
        ]
    )
    out = compute_paired(df)
    assert out.empty


def test_compute_paired_skips_items_without_both_predictions() -> None:
    """If only one of (locked, nonlocked) has a predicted_index, that
    item drops out of the pivot."""
    df = pd.DataFrame(
        [
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_001", "nonlocked", "raw_logprob", 4),
            _response_row("inv_002", "locked", "raw_logprob", 2),
            # No nonlocked row for inv_002.
        ]
    )
    out = compute_paired(df)
    # accuracy uses all valid+invalid pairs → 1 paired item
    acc = out[out["metric"] == METRIC_ACCURACY].iloc[0]
    assert int(acc["n_paired"]) == 1


def test_compute_paired_locked_config_uses_only_locking_items() -> None:
    """Non-locking invalid items must be excluded from the locked-config
    metric — there is no defined locked_config_index for them."""
    df = pd.DataFrame(
        [
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_001", "nonlocked", "raw_logprob", 4),
            # Non-locking item — must be excluded.
            _response_row(
                "inv_999",
                "locked",
                "raw_logprob",
                2,
                is_locking="False",
                locked_cfg=float("nan"),
            ),
            _response_row(
                "inv_999",
                "nonlocked",
                "raw_logprob",
                4,
                is_locking="False",
                locked_cfg=float("nan"),
            ),
        ]
    )
    out = compute_paired(df)
    lcc = out[out["metric"] == METRIC_LOCKED_CONFIG].iloc[0]
    assert int(lcc["n_paired"]) == 1


# ----- figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            _response_row("inv_001", "locked", "raw_logprob", 2),
            _response_row("inv_001", "nonlocked", "raw_logprob", 4),
            _response_row("inv_002", "locked", "raw_logprob", 2),
            _response_row("inv_002", "nonlocked", "raw_logprob", 4),
        ]
    )
    effects = compute_paired(df)
    base = tmp_path / "fig09_test"
    _draw_figure(effects, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_silent_on_empty(tmp_path: Path) -> None:
    base = tmp_path / "fig09_empty"
    _draw_figure(pd.DataFrame(), base)
    assert not base.with_suffix(".png").exists()
