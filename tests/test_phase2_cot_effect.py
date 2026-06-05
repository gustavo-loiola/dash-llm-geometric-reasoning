"""
tests/test_phase2_cot_effect.py

Unit tests for ``src.08_phase2_cot_effect``: H2 paired analysis of the
CoT effect on the locking-property and topological-commitment metrics.

Covers:

- McNemar exact two-sided p-value for textbook inputs.
- ``compute_cot_effect`` pairs the same item across both conditions
  and computes the rate difference, Wald CI, and the McNemar counts.
- A pre-paired ``(no_cot, cot)`` simulation where CoT removes the
  bias on a known fraction of items recovers the right ``rate_diff``
  and a significant ``mcnemar_p_value``.
- Single-condition input (``no_cot`` only) yields an empty table.
- Containment metric is suppressed on point-conclusion items.
- Drawing the forest plot writes PNG and PDF without error.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "08_phase2_cot_effect.py"
)
_SPEC = importlib.util.spec_from_file_location("phase2_cot_effect", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
phase2_cot_effect = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(phase2_cot_effect)

compute_cot_effect = phase2_cot_effect.compute_cot_effect
_mcnemar_exact_p = phase2_cot_effect._mcnemar_exact_p
_paired_wald_ci = phase2_cot_effect._paired_wald_ci
_draw_figure = phase2_cot_effect._draw_figure
METRIC_CONTAINMENT = phase2_cot_effect.METRIC_CONTAINMENT
METRIC_TOPOLOGICAL = phase2_cot_effect.METRIC_TOPOLOGICAL


def _row(
    item_id: str,
    cot_condition: str,
    predicted_index: int,
    family: str = "circle_conclusion",
    n_conclusions: int = 5,
    correct_index: int = 4,
    regime: str = "raw_logprob",
    model_id: str = "test/mock",
) -> dict:
    return {
        "item_id": item_id,
        "model_id": model_id,
        "regime": regime,
        "cot_condition": cot_condition,
        "validity": "invalid",
        "inference_family": family,
        "n_conclusions": n_conclusions,
        "correct_answer_index": correct_index,
        "predicted_index": predicted_index,
        "predicted_letter": "abcde"[predicted_index],
        "correct_bool": predicted_index == correct_index,
    }


# ----- McNemar p -----


def test_mcnemar_zero_discordant_returns_one() -> None:
    assert _mcnemar_exact_p(0, 0) == 1.0


def test_mcnemar_all_same_direction_is_low() -> None:
    """10 items flipped from biased→unbiased, 0 the other way: strongly
    significant against H0."""
    p = _mcnemar_exact_p(10, 0)
    assert p < 0.01


def test_mcnemar_balanced_flips_is_one() -> None:
    """Equal flips in both directions → no evidence against H0."""
    assert _mcnemar_exact_p(5, 5) == 1.0


# ----- _paired_wald_ci -----


def test_paired_wald_ci_brackets_difference() -> None:
    """A 10-item paired sample with rates 0.8 and 0.5 (b=4 lose, c=1 gain)
    should yield a CI that contains the observed difference."""
    p_no, p_yes = 0.8, 0.5
    lo, hi = _paired_wald_ci(p_no_cot=p_no, p_cot=p_yes, b=4, c=1, n=10)
    assert lo <= (p_yes - p_no) <= hi


def test_paired_wald_ci_empty_returns_nan() -> None:
    lo, hi = _paired_wald_ci(p_no_cot=0.0, p_cot=0.0, b=0, c=0, n=0)
    assert pd.isna(lo) and pd.isna(hi)


# ----- compute_cot_effect -----


def test_cot_effect_pairs_items_and_recovers_rate_diff() -> None:
    """
    Construct 10 invalid circle-conclusion items where:
    - Under no_cot, every item is a containment pick (index 0) → rate=1.
    - Under cot, 6 items flip to NOTA (index 4); 4 stay containment.

    So rate_cot = 0.4, rate_no_cot = 1.0, rate_diff = -0.6,
    mcnemar_b = 6 (lost bias), mcnemar_c = 0 (gained), p very small.
    """
    rows = []
    for i in range(10):
        rows.append(_row(f"inv_{i:03d}", "no_cot", predicted_index=0))
        rows.append(
            _row(
                f"inv_{i:03d}",
                "cot",
                predicted_index=4 if i < 6 else 0,
            )
        )
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    assert not effects.empty
    cont = effects[effects["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert int(cont["n_paired"]) == 10
    assert cont["rate_no_cot"] == 1.0
    assert cont["rate_cot"] == 0.4
    assert abs(cont["rate_diff"] - (-0.6)) < 1e-12
    assert int(cont["mcnemar_b"]) == 6
    assert int(cont["mcnemar_c"]) == 0
    assert cont["mcnemar_p_value"] < 0.05


def test_cot_effect_zero_when_predictions_identical() -> None:
    """If a model picks identically under both conditions, rate_diff=0
    and the McNemar p-value is 1.0 (no discordance)."""
    rows = []
    for i in range(8):
        rows.append(_row(f"inv_{i:03d}", "no_cot", predicted_index=0))
        rows.append(_row(f"inv_{i:03d}", "cot", predicted_index=0))
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    cont = effects[effects["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert cont["rate_diff"] == 0.0
    assert cont["mcnemar_p_value"] == 1.0


def test_cot_effect_drops_unpaired_items() -> None:
    """An item that only appears under one condition isn't included in
    the paired n."""
    rows = [
        _row("inv_001", "no_cot", predicted_index=0),
        _row("inv_001", "cot", predicted_index=4),
        _row("inv_002", "no_cot", predicted_index=0),  # no CoT pair
    ]
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    cont = effects[effects["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert int(cont["n_paired"]) == 1


def test_cot_effect_single_condition_returns_empty() -> None:
    """Without both conditions present, the table is empty."""
    rows = [
        _row("inv_001", "no_cot", predicted_index=0),
        _row("inv_002", "no_cot", predicted_index=1),
    ]
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    assert effects.empty


def test_cot_effect_missing_column_returns_empty() -> None:
    """A responses DataFrame without ``cot_condition`` cannot do H2."""
    rows = [_row("inv_001", "no_cot", predicted_index=0)]
    df = pd.DataFrame(rows).drop(columns=["cot_condition"])
    effects = compute_cot_effect(df)
    assert effects.empty


def test_containment_suppressed_on_point_family() -> None:
    """``containment_commitment`` is family-specific (circle-conclusion);
    point-conclusion items only get the topological row."""
    rows = []
    for i in range(6):
        rows.append(
            _row(
                f"inv_p_{i:03d}",
                "no_cot",
                predicted_index=i % 3,
                family="point_conclusion",
                n_conclusions=4,
                correct_index=3,
            )
        )
        rows.append(
            _row(
                f"inv_p_{i:03d}",
                "cot",
                predicted_index=i % 3,
                family="point_conclusion",
                n_conclusions=4,
                correct_index=3,
            )
        )
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    assert (effects["metric"] == METRIC_CONTAINMENT).sum() == 0
    assert (effects["metric"] == METRIC_TOPOLOGICAL).sum() == 1


# ----- _draw_figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    rows = []
    for model_id in ("test/modelA", "test/modelB"):
        for i in range(10):
            rows.append(
                _row(
                    f"inv_{i:03d}",
                    "no_cot",
                    predicted_index=0,
                    model_id=model_id,
                )
            )
            rows.append(
                _row(
                    f"inv_{i:03d}",
                    "cot",
                    predicted_index=4 if i < 5 else 0,
                    model_id=model_id,
                )
            )
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    base = tmp_path / "fig06_test"
    _draw_figure(effects, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_silent_on_empty(tmp_path: Path) -> None:
    base = tmp_path / "fig06_empty"
    _draw_figure(pd.DataFrame(), base)
    assert not base.with_suffix(".png").exists()


def test_bias_flag_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        phase2_cot_effect._bias_flag("not_a_metric", 0, 4)


# ----- locked_config_commitment metric in the paired H2 analysis -----


METRIC_LOCKED_CONFIG = phase2_cot_effect.METRIC_LOCKED_CONFIG


def _locked_row(
    item_id: str,
    cot_condition: str,
    predicted_index: int,
    *,
    locked_config_index: int = 2,
    model_id: str = "test/mock",
) -> dict:
    r = _row(
        item_id,
        cot_condition,
        predicted_index,
        family="circle_conclusion",
        n_conclusions=5,
        correct_index=4,
        regime="raw_logprob",
        model_id=model_id,
    )
    r["is_locking"] = "True"
    r["locked_config_index"] = locked_config_index
    return r


def test_bias_flag_locked_config_requires_index() -> None:
    with pytest.raises(ValueError, match="locked_config_index"):
        phase2_cot_effect._bias_flag(METRIC_LOCKED_CONFIG, 2, 4)


def test_locked_config_paired_analysis_recovers_known_rate_diff() -> None:
    """7 items all with locked_config=2. Under no_cot every prediction
    is 2 (rate=1.0); under cot 4 flip to 4 (rate=3/7). rate_diff =
    -4/7. mcnemar_b=4 (lost bias), c=0, p < 0.05."""
    rows = []
    for i in range(7):
        rows.append(_locked_row(f"inv_{i:03d}", "no_cot", predicted_index=2))
        rows.append(
            _locked_row(
                f"inv_{i:03d}",
                "cot",
                predicted_index=4 if i < 4 else 2,
            )
        )
    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    locked = effects[effects["metric"] == METRIC_LOCKED_CONFIG]
    assert len(locked) == 1
    row = locked.iloc[0]
    assert int(row["n_paired"]) == 7
    assert row["rate_no_cot"] == 1.0
    assert abs(row["rate_cot"] - 3 / 7) < 1e-12
    assert abs(row["rate_diff"] - (-4 / 7)) < 1e-12
    assert int(row["mcnemar_b"]) == 4
    assert int(row["mcnemar_c"]) == 0
    # Exact McNemar at b+c=4 in one direction: P(X=0 | n=4, p=0.5)
    # two-sided = 2/16 = 0.125. We just check it's in the small-N
    # plausible range; the locked-config metric has at most N=10
    # paired items inherently, so power against H0 is limited.
    assert row["mcnemar_p_value"] <= 0.125 + 1e-9


def test_locked_config_paired_analysis_skips_non_locking_items() -> None:
    """Items without locked_config_index (non-locking invalid items)
    must be dropped from the locked-config paired cell, even if they
    appear in the containment / topological cells."""
    rows = []
    # Locking item with locked_config_index=2.
    rows.append(_locked_row("inv_lock", "no_cot", predicted_index=2))
    rows.append(_locked_row("inv_lock", "cot", predicted_index=4))
    # Non-locking invalid item: should NOT contribute to locked-config.
    r1 = _row("inv_nonlock", "no_cot", predicted_index=2)
    r2 = _row("inv_nonlock", "cot", predicted_index=4)
    r1["is_locking"] = "False"
    r2["is_locking"] = "False"
    r1["locked_config_index"] = None
    r2["locked_config_index"] = None
    rows.extend([r1, r2])

    df = pd.DataFrame(rows)
    effects = compute_cot_effect(df)
    locked = effects[effects["metric"] == METRIC_LOCKED_CONFIG]
    assert len(locked) == 1
    assert int(locked.iloc[0]["n_paired"]) == 1
    # Containment cell still includes both items.
    cont = effects[effects["metric"] == "containment_commitment"]
    assert int(cont.iloc[0]["n_paired"]) == 2
