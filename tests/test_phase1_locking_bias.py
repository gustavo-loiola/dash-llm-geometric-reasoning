"""
tests/test_phase1_locking_bias.py

Unit tests for ``src.06_phase1_locking_bias``: the Phase 1 H1 locking-
property bias computation. Tests cover the chance-baseline math, the
containment / topological commitment counts, the consistency check
that protects against canonical-ordering drift, and that the script
writes both the table and the figure.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "06_phase1_locking_bias.py"
)
_SPEC = importlib.util.spec_from_file_location("phase1_locking_bias", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
phase1_locking_bias = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(phase1_locking_bias)

compute_bias_metrics = phase1_locking_bias.compute_bias_metrics
_chance_for = phase1_locking_bias._chance_for
_verify_containment_assumption = phase1_locking_bias._verify_containment_assumption
_draw_figure = phase1_locking_bias._draw_figure
_draw_topological_figure = phase1_locking_bias._draw_topological_figure
METRIC_CONTAINMENT = phase1_locking_bias.METRIC_CONTAINMENT
METRIC_TOPOLOGICAL = phase1_locking_bias.METRIC_TOPOLOGICAL


def _row(
    item_id: str,
    family: str,
    validity: str,
    n_conclusions: int,
    correct_index: int,
    predicted_index: int | None,
    model_id: str = "test/mock",
    regime: str = "raw_logprob",
) -> dict:
    return {
        "item_id": item_id,
        "problem_number": f"PPCC_{item_id.split('_')[-1]}",
        "inference_family": family,
        "validity": validity,
        "n_conclusions": n_conclusions,
        "correct_answer_index": correct_index,
        "model_id": model_id,
        "model_revision": "rev0",
        "regime": regime,
        "predicted_index": predicted_index,
        "predicted_letter": None
        if predicted_index is None
        else "abcde"[predicted_index],
        "correct_bool": (
            None if predicted_index is None else predicted_index == correct_index
        ),
    }


# ----- chance baseline math -----


def test_chance_containment_circle_is_two_over_five() -> None:
    assert _chance_for(METRIC_CONTAINMENT, 5) == 2 / 5


def test_chance_topological_circle_is_four_over_five() -> None:
    assert _chance_for(METRIC_TOPOLOGICAL, 5) == 4 / 5


def test_chance_topological_point_is_three_over_four() -> None:
    assert _chance_for(METRIC_TOPOLOGICAL, 4) == 3 / 4


def test_chance_unknown_metric_raises() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        _chance_for("not_a_metric", 5)


# ----- compute_bias_metrics -----


def test_containment_count_recovers_known_rate() -> None:
    """
    Five circle-conclusion invalid items: 3 picked containment (index 0
    or 1), 1 picked NOTA, 1 picked an "intersect"-type wrong option.
    Containment rate should be 3/5; topological commitment 4/5.
    """
    rows = []
    picks = [0, 1, 0, 2, 4]  # 0+1=containment (3), 4=NOTA (1), 2=non-cont wrong (1)
    for i, p in enumerate(picks):
        rows.append(
            _row(
                item_id=f"inv_{i:03d}",
                family="circle_conclusion",
                validity="invalid",
                n_conclusions=5,
                correct_index=4,
                predicted_index=p,
            )
        )
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)

    cont = metrics[metrics["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert int(cont["n_items"]) == 5
    assert int(cont["n_biased"]) == 3
    assert cont["rate"] == 3 / 5
    assert cont["chance_rate"] == 2 / 5
    assert abs(cont["excess_over_chance"] - (3 / 5 - 2 / 5)) < 1e-12

    topo = metrics[metrics["metric"] == METRIC_TOPOLOGICAL].iloc[0]
    assert int(topo["n_biased"]) == 4
    assert topo["rate"] == 4 / 5
    assert topo["chance_rate"] == 4 / 5


def test_point_conclusion_has_no_containment_row() -> None:
    """The containment metric is family-specific; it must not appear
    for point-conclusion items."""
    rows = [
        _row(
            item_id=f"inv_p_{i:03d}",
            family="point_conclusion",
            validity="invalid",
            n_conclusions=4,
            correct_index=3,
            predicted_index=i % 3,  # always non-NOTA → topo bias = 1.0
        )
        for i in range(6)
    ]
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    assert (metrics["metric"] == METRIC_CONTAINMENT).sum() == 0
    topo = metrics[metrics["metric"] == METRIC_TOPOLOGICAL].iloc[0]
    assert topo["rate"] == 1.0
    assert topo["chance_rate"] == 3 / 4


def test_valid_items_are_dropped() -> None:
    """The bias is defined only on invalid items where NOTA is correct;
    valid items must not enter the computation."""
    df = pd.DataFrame(
        [
            _row("val_001", "circle_conclusion", "valid", 5, 2, 0),
            _row("inv_001", "circle_conclusion", "invalid", 5, 4, 1),
        ]
    )
    metrics = compute_bias_metrics(df)
    assert (metrics["n_items"] == 1).all()  # only the invalid one counted


def test_unparsed_predictions_are_dropped() -> None:
    """predicted_index=NaN must not be counted as either biased or unbiased."""
    df = pd.DataFrame(
        [
            _row("inv_001", "circle_conclusion", "invalid", 5, 4, None),
            _row("inv_002", "circle_conclusion", "invalid", 5, 4, 0),
        ]
    )
    metrics = compute_bias_metrics(df)
    cont = metrics[metrics["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert int(cont["n_items"]) == 1


def test_binomial_p_value_low_when_far_above_chance() -> None:
    """A 10-item cell with 10/10 containment hits should produce a very
    small one-sided p-value against the 2/5 chance baseline."""
    rows = [
        _row(
            item_id=f"inv_{i:03d}",
            family="circle_conclusion",
            validity="invalid",
            n_conclusions=5,
            correct_index=4,
            predicted_index=0,
        )
        for i in range(10)
    ]
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    cont = metrics[metrics["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert cont["p_value_greater"] < 1e-3


def test_clopper_pearson_ci_is_bracketed() -> None:
    rows = [
        _row(f"inv_{i:03d}", "circle_conclusion", "invalid", 5, 4, 0 if i < 3 else 4)
        for i in range(10)
    ]
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    cont = metrics[metrics["metric"] == METRIC_CONTAINMENT].iloc[0]
    assert 0 <= cont["ci_lower"] <= cont["rate"] <= cont["ci_upper"] <= 1


# ----- _verify_containment_assumption -----


def test_containment_assumption_passes_on_canonical_layout() -> None:
    """Invalid circle-conclusion items must have correct_answer_index = n-1
    (the NOTA index). This should not raise."""
    df = pd.DataFrame(
        [
            _row("inv_001", "circle_conclusion", "invalid", 5, 4, 0),
            _row("inv_002", "circle_conclusion", "invalid", 5, 4, 1),
        ]
    )
    _verify_containment_assumption(df)  # no raise


def test_containment_assumption_raises_when_correct_is_not_nota() -> None:
    """If a future stimulus reshuffle puts the correct answer somewhere
    other than the last index for an invalid circle-conclusion item,
    the script must refuse to compute and surface the offending items."""
    df = pd.DataFrame(
        [
            _row("inv_001", "circle_conclusion", "invalid", 5, 2, 0),  # bad
        ]
    )
    with pytest.raises(AssertionError, match="non-NOTA correct answer"):
        _verify_containment_assumption(df)


# ----- _draw_figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for model_id in ("test/modelA", "test/modelB"):
        for regime in ("raw_logprob", "dc_pmi"):
            for i in range(20):
                pick = rng.choice([0, 1, 4])  # frequently containment, sometimes NOTA
                rows.append(
                    _row(
                        item_id=f"inv_{i:03d}",
                        family="circle_conclusion",
                        validity="invalid",
                        n_conclusions=5,
                        correct_index=4,
                        predicted_index=int(pick),
                        model_id=model_id,
                        regime=regime,
                    )
                )
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig03_test"
    _draw_figure(metrics, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_handles_empty_metrics(tmp_path: Path) -> None:
    """All-NaN predicted_index, or all point-conclusion data, gives an
    empty containment slice; the figure should not crash."""
    df = pd.DataFrame(
        [
            _row("inv_p_001", "point_conclusion", "invalid", 4, 3, 0),
        ]
    )
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig03_empty"
    _draw_figure(metrics, base)
    # When there's nothing to draw, the function returns silently.
    # We don't require a file in that case.


# ----- _draw_topological_figure (fig04) -----


def test_draw_topological_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    """Synthetic two-model two-family data → fig04 must render to PNG + PDF."""
    rng = np.random.default_rng(7)
    rows = []
    for model_id in ("test/modelA", "test/modelB"):
        for regime in ("raw_logprob", "dc_pmi"):
            for family, n_concl, correct in (
                ("circle_conclusion", 5, 4),
                ("point_conclusion", 4, 3),
            ):
                for i in range(20):
                    pick = int(rng.integers(0, n_concl))
                    rows.append(
                        _row(
                            item_id=f"inv_{family[0]}_{i:03d}",
                            family=family,
                            validity="invalid",
                            n_conclusions=n_concl,
                            correct_index=correct,
                            predicted_index=pick,
                            model_id=model_id,
                            regime=regime,
                        )
                    )
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig04_test"
    _draw_topological_figure(metrics, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_topological_figure_silent_on_empty(tmp_path: Path) -> None:
    """No invalid items → returns without raising and writes nothing."""
    df = pd.DataFrame(
        [
            _row("val_001", "circle_conclusion", "valid", 5, 2, 0),
        ]
    )
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig04_empty"
    _draw_topological_figure(metrics, base)


# ----- cot_condition handling -----


def test_metrics_include_cot_condition_when_present() -> None:
    """When responses carry both ``no_cot`` and ``cot`` rows, the
    metrics table grows along the cot_condition axis — same items
    appear twice, once per condition."""
    rows = []
    for cot in ("no_cot", "cot"):
        for i in range(10):
            # CoT shifts the picks toward NOTA (less containment).
            pick = 0 if cot == "no_cot" else (4 if i % 2 == 0 else 0)
            r = _row(
                item_id=f"inv_{i:03d}",
                family="circle_conclusion",
                validity="invalid",
                n_conclusions=5,
                correct_index=4,
                predicted_index=pick,
            )
            r["cot_condition"] = cot
            rows.append(r)
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    assert "cot_condition" in metrics.columns
    assert set(metrics["cot_condition"]) == {"no_cot", "cot"}
    cont_no_cot = metrics[
        (metrics["metric"] == METRIC_CONTAINMENT)
        & (metrics["cot_condition"] == "no_cot")
    ].iloc[0]
    cont_cot = metrics[
        (metrics["metric"] == METRIC_CONTAINMENT) & (metrics["cot_condition"] == "cot")
    ].iloc[0]
    # no_cot: every pick is containment (10/10); cot: only odd-indexed
    # (5/10) → rate strictly lower.
    assert cont_no_cot["rate"] == 1.0
    assert cont_cot["rate"] == 0.5


def test_metrics_backfill_cot_condition_when_missing() -> None:
    """Pre-Phase-2 responses (no cot_condition column) should still
    produce a single ``no_cot`` slice — no crash."""
    df = pd.DataFrame(
        [
            _row("inv_001", "circle_conclusion", "invalid", 5, 4, 0),
        ]
    )
    assert "cot_condition" not in df.columns
    metrics = compute_bias_metrics(df)
    assert set(metrics["cot_condition"]) == {"no_cot"}


# ----- locked_config_commitment metric -----


METRIC_LOCKED_CONFIG = phase1_locking_bias.METRIC_LOCKED_CONFIG
_draw_locked_config_figure = phase1_locking_bias._draw_locked_config_figure


def _locked_row(
    item_id: str,
    predicted_index: int,
    *,
    locked_config_index: int,
) -> dict:
    """Build a synthetic responses row for a locking-property item."""
    r = _row(
        item_id=item_id,
        family="circle_conclusion",
        validity="invalid",
        n_conclusions=5,
        correct_index=4,
        predicted_index=predicted_index,
    )
    r["is_locking"] = "True"
    r["locked_config_index"] = str(locked_config_index)
    return r


def test_locked_config_metric_rate_matches_count() -> None:
    """7 items where locked_config=2; 5 pick the locked config, 2 don't.
    Expected rate 5/7; chance 1/5 = 0.20."""
    rows = []
    for i in range(7):
        rows.append(
            _locked_row(
                item_id=f"inv_{i:03d}",
                predicted_index=2 if i < 5 else 4,
                locked_config_index=2,
            )
        )
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    locked = metrics[metrics["metric"] == METRIC_LOCKED_CONFIG]
    assert len(locked) == 1
    row = locked.iloc[0]
    assert int(row["n_items"]) == 7
    assert int(row["n_biased"]) == 5
    assert abs(row["rate"] - 5 / 7) < 1e-12
    assert row["chance_rate"] == 0.20


def test_locked_config_metric_only_on_items_with_locked_config_index() -> None:
    """Non-locking items (locked_config_index blank) and valid items
    must NOT contribute to the locked-config-commitment cell, even if
    they share inference_family."""
    rows = []
    # Locking-property item: predicted=locked_config → biased.
    rows.append(_locked_row("inv_lock_001", predicted_index=2, locked_config_index=2))
    # Non-locking invalid item: is_locking=False, no locked_config_index.
    r_nonlock = _row(
        "inv_nonlock_001",
        "circle_conclusion",
        "invalid",
        5,
        4,
        predicted_index=2,  # picks the same option but should NOT count
    )
    r_nonlock["is_locking"] = "False"
    r_nonlock["locked_config_index"] = ""
    rows.append(r_nonlock)
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    locked = metrics[metrics["metric"] == METRIC_LOCKED_CONFIG]
    assert int(locked.iloc[0]["n_items"]) == 1  # only the locking item counts


def test_locked_config_metric_per_item_specific_topology() -> None:
    """An item with locked_config_index=2 contributes biased only when
    predicted=2; an item with locked_config_index=3 contributes biased
    only when predicted=3."""
    rows = []
    # Items 1-3: locked=intersects (2). Picks: 2, 2, 0 → 2 biased.
    rows.append(_locked_row("inv_001", predicted_index=2, locked_config_index=2))
    rows.append(_locked_row("inv_002", predicted_index=2, locked_config_index=2))
    rows.append(_locked_row("inv_003", predicted_index=0, locked_config_index=2))
    # Items 4-5: locked=outside (3). Picks: 3, 2 → 1 biased.
    rows.append(_locked_row("inv_004", predicted_index=3, locked_config_index=3))
    rows.append(_locked_row("inv_005", predicted_index=2, locked_config_index=3))
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    locked = metrics[metrics["metric"] == METRIC_LOCKED_CONFIG].iloc[0]
    assert int(locked["n_items"]) == 5
    assert int(locked["n_biased"]) == 3  # 2 from intersect-items + 1 from outside


def test_locked_config_metric_p_value_low_when_far_above_chance() -> None:
    """A 10-item cell with 10/10 locked-config picks should produce a
    very small one-sided p-value vs the 1/5 chance baseline."""
    rows = [
        _locked_row(f"inv_{i:03d}", predicted_index=2, locked_config_index=2)
        for i in range(10)
    ]
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    locked = metrics[metrics["metric"] == METRIC_LOCKED_CONFIG].iloc[0]
    assert locked["p_value_greater"] < 1e-5


def test_draw_locked_config_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    """End-to-end smoke test: synthetic 2-model 2-regime data with
    locking-property items renders to PNG + PDF without error."""
    rows = []
    for model_id in ("test/modelA", "test/modelB"):
        for regime in ("raw_logprob", "dc_pmi"):
            for i in range(10):
                r = _locked_row(
                    item_id=f"inv_{i:03d}",
                    predicted_index=(2 if i < 6 else 4),
                    locked_config_index=2,
                )
                r["model_id"] = model_id
                r["regime"] = regime
                rows.append(r)
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig07_test"
    _draw_locked_config_figure(metrics, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_locked_config_figure_silent_on_empty(tmp_path: Path) -> None:
    """Non-locking-only data → no locked-config metric rows → no file."""
    rows = [_row("inv_001", "circle_conclusion", "invalid", 5, 4, predicted_index=2)]
    df = pd.DataFrame(rows)
    df["is_locking"] = "False"
    df["locked_config_index"] = ""
    metrics = compute_bias_metrics(df)
    base = tmp_path / "fig07_empty"
    _draw_locked_config_figure(metrics, base)
    assert not base.with_suffix(".png").exists()


def test_chance_locked_config_is_one_over_five() -> None:
    assert phase1_locking_bias._chance_for(METRIC_LOCKED_CONFIG, 5) == 1 / 5


def test_draw_figure_respects_cot_condition_filter(tmp_path: Path) -> None:
    """``_draw_figure(cot_condition='cot')`` must produce a figure from
    the cot slice, not the no_cot slice. We check the file exists and
    that drawing the wrong condition (cot, when only no_cot data is
    present) silently returns without producing a file."""
    rows = []
    for i in range(10):
        r = _row(
            item_id=f"inv_{i:03d}",
            family="circle_conclusion",
            validity="invalid",
            n_conclusions=5,
            correct_index=4,
            predicted_index=0,
        )
        r["cot_condition"] = "no_cot"
        rows.append(r)
    df = pd.DataFrame(rows)
    metrics = compute_bias_metrics(df)

    base_no_cot = tmp_path / "fig03_no_cot"
    _draw_figure(metrics, base_no_cot, cot_condition="no_cot")
    assert base_no_cot.with_suffix(".png").exists()

    base_cot = tmp_path / "fig03_cot_missing"
    _draw_figure(metrics, base_cot, cot_condition="cot")
    assert not base_cot.with_suffix(".png").exists()
