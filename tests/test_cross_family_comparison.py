"""
tests/test_cross_family_comparison.py

Tests for ``src.15_cross_family_comparison``: the completeness gate, the
table slicing, the short model label, and the figure writer.

Covered:

- ``select_complete_models`` keeps full-coverage models and drops
  partial ones, respects ``min_fraction``, and validates its argument.
- ``build_comparison_table`` keeps only the requested models / CoT
  slice / circle-conclusion family / two locking metrics.
- ``_short_model_label`` strips the org prefix and instruct/it suffix.
- ``_draw_figure`` writes PNG + PDF and silently no-ops on empty input.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "15_cross_family_comparison.py"
)
_SPEC = importlib.util.spec_from_file_location("cross_family", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cf = importlib.util.module_from_spec(_SPEC)
sys.modules["cross_family"] = cf
_SPEC.loader.exec_module(cf)

select_complete_models = cf.select_complete_models
build_comparison_table = cf.build_comparison_table
_short_model_label = cf._short_model_label
_draw_figure = cf._draw_figure
METRIC_CONTAINMENT = cf.METRIC_CONTAINMENT
METRIC_LOCKED_CONFIG = cf.METRIC_LOCKED_CONFIG


# ----- fixtures -----


def _responses(
    *,
    full_models: list[str],
    partial: dict[str, int],
    n_full: int = 10,
) -> pd.DataFrame:
    """Synthesize a responses frame.

    ``full_models`` each get a prediction on all ``n_full`` items in
    every regime; ``partial`` maps model_id -> how many items it covers
    in raw_logprob. The full item set is ``n_full`` distinct ids.
    """
    rows: list[dict] = []
    item_ids = [f"inv_{i:03d}" for i in range(n_full)]
    regimes = ["verbalized_fc", "raw_logprob", "dc_pmi"]
    for model_id in full_models:
        for item_id in item_ids:
            for regime in regimes:
                rows.append(
                    {
                        "item_id": item_id,
                        "model_id": model_id,
                        "regime": regime,
                        "cot_condition": "no_cot",
                        "predicted_index": 0,
                    }
                )
    for model_id, n_cov in partial.items():
        # Ensure the full item set still spans n_full ids by reusing the
        # same item_ids; the partial model just covers the first n_cov.
        for item_id in item_ids[:n_cov]:
            for regime in regimes:
                rows.append(
                    {
                        "item_id": item_id,
                        "model_id": model_id,
                        "regime": regime,
                        "cot_condition": "no_cot",
                        "predicted_index": 0,
                    }
                )
    return pd.DataFrame(rows)


def _bias_table(models: list[str]) -> pd.DataFrame:
    """Synthesize a table02-shaped frame for the given models."""
    rows: list[dict] = []
    for model_id in models:
        for regime in ("verbalized_fc", "raw_logprob", "dc_pmi"):
            for metric, chance in (
                (METRIC_CONTAINMENT, 0.40),
                (METRIC_LOCKED_CONFIG, 0.20),
                ("topological_commitment", 0.80),
            ):
                rows.append(
                    {
                        "model_id": model_id,
                        "regime": regime,
                        "cot_condition": "no_cot",
                        "inference_family": "circle_conclusion",
                        "metric": metric,
                        "n_items": 10,
                        "n_biased": 5,
                        "rate": 0.5,
                        "ci_lower": 0.3,
                        "ci_upper": 0.7,
                        "chance_rate": chance,
                        "excess_over_chance": 0.5 - chance,
                        "p_value_greater": 0.1,
                    }
                )
    return pd.DataFrame(rows)


# ----- select_complete_models -----


def test_gate_keeps_full_drops_partial() -> None:
    resp = _responses(
        full_models=["org/A", "org/B"],
        partial={"org/C": 1, "org/D": 8},
        n_full=10,
    )
    keep, full_n, coverage = select_complete_models(resp, min_fraction=0.9)
    assert full_n == 10
    assert keep == ["org/A", "org/B"]
    assert coverage["org/C"] == 1 and coverage["org/D"] == 8


def test_gate_threshold_is_inclusive() -> None:
    """A model exactly at the threshold (9/10 at 0.9) is kept."""
    resp = _responses(full_models=["org/A"], partial={"org/B": 9}, n_full=10)
    keep, _, _ = select_complete_models(resp, min_fraction=0.9)
    assert "org/B" in keep


def test_gate_uses_reference_regime_only() -> None:
    """Coverage is measured on raw_logprob; a model missing raw_logprob
    rows is treated as zero coverage even if it has verbalized rows."""
    resp = _responses(full_models=["org/A"], partial={}, n_full=10)
    resp = resp[~((resp["model_id"] == "org/A") & (resp["regime"] == "raw_logprob"))]
    keep, _, coverage = select_complete_models(resp, min_fraction=0.9)
    assert keep == []
    assert "org/A" not in coverage


def test_gate_rejects_bad_fraction() -> None:
    resp = _responses(full_models=["org/A"], partial={}, n_full=10)
    with pytest.raises(ValueError):
        select_complete_models(resp, min_fraction=0.0)
    with pytest.raises(ValueError):
        select_complete_models(resp, min_fraction=1.5)


def test_gate_missing_column_raises() -> None:
    with pytest.raises(ValueError):
        select_complete_models(pd.DataFrame({"item_id": ["x"]}))


# ----- build_comparison_table -----


def test_build_table_filters_to_kept_models_and_metrics() -> None:
    bias = _bias_table(["org/A", "org/B", "org/C"])
    out = build_comparison_table(bias, ["org/A", "org/B"])
    assert set(out["model_id"]) == {"org/A", "org/B"}
    assert set(out["metric"]) == {METRIC_CONTAINMENT, METRIC_LOCKED_CONFIG}
    # 2 models * 3 regimes * 2 metrics = 12 rows
    assert len(out) == 12


def test_build_table_drops_topological_and_other_cot() -> None:
    bias = _bias_table(["org/A", "org/B"])
    bias_cot = bias.copy()
    bias_cot["cot_condition"] = "cot"
    combined = pd.concat([bias, bias_cot], ignore_index=True)
    out = build_comparison_table(combined, ["org/A", "org/B"], cot_condition="no_cot")
    assert "topological_commitment" not in set(out["metric"])
    assert set(out["cot_condition"]) == {"no_cot"}


def test_build_table_empty_on_empty_input() -> None:
    out = build_comparison_table(pd.DataFrame(), ["org/A"])
    assert out.empty


# ----- _short_model_label -----


def test_short_label() -> None:
    assert _short_model_label("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen2.5-1.5B"
    assert _short_model_label("google/gemma-2-2b-it") == "gemma-2-2b"
    assert _short_model_label("plain") == "plain"


# ----- figure -----


def test_draw_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    bias = _bias_table(["org/A", "org/B"])
    comparison = build_comparison_table(bias, ["org/A", "org/B"])
    base = tmp_path / "fig10_test"
    _draw_figure(comparison, base)
    assert base.with_suffix(".png").exists()
    assert base.with_suffix(".pdf").exists()


def test_draw_figure_silent_on_empty(tmp_path: Path) -> None:
    base = tmp_path / "fig10_empty"
    _draw_figure(pd.DataFrame(), base)
    assert not base.with_suffix(".png").exists()
