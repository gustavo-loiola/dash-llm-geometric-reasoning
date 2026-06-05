"""
tests/test_compute_human_rates.py

Tests for ``src.09_compute_human_rates``: the per-item and cell-level
human aggregator that gates the H&A 2024 paper-validation numbers.

The headline tests rerun the aggregator end-to-end on the real human
data and check every published number from the paper (Exp 2 valid /
invalid / locking / non-locking accuracies, Exp 4 valid by group, the
paired t-test, the Exp 1↔Exp 2 replication correlation) to within
0.5 percentage points or the natural tolerance of each statistic.

Skipped automatically when the CSVs are not present locally.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from src.config import DATA_PROCESSED
from src.load_humans import (
    DEFAULT_EXP_DIR,
    apply_paper_inclusion_criteria,
    load_humans,
)

_STIMULI_CSV = DATA_PROCESSED / "stimuli_phase1.csv"
_DATA_PRESENT = (
    _STIMULI_CSV.exists()
    and (DEFAULT_EXP_DIR / "Exp1DataSet.csv").exists()
    and (DEFAULT_EXP_DIR / "Exp2DataSet.csv").exists()
    and (DEFAULT_EXP_DIR / "Exp4DataSet.csv").exists()
)

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "09_compute_human_rates.py"
)
_SPEC = importlib.util.spec_from_file_location("compute_human_rates", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
compute_human_rates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compute_human_rates)

compute_per_item_rates = compute_human_rates.compute_per_item_rates
compute_aggregates = compute_human_rates.compute_aggregates
_exp2_locking_paired_t = compute_human_rates._exp2_locking_paired_t
_exp1_exp2_replication_r = compute_human_rates._exp1_exp2_replication_r
_invalid_accuracy_range = compute_human_rates._invalid_accuracy_range

pytestmark = pytest.mark.skipif(
    not _DATA_PRESENT,
    reason="Hamami-Amalric human CSVs not present locally (gitignored).",
)


@pytest.fixture(scope="module")
def trials() -> pd.DataFrame:
    return apply_paper_inclusion_criteria(load_humans())


@pytest.fixture(scope="module")
def per_item(trials: pd.DataFrame) -> pd.DataFrame:
    return compute_per_item_rates(trials)


@pytest.fixture(scope="module")
def aggregates(trials: pd.DataFrame) -> pd.DataFrame:
    return compute_aggregates(trials)


def _cell(aggregates: pd.DataFrame, exp: int, cell: str) -> pd.Series:
    rows = aggregates[(aggregates["experiment"] == exp) & (aggregates["cell"] == cell)]
    assert len(rows) == 1, f"expected exactly one row for (Exp {exp}, {cell})"
    return rows.iloc[0]


# ----- Aggregate accuracy gates (paper-validation, ±0.5 pp tolerance) -----

_TOL_PP = 0.5


def test_exp2_valid_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 2, "valid (all)")
    assert abs(row["mean_accuracy"] * 100 - 78.0) < _TOL_PP


def test_exp2_invalid_all_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 2, "invalid (all)")
    assert abs(row["mean_accuracy"] * 100 - 25.2) < _TOL_PP


def test_exp2_invalid_locking_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 2, "invalid × locking")
    assert abs(row["mean_accuracy"] * 100 - 14.8) < _TOL_PP


def test_exp2_invalid_non_locking_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 2, "invalid × non-locking")
    assert abs(row["mean_accuracy"] * 100 - 38.3) < _TOL_PP


def test_exp4_valid_locked_group_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 4, "valid × locked-group")
    assert abs(row["mean_accuracy"] * 100 - 91.1) < _TOL_PP


def test_exp4_valid_nonlocked_group_matches_paper(aggregates: pd.DataFrame) -> None:
    row = _cell(aggregates, 4, "valid × nonlocked-group")
    assert abs(row["mean_accuracy"] * 100 - 90.0) < _TOL_PP


# ----- Test statistics -----


def test_paired_t_test_matches_paper(trials: pd.DataFrame) -> None:
    """Paper: t(45)=6.59, p<1e-7, d=0.97 (non_locking − locking).
    Our test computes locking − non_locking so the sign flips; |t|, |d|
    must still match."""
    paired = _exp2_locking_paired_t(trials)
    assert paired["df"] == 45
    assert abs(abs(paired["t_statistic"]) - 6.59) < 0.10
    assert abs(abs(paired["cohens_d"]) - 0.97) < 0.05
    assert paired["p_value"] < 1e-5


def test_replication_correlation_matches_paper(per_item: pd.DataFrame) -> None:
    """Paper: Pearson r = 0.838 between Exp 1 and Exp 2 per-item invalid
    accuracies over the 18 shared PPCCs."""
    rep = _exp1_exp2_replication_r(per_item)
    assert rep["n_items"] == 18
    assert abs(rep["pearson_r"] - 0.838) < 0.01


# ----- Per-item ranges -----


def test_exp2_per_item_invalid_range_matches_paper(per_item: pd.DataFrame) -> None:
    """Paper Fig 1B: 4.35% to 60.9%."""
    lo, hi = _invalid_accuracy_range(per_item, 2)
    assert abs(lo - 4.35) < _TOL_PP
    assert abs(hi - 60.9) < _TOL_PP


def test_exp1_per_item_invalid_range_on_18ppccs_matches_paper(
    per_item: pd.DataFrame,
) -> None:
    """Paper Fig 1A: 9.52% to 60.0% on the 18 Exp-2-tested PPCCs."""
    e2_ppccs = frozenset(
        per_item[(per_item["experiment"] == 2) & (per_item["validity"] == "invalid")][
            "problem_number"
        ].tolist()
    )
    lo, hi = _invalid_accuracy_range(per_item, 1, restrict_to_ppccs=e2_ppccs)
    assert abs(lo - 9.52) < _TOL_PP
    assert abs(hi - 60.0) < _TOL_PP
