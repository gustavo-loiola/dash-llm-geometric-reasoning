"""
tests/test_load_humans.py

Tests for ``src.load_humans``: per-trial loader for the Hamami &
Amalric (2024) raw response CSVs.

Most tests are skipped automatically when the experiment data are not
present locally (the directory is gitignored when distributed without
the supervisors' permission). When the data are present, the tests
verify:

- HTML markup is stripped consistently from the ``answer`` column.
- Row counts per experiment match the released CSVs.
- The canonical-option index is correctly attached for non-missed
  trials.
- ``apply_paper_inclusion_criteria`` retains 46 subjects in Exp 2 and
  56 in Exp 4 (matching the paper's published retention numbers).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import DATA_PROCESSED
from src.load_humans import (
    DEFAULT_EXP_DIR,
    apply_paper_inclusion_criteria,
    load_exp1,
    load_exp2,
    load_exp4,
    load_humans,
)

_STIMULI_CSV = DATA_PROCESSED / "stimuli_phase1.csv"
_EXP1_CSV = DEFAULT_EXP_DIR / "Exp1DataSet.csv"
_EXP2_CSV = DEFAULT_EXP_DIR / "Exp2DataSet.csv"
_EXP4_CSV = DEFAULT_EXP_DIR / "Exp4DataSet.csv"


def _data_present() -> bool:
    return (
        _STIMULI_CSV.exists()
        and _EXP1_CSV.exists()
        and _EXP2_CSV.exists()
        and _EXP4_CSV.exists()
    )


pytestmark = pytest.mark.skipif(
    not _data_present(),
    reason="Hamami-Amalric human CSVs not present locally (gitignored).",
)


@pytest.fixture(scope="module")
def stimuli() -> pd.DataFrame:
    return pd.read_csv(_STIMULI_CSV, encoding="utf-8", keep_default_na=False)


# ----- Per-experiment loader -----


def test_exp1_row_count_matches_csv(stimuli: pd.DataFrame) -> None:
    df = load_exp1(_EXP1_CSV, stimuli)
    assert len(df) == 3200
    assert int(df["experiment"].iloc[0]) == 1


def test_exp2_row_count_matches_csv(stimuli: pd.DataFrame) -> None:
    df = load_exp2(_EXP2_CSV, stimuli)
    assert len(df) == 3168
    assert int(df["experiment"].iloc[0]) == 2


def test_exp4_row_count_matches_csv(stimuli: pd.DataFrame) -> None:
    df = load_exp4(_EXP4_CSV, stimuli)
    assert len(df) == 1296
    assert int(df["experiment"].iloc[0]) == 4
    # Exp 4 contributes the practice_cr column (Exp 1/2 do not).
    assert "practice_cr" in df.columns


def test_answer_text_html_stripped(stimuli: pd.DataFrame) -> None:
    """The raw CSV contains ``<b>...</b>`` and ``&alpha;`` markup which
    must be normalized to plain text matching the canonical conclusions."""
    df = load_exp2(_EXP2_CSV, stimuli)
    non_empty = df[df["answer_text"] != ""]
    assert (~non_empty["answer_text"].str.contains("<b>")).all()
    assert (~non_empty["answer_text"].str.contains("&alpha;")).all()
    # And at least one row should carry α (a successful entity decode).
    assert non_empty["answer_text"].str.contains("α").any()


def test_canonical_index_attached_for_non_missed(stimuli: pd.DataFrame) -> None:
    """Every Exp 1 / 2 trial that the subject did not miss must have
    a canonical ``predicted_index`` 0..n_conclusions-1."""
    df = pd.concat(
        [load_exp1(_EXP1_CSV, stimuli), load_exp2(_EXP2_CSV, stimuli)],
        ignore_index=True,
    )
    non_missed = df[~df["missed"]]
    # Predicted_index is float (allows NaN for missed) but all
    # non-missed values must be finite ints.
    assert non_missed["predicted_index"].notna().all()
    assert (
        non_missed["predicted_index"] == non_missed["predicted_index"].astype(int)
    ).all()


# ----- Combined loader -----


def test_load_humans_concatenates_three_experiments() -> None:
    df = load_humans()
    assert set(df["experiment"].unique()) == {1, 2, 4}
    assert len(df) == 3200 + 3168 + 1296


def test_load_humans_only_one_experiment() -> None:
    df = load_humans(experiments=(2,))
    assert set(df["experiment"].unique()) == {2}
    assert len(df) == 3168


# ----- Paper inclusion criteria -----


def test_inclusion_retains_46_exp2_subjects() -> None:
    """The paper reports 88 raw → 46 retained Exp 2 subjects after the
    40% valid-accuracy cutoff. This is the headline retention gate."""
    df = load_humans()
    kept = apply_paper_inclusion_criteria(df)
    n_subj = kept[kept["experiment"] == 2]["subject_id"].nunique()
    assert n_subj == 46


def test_inclusion_retains_56_exp4_subjects() -> None:
    """Paper: 81 raw → 56 retained Exp 4 subjects (practiceCR == 1)."""
    df = load_humans()
    kept = apply_paper_inclusion_criteria(df)
    n_subj = kept[kept["experiment"] == 4]["subject_id"].nunique()
    assert n_subj == 56


def test_inclusion_drops_missed_trials() -> None:
    """For Exp 1 and Exp 2 the criterion also drops resp == 'missed'."""
    df = load_humans()
    kept = apply_paper_inclusion_criteria(df)
    for exp in (1, 2):
        sub = kept[kept["experiment"] == exp]
        assert not sub["missed"].any(), f"Exp {exp} retained missed rows"
