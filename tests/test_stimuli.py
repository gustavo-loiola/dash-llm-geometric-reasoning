"""
tests/test_stimuli.py

Invariant checks on the Phase 1 stimulus CSV produced by
``src/01_build_stimuli_phase1.py``. The fixture reads the generated CSV
directly — it does not re-parse the canonical JSON — so the assertions
exercise the actual file the rest of the pipeline will consume.

The Phase 1 scope is the union of Hamami–Amalric Experiments 1, 2, and
4 (Exp 3 postponed). Items that appear in more than one experiment are
loaded once and carry per-experiment boolean membership flags.

If the CSV is not present locally (i.e. the build script has not been
run yet), all tests are skipped with a helpful message.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import DATA_PROCESSED

STIMULI_CSV = DATA_PROCESSED / "stimuli_phase1.csv"

NOTA_TEXT = "None of the above is necessarily the case in this situation"


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    if not STIMULI_CSV.exists():
        pytest.skip(
            f"Stimuli CSV not found at {STIMULI_CSV}. "
            f"Run `python -m src.01_build_stimuli_phase1` first."
        )
    return pd.read_csv(STIMULI_CSV, encoding="utf-8", keep_default_na=False)


# ----- Counts -----


def test_total_item_count(df: pd.DataFrame) -> None:
    """Union of Exp 1+2+4: 60 unique invalid + 18 unique valid = 78."""
    assert len(df) == 78


def test_invalid_item_count(df: pd.DataFrame) -> None:
    assert (df["validity"] == "invalid").sum() == 60


def test_valid_item_count(df: pd.DataFrame) -> None:
    """Exp 1's 10 + Exp 2's 8 new ones = 18 unique valid items."""
    assert (df["validity"] == "valid").sum() == 18


# ----- Identifiers -----


def test_item_ids_are_unique(df: pd.DataFrame) -> None:
    assert df["item_id"].nunique() == len(df)


def test_inference_indices_are_complete(df: pd.DataFrame) -> None:
    """inference_index runs 1..60 for invalid, 1..18 for valid."""
    invalid = sorted(df.loc[df["validity"] == "invalid", "inference_index"])
    valid = sorted(df.loc[df["validity"] == "valid", "inference_index"])
    assert invalid == list(range(1, 61))
    assert valid == list(range(1, 19))


def test_problem_number_present_and_well_formed(df: pd.DataFrame) -> None:
    """Every row carries a PPCC_N identifier from the canonical source."""
    assert df["problem_number"].notna().all()
    assert df["problem_number"].str.match(r"^PPCC_\d+$").all()


def test_problem_numbers_are_unique(df: pd.DataFrame) -> None:
    assert df["problem_number"].nunique() == len(df)


# ----- Family annotations -----


def test_inference_family_values(df: pd.DataFrame) -> None:
    """inference_family is always one of two known values."""
    assert set(df["inference_family"]) <= {"circle_conclusion", "point_conclusion"}


def test_family_counts(df: pd.DataFrame) -> None:
    """Phase 1 union: 18 invalid + 9 valid circle-conclusion;
    42 invalid + 9 valid point-conclusion. The Exp-2-only additions add
    5 valid circle + 3 valid point on top of Exp 1's base."""
    cc_inv = (
        (df["inference_family"] == "circle_conclusion") & (df["validity"] == "invalid")
    ).sum()
    cc_val = (
        (df["inference_family"] == "circle_conclusion") & (df["validity"] == "valid")
    ).sum()
    pc_inv = (
        (df["inference_family"] == "point_conclusion") & (df["validity"] == "invalid")
    ).sum()
    pc_val = (
        (df["inference_family"] == "point_conclusion") & (df["validity"] == "valid")
    ).sum()
    assert (cc_inv, cc_val, pc_inv, pc_val) == (18, 9, 42, 9)


def test_n_conclusions_matches_family(df: pd.DataFrame) -> None:
    """circle_conclusion → 5 total options; point_conclusion → 4 total."""
    assert (
        df.loc[df["inference_family"] == "circle_conclusion", "n_conclusions"] == 5
    ).all()
    assert (
        df.loc[df["inference_family"] == "point_conclusion", "n_conclusions"] == 4
    ).all()


# ----- Premises and conclusions -----


def test_every_item_has_four_premises(df: pd.DataFrame) -> None:
    for col in ("premise_1", "premise_2", "premise_3", "premise_4"):
        assert (df[col].astype(str).str.len() > 0).all(), col


def test_last_conclusion_is_nota(df: pd.DataFrame) -> None:
    """For each row, the conclusion at index (n_conclusions - 1) is NOTA."""
    for _, row in df.iterrows():
        last = row[f"conclusion_{int(row['n_conclusions'])}"]
        assert last == NOTA_TEXT, row["item_id"]


def test_point_conclusion_items_leave_conclusion_5_empty(df: pd.DataFrame) -> None:
    point_items = df[df["inference_family"] == "point_conclusion"]
    assert (point_items["conclusion_5"].astype(str) == "").all()


# ----- Correct-answer invariants -----


def test_invalid_items_correct_answer_is_nota(df: pd.DataFrame) -> None:
    """For all 60 invalid items, correct_answer_index = n_conclusions - 1."""
    invalid = df[df["validity"] == "invalid"]
    assert (invalid["correct_answer_index"] == invalid["n_conclusions"] - 1).all()
    assert (invalid["correct_answer_text"] == NOTA_TEXT).all()


def test_valid_items_correct_answer_is_among_candidates(df: pd.DataFrame) -> None:
    """For valid items the correct answer is a geometric option (not NOTA)."""
    valid = df[df["validity"] == "valid"]
    assert (valid["correct_answer_index"] < valid["n_conclusions"] - 1).all()
    assert (valid["correct_answer_index"] >= 0).all()
    assert (valid["correct_answer_text"] != NOTA_TEXT).all()


# ----- Experiment-4 paper-number cross-walk -----


def test_paper_number_count(df: pd.DataFrame) -> None:
    """Paper-numbered items: 18 invalid (all of Exp 2's tested invalid
    items, paper #1-18) + 8 valid (Exp 4's valid items, paper #1-8) = 26.
    The supplementary cross-walk now covers all Exp 2 invalid items,
    not only the 8 that were also tested in Exp 4."""
    has_paper = df["paper_number"].astype(str) != ""
    assert has_paper.sum() == 26  # 18 invalid + 8 valid
    n_paper_invalid = (has_paper & (df["validity"] == "invalid")).sum()
    n_paper_valid = (has_paper & (df["validity"] == "valid")).sum()
    assert (n_paper_invalid, n_paper_valid) == (18, 8)


def test_paper_number_items_are_circle_conclusion(df: pd.DataFrame) -> None:
    """All Exp-4 items are from the circle-conclusion family by design."""
    has_paper = df["paper_number"].astype(str) != ""
    paper_items = df[has_paper]
    assert (paper_items["inference_family"] == "circle_conclusion").all()


# ----- Experiment-membership flags -----


def test_membership_columns_present(df: pd.DataFrame) -> None:
    """Every row carries the three boolean experiment-membership flags."""
    for col in ("in_exp1", "in_exp2", "in_exp4"):
        assert col in df.columns, col


def test_membership_counts(df: pd.DataFrame) -> None:
    """Pre-registered Phase 1 counts: Exp 1 = 70, Exp 2 = 36, Exp 4 = 16."""
    assert df["in_exp1"].astype(bool).sum() == 70
    assert df["in_exp2"].astype(bool).sum() == 36
    assert df["in_exp4"].astype(bool).sum() == 16


def test_every_item_belongs_to_at_least_one_experiment(df: pd.DataFrame) -> None:
    """No row should be orphaned (in zero experiments)."""
    any_membership = (
        df["in_exp1"].astype(bool)
        | df["in_exp2"].astype(bool)
        | df["in_exp4"].astype(bool)
    )
    assert any_membership.all(), df[~any_membership]["item_id"].tolist()


def test_exp4_is_subset_of_exp1_or_exp2(df: pd.DataFrame) -> None:
    """Every Exp-4 invalid item is also in Exp 1; every Exp-4 valid item is
    also in Exp 1 or Exp 2 (4 in Exp 1, 4 Exp-2-only-before-this-union)."""
    exp4 = df[df["in_exp4"].astype(bool)]
    covered = exp4["in_exp1"].astype(bool) | exp4["in_exp2"].astype(bool)
    assert covered.all()


def test_exp2_invalid_items_are_subset_of_exp1(df: pd.DataFrame) -> None:
    """All 18 Exp-2 invalid items are also Exp-1 invalid items."""
    exp2_invalid = df[(df["in_exp2"].astype(bool)) & (df["validity"] == "invalid")]
    assert exp2_invalid["in_exp1"].astype(bool).all()


# ----- Paper-numbering + is_locking cross-walk -----


def test_is_locking_column_present(df: pd.DataFrame) -> None:
    assert "is_locking" in df.columns


def test_is_locking_set_only_on_exp2_invalid(df: pd.DataFrame) -> None:
    """The locking-property label is defined exactly on the 18 Exp-2
    invalid items (paper #1-18 in the supplementary)."""
    with_flag = df["is_locking"].astype(str).isin({"True", "False"})
    assert int(with_flag.sum()) == 18
    flagged = df[with_flag]
    assert (flagged["validity"] == "invalid").all()
    assert flagged["in_exp2"].astype(bool).all()


def test_is_locking_counts_match_paper(df: pd.DataFrame) -> None:
    """10 locking + 8 non-locking items, per the supplementary Fig S1
    caption ('Inferences 1 to 10 have the locking property, while
    inferences 11 to 18 do not')."""
    flagged = df[df["is_locking"].astype(str).isin({"True", "False"})]
    n_locking = int((flagged["is_locking"] == "True").sum())
    n_non_locking = int((flagged["is_locking"] == "False").sum())
    assert (n_locking, n_non_locking) == (10, 8)


def test_paper_number_set_for_all_exp2_invalid(df: pd.DataFrame) -> None:
    """Every Exp 2 invalid item carries a paper_number in 1..18."""
    exp2_invalid = df[(df["in_exp2"].astype(bool)) & (df["validity"] == "invalid")]
    paper_numbers = exp2_invalid["paper_number"].astype(str)
    assert (paper_numbers != "").all()
    nums = paper_numbers.astype(int).tolist()
    assert sorted(nums) == list(range(1, 19))


def test_is_locking_consistent_with_paper_number_cutoff(df: pd.DataFrame) -> None:
    """is_locking == True iff paper_number <= 10."""
    flagged = df[df["is_locking"].astype(str).isin({"True", "False"})]
    pn = flagged["paper_number"].astype(int)
    for _, row in flagged.iterrows():
        expected = int(row["paper_number"]) <= 10
        actual = row["is_locking"] == "True"
        assert expected == actual, row.to_dict()
    assert len(pn) == 18


# ----- locked_config_index cross-walk -----


def test_locked_config_index_column_present(df: pd.DataFrame) -> None:
    assert "locked_config_index" in df.columns


def test_locked_config_index_set_only_on_locking_items(df: pd.DataFrame) -> None:
    """The 10 locking-property invalid items (paper #1-10) each carry a
    locked_config_index ∈ {2, 3}; all other items have it blank."""
    has_lc = df["locked_config_index"].astype(str) != ""
    assert int(has_lc.sum()) == 10
    set_items = df[has_lc]
    assert (set_items["validity"] == "invalid").all()
    assert (set_items["is_locking"] == "True").all()
    # Paper numbers 1..10 inclusive.
    nums = sorted(set_items["paper_number"].astype(int).tolist())
    assert nums == list(range(1, 11))


def test_locked_config_index_values_match_paper(df: pd.DataFrame) -> None:
    """Paper p. 1321 mapping: inferences 1, 2, 3, 4, 5, 7, 8 → 'α
    intersects β' (canonical option index 2); inferences 6, 9, 10 →
    'α is outside β' (canonical option index 3)."""
    has_lc = df["locked_config_index"].astype(str) != ""
    items = df[has_lc].copy()
    items["paper_n"] = items["paper_number"].astype(int)
    items["lc_idx"] = items["locked_config_index"].astype(int)
    intersects = items[items["paper_n"].isin({1, 2, 3, 4, 5, 7, 8})]
    outside = items[items["paper_n"].isin({6, 9, 10})]
    assert (intersects["lc_idx"] == 2).all()
    assert (outside["lc_idx"] == 3).all()


def test_locked_config_only_on_circle_conclusion(df: pd.DataFrame) -> None:
    """All locked-config items are circle-conclusion (5-option items
    with options including INTERSECTS at index 2 and OUTSIDE at 3)."""
    has_lc = df["locked_config_index"].astype(str) != ""
    set_items = df[has_lc]
    assert (set_items["inference_family"] == "circle_conclusion").all()
    assert (set_items["n_conclusions"] == 5).all()


def test_locked_config_index_matches_canonical_option_text(df: pd.DataFrame) -> None:
    """The integer at locked_config_index points to the right option
    text — sanity guard against the canonical ordering drifting."""
    has_lc = df["locked_config_index"].astype(str) != ""
    items = df[has_lc].copy()
    items["lc_idx"] = items["locked_config_index"].astype(int)
    for _, row in items.iterrows():
        idx = int(row["lc_idx"]) + 1  # conclusion_N is 1-indexed in CSV
        opt_text = row[f"conclusion_{idx}"]
        if int(row["paper_number"]) in {1, 2, 3, 4, 5, 7, 8}:
            assert "intersects" in opt_text, (row.to_dict(), opt_text)
        else:
            assert "outside" in opt_text, (row.to_dict(), opt_text)
