"""
src/09_compute_human_rates.py

Aggregate the per-participant human responses from
``experiments/Hamami and Amalric 2024 - Experiments Data/`` into the
two tables we need for the human↔LLM contrasts:

1. ``data/processed/human_per_item_rates.csv``
   Per-(experiment, problem_number) row carrying the human accuracy
   rate, per-option pick proportions, and (for Exp 2 invalid items)
   the locking-property flag and paper_number cross-walk.
2. ``data/processed/human_aggregates.csv``
   Cell-level aggregates used by the paper's headline contrasts:
   per-(experiment, validity, is_locking, group) accuracy with SEM,
   computed by-subject-then-by-cell so the variance matches the
   paper's reporting style (n = number of participants in the cell).

The script prints a **paper validation block** alongside the writes,
reproducing the published headline numbers from
``docs/papers/Hamami and Amalric (2024) - Going round in circles.pdf``
so any divergence is caught as a parsing bug rather than an
experimental finding. The validation gates are listed verbatim in
``docs/methodology_decisions.md`` (2026-05-29 "Human data: scope and
validation targets" entry).

Usage
-----
    python -m src.09_compute_human_rates

Inputs
------
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp1DataSet.csv
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp2DataSet.csv
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp4DataSet.csv
    data/processed/stimuli_phase1.csv  (for the option-text → option-index
                                        cross-walk and the is_locking
                                        flag)

Outputs
-------
    data/processed/human_per_item_rates.csv
    data/processed/human_aggregates.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel

from src.config import DATA_PROCESSED, ROOT
from src.load_humans import (
    DEFAULT_EXP_DIR,
    DEFAULT_STIMULI_CSV,
    apply_paper_inclusion_criteria,
    load_humans,
)

DEFAULT_PER_ITEM = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_AGG = DATA_PROCESSED / "human_aggregates.csv"


def _subject_accuracy_in_cell(
    df: pd.DataFrame,
    mask: pd.Series,
    *,
    exclude_missed: bool = False,
) -> pd.Series:
    """
    Per-subject accuracy within the rows where ``mask`` is True.

    Returns a Series indexed by subject_id with the subject's
    proportion-correct over the masked trials (NaN for subjects who
    have no trials in the cell). ``exclude_missed`` drops missed-trial
    rows from both numerator and denominator — useful when computing
    rates that should match a paper aggregate that ignored timeouts;
    the released CSVs treat missed trials as ``correct=0`` regardless.
    """
    sub = df[mask].copy()
    if exclude_missed and "missed" in sub.columns:
        sub = sub[~sub["missed"].astype(bool)]
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.groupby("subject_id")["correct"].mean()


def _format_mean_sem(values: pd.Series) -> str:
    """``mean ± SEM`` as percentages, matching the paper's style."""
    if values.empty:
        return "n/a"
    mean = float(values.mean()) * 100
    sem = float(values.sem()) * 100
    return f"{mean:.2f} ± {sem:.2f}%"


def compute_per_item_rates(trials: pd.DataFrame) -> pd.DataFrame:
    """
    Per-(experiment, problem_number) accuracy and pick proportions.

    Rows with no ``problem_number`` (the Exp 4 valid items that the CSV
    does not tag by PPCC) are aggregated under ``problem_number=""``.
    """
    rows: list[dict] = []
    grouped = trials.groupby(["experiment", "problem_number"], sort=False)
    for (experiment, problem_number), sub in grouped:
        n_subjects = sub["subject_id"].nunique()
        n_trials = len(sub)
        accuracy = float(sub["correct"].mean())
        first = sub.iloc[0]
        # Locking flag and paper_number can be NaN; coerce empty/NaN to None
        is_locking = first["is_locking"]
        if isinstance(is_locking, str):
            if is_locking in ("True", "true", "1"):
                is_locking_clean: bool | None = True
            elif is_locking in ("False", "false", "0"):
                is_locking_clean = False
            else:
                is_locking_clean = None
        elif pd.isna(is_locking):
            is_locking_clean = None
        else:
            is_locking_clean = bool(is_locking)

        rows.append(
            {
                "experiment": experiment,
                "problem_number": problem_number,
                "item_id": first["item_id"] if pd.notna(first["item_id"]) else "",
                "inference_family": (
                    first["inference_family"]
                    if pd.notna(first["inference_family"])
                    else ""
                ),
                "validity": first["validity"],
                "is_locking": is_locking_clean,
                "paper_number": (
                    "" if pd.isna(first["paper_number"]) else first["paper_number"]
                ),
                "n_subjects": n_subjects,
                "n_trials": n_trials,
                "accuracy": accuracy,
                "n_correct": int(sub["correct"].sum()),
                "n_missed": int(sub["missed"].sum()) if "missed" in sub.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def compute_aggregates(trials: pd.DataFrame) -> pd.DataFrame:
    """
    Cell-level aggregates that match the paper's headline contrasts.

    Aggregation logic mirrors the paper: per-cell accuracy is computed
    *by averaging subject-level proportions* (``mean ± SEM``), not by
    pooling trials across subjects. ``n`` is the number of participants
    contributing to the cell.

    Cells reported:

    - Exp 1: validity × inference_family (sanity).
    - Exp 2: validity (all), invalid × locking, invalid × non-locking.
    - Exp 4: validity × group (locked / nonlocked).
    """
    rows: list[dict] = []

    def _row(label: str, exp: int, mask: pd.Series) -> dict | None:
        per_subj = _subject_accuracy_in_cell(trials, mask)
        if per_subj.empty:
            return None
        return {
            "experiment": exp,
            "cell": label,
            "n_participants": int(per_subj.size),
            "mean_accuracy": float(per_subj.mean()),
            "sem_accuracy": float(per_subj.sem()),
            "report": _format_mean_sem(per_subj),
        }

    e1 = trials["experiment"] == 1
    e2 = trials["experiment"] == 2
    e4 = trials["experiment"] == 4
    is_locking = trials["is_locking"] == "True"
    is_non_locking = trials["is_locking"] == "False"

    for label, exp, mask in [
        ("invalid (all)", 1, e1 & (trials["validity"] == "invalid")),
        ("valid (all)", 1, e1 & (trials["validity"] == "valid")),
        ("invalid (all)", 2, e2 & (trials["validity"] == "invalid")),
        ("valid (all)", 2, e2 & (trials["validity"] == "valid")),
        ("invalid × locking", 2, e2 & (trials["validity"] == "invalid") & is_locking),
        (
            "invalid × non-locking",
            2,
            e2 & (trials["validity"] == "invalid") & is_non_locking,
        ),
        (
            "valid × locked-group",
            4,
            e4 & (trials["validity"] == "valid") & (trials["group"] == "locked"),
        ),
        (
            "valid × nonlocked-group",
            4,
            e4 & (trials["validity"] == "valid") & (trials["group"] == "nonlocked"),
        ),
        (
            "invalid × locking × locked",
            4,
            e4
            & (trials["validity"] == "invalid")
            & is_locking
            & (trials["group"] == "locked"),
        ),
        (
            "invalid × locking × nonlocked",
            4,
            e4
            & (trials["validity"] == "invalid")
            & is_locking
            & (trials["group"] == "nonlocked"),
        ),
        (
            "invalid × non-locking × locked",
            4,
            e4
            & (trials["validity"] == "invalid")
            & is_non_locking
            & (trials["group"] == "locked"),
        ),
        (
            "invalid × non-locking × nonlocked",
            4,
            e4
            & (trials["validity"] == "invalid")
            & is_non_locking
            & (trials["group"] == "nonlocked"),
        ),
    ]:
        row = _row(label, exp, mask)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def _exp2_locking_paired_t(trials: pd.DataFrame) -> dict[str, float]:
    """Reproduce the paper's t(45)=6.59 paired test on Exp 2 locking
    vs non-locking subject-level mean accuracies."""
    e2 = trials[trials["experiment"] == 2].copy()
    e2_inv = e2[e2["validity"] == "invalid"]
    locking = e2_inv[e2_inv["is_locking"] == "True"]
    non_locking = e2_inv[e2_inv["is_locking"] == "False"]
    by_subj_l = locking.groupby("subject_id")["correct"].mean()
    by_subj_nl = non_locking.groupby("subject_id")["correct"].mean()
    common = by_subj_l.index.intersection(by_subj_nl.index)
    a = by_subj_l.loc[common].to_numpy()
    b = by_subj_nl.loc[common].to_numpy()
    if a.size < 2:
        return {}
    res = ttest_rel(a, b)
    diff = a - b
    sd_diff = float(np.std(diff, ddof=1))
    cohens_d = float(np.mean(diff)) / sd_diff if sd_diff > 0 else float("nan")
    return {
        "n_pairs": int(a.size),
        "df": int(a.size - 1),
        "t_statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "cohens_d": cohens_d,
    }


def _exp1_exp2_replication_r(per_item: pd.DataFrame) -> dict[str, float]:
    """Pearson r between Exp 1 and Exp 2 per-item invalid accuracies
    on the 18 PPCC items shared by both experiments (Exp 2's invalid
    set is a subset of Exp 1's)."""
    e1 = per_item[per_item["experiment"] == 1].set_index("problem_number")
    e2 = per_item[per_item["experiment"] == 2].set_index("problem_number")
    common = e1.index.intersection(e2.index)
    common_invalid = [p for p in common if str(e1.loc[p, "validity"]) == "invalid"]
    if len(common_invalid) < 3:
        return {}
    a = e1.loc[common_invalid, "accuracy"].astype(float).to_numpy()
    b = e2.loc[common_invalid, "accuracy"].astype(float).to_numpy()
    res = pearsonr(a, b)
    return {
        "n_items": len(common_invalid),
        "pearson_r": float(res.statistic),
        "r_squared": float(res.statistic) ** 2,
        "p_value": float(res.pvalue),
    }


def _print_validation_block(
    aggregates: pd.DataFrame,
    paired: dict[str, float],
    replication: dict[str, float],
    *,
    accuracy_tolerance_pp: float = 0.5,
) -> None:
    """
    Print the paper headline numbers next to our computed values.

    Each row flags an OK / DRIFT marker so any parsing regression
    surfaces immediately. The tolerance is 0.5 percentage points on
    accuracy aggregates (per ``docs/methodology_decisions.md`` 2026-05-29
    "Human data" entry); on t-statistic and Pearson r we only check
    direction + magnitude approximately.
    """
    print("=== Paper-validation gates ===")
    # Build dict lookup of computed cells for compact comparison.
    cell_lookup = {
        (int(r["experiment"]), r["cell"]): r for _, r in aggregates.iterrows()
    }

    def _check(exp: int, cell: str, expected_pct: float, expected_label: str) -> None:
        row = cell_lookup.get((exp, cell))
        if row is None:
            print(f"  Exp {exp} | {cell:40s} expected {expected_label} | MISSING")
            return
        got_pct = row["mean_accuracy"] * 100
        ok = abs(got_pct - expected_pct) <= accuracy_tolerance_pp
        flag = "OK" if ok else "DRIFT"
        print(
            f"  Exp {exp} | {cell:40s} expected {expected_label}  "
            f"got {row['report']}  [{flag}]"
        )

    _check(2, "valid (all)", 78.0, "78.0 ± 2.41%")
    _check(2, "invalid (all)", 25.2, "25.2 ± 3.50%")
    _check(2, "invalid × locking", 14.8, "14.8 ± 2.67%")
    _check(2, "invalid × non-locking", 38.3, "38.3 ± 5.09%")
    _check(4, "valid × locked-group", 91.1, "91.1 ± 2.73%")
    _check(4, "valid × nonlocked-group", 90.0, "90.0 ± 3.15%")

    print()
    print("--- Paired t-test, Exp 2 locking vs non-locking ---")
    if paired:
        # Paper reports the test in the non_locking − locking direction
        # (t = +6.59 because non-locking is the higher accuracy). Our
        # ``ttest_rel(locking, non_locking)`` returns the negation; we
        # compare |t| and |d| so the sign convention does not flag
        # spuriously.
        expected = "|t|(45)≈6.59, p<1e-7, |d|≈0.97"
        got = (
            f"t({paired['df']})={paired['t_statistic']:.2f}, "
            f"p={paired['p_value']:.2g}, d={paired['cohens_d']:.2f}"
        )
        ok = (
            paired["df"] == 45
            and abs(paired["t_statistic"]) > 6.0
            and paired["p_value"] < 1e-5
            and abs(abs(paired["cohens_d"]) - 0.97) < 0.10
        )
        flag = "OK" if ok else "DRIFT"
        print(f"  expected {expected}    got {got}    [{flag}]")
    else:
        print("  (insufficient data to compute)")

    print()
    print("--- Replication correlation, Exp 1 ↔ Exp 2 (per-item invalid) ---")
    if replication:
        expected = "r=0.838, R²=0.702"
        got = (
            f"r={replication['pearson_r']:.3f}, "
            f"R²={replication['r_squared']:.3f} "
            f"(n_items={replication['n_items']}, "
            f"p={replication['p_value']:.2g})"
        )
        ok = abs(replication["pearson_r"] - 0.838) < 0.05
        flag = "OK" if ok else "DRIFT"
        print(f"  expected {expected}    got {got}    [{flag}]")
    else:
        print("  (insufficient overlap to compute)")


def _invalid_accuracy_range(
    per_item: pd.DataFrame,
    experiment: int,
    *,
    restrict_to_ppccs: frozenset[str] | None = None,
) -> tuple[float, float]:
    """Min / max per-item accuracy on invalid items for an experiment,
    in percent. ``restrict_to_ppccs`` limits the range to a subset of
    PPCC item identifiers — used to reproduce the paper's Fig 1A range
    (which is over the 18 PPCCs also tested in Exp 2, not all 60 Exp 1
    invalid items)."""
    inv = per_item[
        (per_item["experiment"] == experiment) & (per_item["validity"] == "invalid")
    ]
    if restrict_to_ppccs is not None:
        inv = inv[inv["problem_number"].isin(restrict_to_ppccs)]
    if inv.empty:
        return float("nan"), float("nan")
    return (
        float(inv["accuracy"].min()) * 100,
        float(inv["accuracy"].max()) * 100,
    )


def main() -> None:
    # Force UTF-8 on stdout so unicode arrows / Greek letters in
    # downstream prints survive Windows cp1252 consoles.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=DEFAULT_EXP_DIR,
        help="Directory with the four ExpNDataSet.csv files.",
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI_CSV,
        help="Path to data/processed/stimuli_phase1.csv (default).",
    )
    parser.add_argument(
        "--output-per-item",
        type=Path,
        default=DEFAULT_PER_ITEM,
        help="Where to write the per-item human rates CSV.",
    )
    parser.add_argument(
        "--output-aggregates",
        type=Path,
        default=DEFAULT_AGG,
        help="Where to write the cell-level aggregates CSV.",
    )
    args = parser.parse_args()

    raw_trials = load_humans(args.exp_dir, args.stimuli_csv)
    if raw_trials.empty:
        print("No human trials loaded; nothing to compute.")
        return

    # Apply the paper's pre-registered inclusion criteria (Exp 1/2:
    # valid-item accuracy ≥ 40% and resp != "missed"; Exp 4: practiceCR
    # == 1). Without this filter the Exp 2 numbers drift ~20-30 pp
    # below the paper's because the released CSV includes the 42
    # "speeder" subjects the paper excluded.
    trials = apply_paper_inclusion_criteria(raw_trials)
    print(
        f"Inclusion criteria: raw rows {len(raw_trials)} → "
        f"retained {len(trials)} "
        f"(retained subjects per experiment: "
        f"Exp1={trials[trials['experiment']==1]['subject_id'].nunique()}, "
        f"Exp2={trials[trials['experiment']==2]['subject_id'].nunique()}, "
        f"Exp4={trials[trials['experiment']==4]['subject_id'].nunique()})"
    )

    per_item = compute_per_item_rates(trials)
    aggregates = compute_aggregates(trials)
    paired = _exp2_locking_paired_t(trials)
    replication = _exp1_exp2_replication_r(per_item)

    args.output_per_item.parent.mkdir(parents=True, exist_ok=True)
    per_item.to_csv(args.output_per_item, index=False, encoding="utf-8")
    aggregates.to_csv(args.output_aggregates, index=False, encoding="utf-8")

    try:
        pi_disp = args.output_per_item.relative_to(ROOT)
    except ValueError:
        pi_disp = args.output_per_item
    try:
        ag_disp = args.output_aggregates.relative_to(ROOT)
    except ValueError:
        ag_disp = args.output_aggregates

    print(f"Wrote {len(per_item)} rows to {pi_disp}")
    print(f"Wrote {len(aggregates)} rows to {ag_disp}")
    print()

    _print_validation_block(aggregates, paired, replication)

    # Paper Fig 1A is computed over the 18 PPCCs tested in Exp 2, not
    # all 60 Exp 1 invalid items — restrict here so the range matches.
    e2_invalid_ppccs = frozenset(
        per_item[(per_item["experiment"] == 2) & (per_item["validity"] == "invalid")][
            "problem_number"
        ].tolist()
    )
    e1_lo, e1_hi = _invalid_accuracy_range(
        per_item,
        1,
        restrict_to_ppccs=e2_invalid_ppccs,
    )
    e2_lo, e2_hi = _invalid_accuracy_range(per_item, 2)
    if not (math.isnan(e2_lo) or math.isnan(e2_hi)):
        print()
        print(
            f"Per-item invalid accuracy range (Exp 1 restricted to the "
            f"18 Exp-2-tested PPCCs, matching paper Fig 1A):\n"
            f"  Exp 1: {e1_lo:.2f}% to {e1_hi:.2f}%  "
            f"(paper Fig 1A: 9.52% to 60.0%)\n"
            f"  Exp 2: {e2_lo:.2f}% to {e2_hi:.2f}%  "
            f"(paper Fig 1B: 4.35% to 60.9%)"
        )


if __name__ == "__main__":
    main()
