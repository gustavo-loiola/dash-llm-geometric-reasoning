"""
src/load_humans.py

Loader for the per-participant human-response CSVs released with
Hamami & Amalric (2024). Reads the raw files committed at
``experiments/Hamami and Amalric 2024 - Experiments Data/`` (Exp 1, 2,
4), normalises their schemas, strips the HTML markup in the ``answer``
column, and joins each row onto our canonical stimulus table to attach
the canonical option index per response.

Exp 3 (the drawing task) is **not** loaded — out of scope per the
Phase 1 scope memory and the 2026-05-29 methodology entry.

Output schema (one row per per-subject per-trial):

    subject_id        str          participant identifier (subjID / pb)
    experiment        int          1, 2, or 4
    problem_number    str | None   PPCC_N when known; None for Exp 4
                                   valid trials, which have no PPCC tag
    item_id           str | None   "inv_NNN" / "val_NNN" from the
                                   canonical loader, when joined
    validity          str          "valid" / "invalid"
    group             str          Exp 1: numeric 1..6 as a string.
                                   Exp 2: "" (no group column).
                                   Exp 4: "locked" / "nonlocked".
    rt_ms             float        response time in ms
    reading_time_ms   float        Exp 1/2 only; NaN for Exp 4
    answer_text       str          HTML-stripped answer text
    predicted_index   int | NaN    canonical option index 0..n_concl-1,
                                   or NaN if the subject missed the trial
    correct           int          1 if the subject's answer matches the
                                   item's correct answer, else 0

Usage from Python::

    from src.load_humans import load_humans
    df = load_humans()
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, ROOT

DEFAULT_EXP_DIR = ROOT / "experiments" / "Hamami and Amalric 2024 - Experiments Data"
DEFAULT_STIMULI_CSV = DATA_PROCESSED / "stimuli_phase1.csv"

_HTML_TAGS_RE = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    """Strip HTML tags and decode named entities from a string. Identical
    transform as ``src.stimuli.load_canonical._strip_html`` — duplicated
    here to avoid importing a private symbol from another module."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return html.unescape(_HTML_TAGS_RE.sub("", str(s)))


def _option_lookup(stimuli: pd.DataFrame) -> dict[tuple[str, str], int]:
    """
    Build a ``(problem_number, option_text) → option_index`` map.

    Returns the canonical (zero-based) option index for the option
    string the subject selected. Used to attach ``predicted_index`` to
    each per-trial row.
    """
    lookup: dict[tuple[str, str], int] = {}
    for _, row in stimuli.iterrows():
        n = int(row["n_conclusions"])
        for i in range(1, n + 1):
            text = str(row[f"conclusion_{i}"])
            lookup[(row["problem_number"], text)] = i - 1
    return lookup


def load_exp1(path: Path, stimuli: pd.DataFrame) -> pd.DataFrame:
    """
    Load Exp 1 per-trial data.

    Schema in the CSV: ``subjID, pbID, validity, group, readingTime,
    RT, answer, resp, correct``.
    """
    df = pd.read_csv(path, encoding="utf-8")
    out = pd.DataFrame(
        {
            "subject_id": df["subjID"].astype(str),
            "experiment": 1,
            "problem_number": df["pbID"].astype(str),
            "validity": df["validity"].astype(str),
            "group": df["group"].astype(str),
            "rt_ms": df["RT"].astype(float),
            "reading_time_ms": df["readingTime"].astype(float),
            "answer_text": df["answer"].map(_strip_html),
            "correct": df["correct"].fillna(0).astype(int),
            "missed": df["resp"].astype(str) == "missed",
        }
    )
    return _attach_canonical_index(out, stimuli)


def load_exp2(path: Path, stimuli: pd.DataFrame) -> pd.DataFrame:
    """Load Exp 2. Same schema as Exp 1 minus ``group``."""
    df = pd.read_csv(path, encoding="utf-8")
    out = pd.DataFrame(
        {
            "subject_id": df["subjID"].astype(str),
            "experiment": 2,
            "problem_number": df["pbID"].astype(str),
            "validity": df["validity"].astype(str),
            "group": "",  # Exp 2 has no group column
            "rt_ms": df["RT"].astype(float),
            "reading_time_ms": df["readingTime"].astype(float),
            "answer_text": df["answer"].map(_strip_html),
            "correct": df["correct"].fillna(0).astype(int),
            "missed": df["resp"].astype(str) == "missed",
        }
    )
    return _attach_canonical_index(out, stimuli)


def load_exp4(path: Path, stimuli: pd.DataFrame) -> pd.DataFrame:
    """
    Load Exp 4 per-trial data.

    Schema in the CSV: ``subjID, pb, vld, group, answer, rt, cor, pbl,
    practiceCR``. ``pb`` is NaN for valid trials (the CSV does not tag
    valid items by PPCC). ``group ∈ {locked, nonlocked}`` is the
    experimental factor.

    Exp 4 has no ``resp`` column. Trials whose ``answer`` field is
    blank (NaN in the CSV) are timeouts / no-response trials and are
    flagged as ``missed``. The flag covers ~10 rows in the released
    file plus the 648 valid-item rows that have no ``pb`` tag.

    ``practice_cr`` is preserved per row so the paper's inclusion
    criterion (subjects whose ``practiceCR == 1`` are retained) can be
    applied downstream via :func:`apply_paper_inclusion_criteria`.
    """
    df = pd.read_csv(path, encoding="utf-8")
    answer_text = df["answer"].map(_strip_html)
    out = pd.DataFrame(
        {
            "subject_id": df["subjID"].astype(str),
            "experiment": 4,
            "problem_number": df["pb"].astype(str).where(df["pb"].notna(), ""),
            "validity": df["vld"].astype(str),
            "group": df["group"].astype(str),
            "rt_ms": df["rt"].astype(float),
            "reading_time_ms": float("nan"),
            "answer_text": answer_text,
            "correct": df["cor"].fillna(0).astype(int),
            "missed": answer_text == "",
            "practice_cr": df["practiceCR"].astype(float),
        }
    )
    return _attach_canonical_index(out, stimuli)


def apply_paper_inclusion_criteria(
    trials: pd.DataFrame,
    *,
    valid_accuracy_cutoff: float = 0.40,
) -> pd.DataFrame:
    """
    Apply the paper's published inclusion criteria, per
    ``experiments/.../DataAnalysis4Experiments.R``:

    - **Exp 1 and Exp 2**: keep subjects whose mean accuracy on the
      *valid* trials of their experiment is ≥ ``valid_accuracy_cutoff``
      (40% in the paper). Then drop trials with ``missed=True``
      (``resp == "missed"`` in the raw CSV).
    - **Exp 4**: keep subjects whose ``practice_cr == 1``. No trial-
      level drop is applied (Exp 4 has no ``missed`` flag in the
      released data beyond the timeout rows already labelled here).

    The default 40% cutoff is set in the R script as
    ``Dclean = Readingtime[Readingtime$Response >= 40,]``. Without this
    filter the Exp 2 numbers diverge from the paper's by ~20-30
    percentage points (paper reports 88 raw → 46 retained for Exp 2).

    Parameters
    ----------
    trials : pd.DataFrame
        Output of :func:`load_humans` (or any concatenation of the
        per-experiment loaders).
    valid_accuracy_cutoff : float, default 0.40
        Minimum per-subject valid-trial accuracy for Exp 1 and Exp 2
        inclusion. Expressed as a proportion in [0, 1].

    Returns
    -------
    pd.DataFrame
        The subset of ``trials`` that passes the per-experiment
        criteria. Same columns as ``trials``.
    """
    parts: list[pd.DataFrame] = []

    for exp in (1, 2):
        sub = trials[trials["experiment"] == exp]
        if sub.empty:
            continue
        valid = sub[sub["validity"] == "valid"]
        per_subj_valid_acc = valid.groupby("subject_id")["correct"].mean()
        kept_subjects = per_subj_valid_acc[
            per_subj_valid_acc >= valid_accuracy_cutoff
        ].index
        kept_trials = sub[
            sub["subject_id"].isin(kept_subjects) & ~sub["missed"].astype(bool)
        ]
        parts.append(kept_trials)

    sub4 = trials[trials["experiment"] == 4]
    if not sub4.empty:
        if "practice_cr" in sub4.columns:
            kept = sub4[sub4["practice_cr"].fillna(0).astype(int) == 1]
        else:
            kept = sub4
        parts.append(kept)

    if not parts:
        return trials.iloc[0:0]
    return pd.concat(parts, ignore_index=True)


def _attach_canonical_index(
    trials: pd.DataFrame,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach ``predicted_index`` (canonical option 0..n-1) and ``item_id``
    to every trial row by joining on ``(problem_number, answer_text)``.

    For trials whose ``answer_text`` does not match any conclusion in
    the stimulus's option set, ``predicted_index`` is left as NaN —
    that situation arises only for missed trials (resp == "missed",
    answer_text empty) under the current data.

    Also attaches ``is_locking`` and ``paper_number`` from the stimulus
    table so downstream aggregations can group on the paper's
    classification directly.
    """
    out = trials.copy()
    lookup = _option_lookup(stimuli)

    def _idx(row: pd.Series) -> float:
        if not row["answer_text"]:
            return float("nan")
        key = (row["problem_number"], row["answer_text"])
        v = lookup.get(key)
        return float(v) if v is not None else float("nan")

    out["predicted_index"] = out.apply(_idx, axis=1)

    item_meta = stimuli[
        ["problem_number", "item_id", "inference_family", "is_locking", "paper_number"]
    ].copy()
    out = out.merge(item_meta, on="problem_number", how="left")
    return out


def load_humans(
    exp_dir: Path = DEFAULT_EXP_DIR,
    stimuli_csv: Path = DEFAULT_STIMULI_CSV,
    experiments: tuple[int, ...] = (1, 2, 4),
) -> pd.DataFrame:
    """
    Load and concatenate the per-trial human responses for the listed
    experiments. ``experiments=(1, 2, 4)`` is the Phase 1 scope.

    Parameters
    ----------
    exp_dir : Path
        Directory containing the four ``ExpNDataSet.csv`` files.
    stimuli_csv : Path
        Path to ``data/processed/stimuli_phase1.csv`` (used to attach
        canonical option indices, item ids, and is_locking).
    experiments : tuple[int, ...]
        Subset of ``{1, 2, 4}`` to load.

    Returns
    -------
    pd.DataFrame
        Long-format per-trial frame. See the module docstring for the
        column list.
    """
    if not stimuli_csv.exists():
        raise FileNotFoundError(
            f"Stimuli CSV not found at {stimuli_csv}. "
            "Run `python -m src.01_build_stimuli_phase1` first."
        )
    stimuli = pd.read_csv(stimuli_csv, encoding="utf-8", keep_default_na=False)

    parts: list[pd.DataFrame] = []
    if 1 in experiments:
        parts.append(load_exp1(exp_dir / "Exp1DataSet.csv", stimuli))
    if 2 in experiments:
        parts.append(load_exp2(exp_dir / "Exp2DataSet.csv", stimuli))
    if 4 in experiments:
        parts.append(load_exp4(exp_dir / "Exp4DataSet.csv", stimuli))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


__all__ = [
    "load_humans",
    "load_exp1",
    "load_exp2",
    "load_exp4",
    "apply_paper_inclusion_criteria",
]
