"""
src/20_exp2_model_overview.py

Per-model overview table for **Experiment 2** (the locking-property task:
18 invalid + 18 valid inferences). One row per (model, scoring regime) with
the accuracy breakdown a reader needs to triage and group the LLMs at a glance,
as requested by M. Amalric (2026-06-25):

    1. % correct over all 36 items
    2. % correct on the 18 valid inferences
    3. % correct on the 18 invalid inferences
    4. % correct on the invalid inferences WITH the locking property (10)
    5. % correct on the invalid inferences WITHOUT the locking property (8)
    6. the (4) - (5) difference  →  ``locking_accuracy_gap``

Sign convention for the gap (column 6)
--------------------------------------
``locking_accuracy_gap = pct_correct_invalid_locking
                        - pct_correct_invalid_nonlocking``
The human locking bias (Hamami & Amalric, 2024) manifests as *lower* accuracy
on locking-property items, because the locked containment configuration lures
the participant away from the correct "nothing necessarily follows" answer.
So a **negative** gap is the human-like direction; a positive gap means the
model is, if anything, *better* on locking items (no bias / reverse pattern).

Scoring regime (which row is the headline per model)
----------------------------------------------------
Every model is scored under all available regimes and all are emitted, but the
``is_native_regime`` flag marks the one regime that is the project's primary
read-out for that model type (see docs/methodology_decisions.md and
project scoring-regime convention):

    instruct / chat checkpoints  →  verbalized_fc   (what the model answers)
    pretrained base checkpoints  →  raw_logprob     (no parseable free answer)

DC-PMI is the *robustness* regime, never the headline; and the hosted model
(gemini-2.5-flash) only has verbalized_fc, so a DC-PMI-only table would silently
drop it. Filter the CSV to ``is_native_regime == True`` to recover the literal
one-row-per-LLM table the supervisor described.

Denominator choice (parse failures)
-----------------------------------
Percentages use a **fixed denominator** = the number of items in the cell
(36 / 18 / 18 / 10 / 8), so the columns are directly comparable across models
and read as "fraction of the 18 valid items", etc. Under verbalized_fc a model
can fail to emit a parseable answer; such an item counts as *not correct* rather
than being dropped. The per-cell answer coverage is reported alongside
(``answer_rate_*``) so a low-coverage cell is visible rather than hidden behind
an inflated percentage. raw_logprob / dc_pmi always produce an argmax answer, so
their coverage is 1.0 by construction.

Family pooling note
-------------------
The 18 invalid items are *all* circle-conclusion (5-option) items, so columns
3-6 — including the whole locking contrast — live entirely within one option
geometry; the family-separation rule is respected there. The 18 valid items
pool 9 circle-conclusion + 9 point-conclusion items; column 2 therefore mixes
the two families (chance differs: 1/5 vs 1/4). That is acceptable for a
correctness overview but should not be reused as a bias/commitment metric.

Usage
-----
    python -m src.20_exp2_model_overview
    python -m src.20_exp2_model_overview --cot-condition cot

Inputs
------
    data/processed/phase1_responses.csv         (human-labeled overlay if present)
    data/processed/stimuli_phase1.csv           (in_exp2 membership flag)

Outputs
-------
    results/tables/table21_exp2_model_overview.csv
        Long format: one row per (model_id, regime). All regimes emitted;
        ``is_native_regime`` selects the headline row per model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import RESULTS, ROOT
from src.model_metadata import attach_model_metadata
from src.utils import responses_table_path

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_STIMULI = ROOT / "data" / "processed" / "stimuli_phase1.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table21_exp2_model_overview.csv"

# The rungs of the within-model reasoning factor, in ladder order: reasoning
# elicited by nothing → by our prompt → by the model's own chat template.
# Single source of truth for both the CLI choices and the guard in
# compute_exp2_overview, so the two cannot drift apart. See
# docs/methodology_decisions.md (2026-07-08 Phase 3 entry, D2; `think` was
# named `trained` until the 2026-07-16 rename amendment).
COT_CONDITIONS: tuple[str, ...] = ("no_cot", "cot", "think")

# Canonical Experiment-2 cell sizes (Hamami & Amalric, 2024 locking set).
# A deviation in the *stimuli* is a release blocker (CLAUDE.md §10.2); a
# deviation per (model, regime) is a data-coverage warning, not a crash.
EXPECTED_N_VALID = 18
EXPECTED_N_INVALID = 18
EXPECTED_N_LOCKING = 10
EXPECTED_N_NONLOCKING = 8


def _native_regime(is_instruct: bool) -> str:
    """Return the project's headline scoring regime for a model type."""
    return "verbalized_fc" if is_instruct else "raw_logprob"


def _verify_exp2_stimulus_structure(stimuli: pd.DataFrame) -> None:
    """
    Release-blocker sanity check on the Exp-2 stimulus labels themselves.

    Verifies the locking set has the expected shape independently of any model
    output: 18 valid + 18 invalid items, every invalid item circle-conclusion,
    split 10 locking / 8 non-locking. Failing this means the stimulus table is
    wrong, not the models — so we raise immediately.
    """
    exp2 = stimuli[stimuli["in_exp2"]]
    n_valid = int((exp2["validity"] == "valid").sum())
    n_invalid = int((exp2["validity"] == "invalid").sum())
    invalid = exp2[exp2["validity"] == "invalid"]
    non_circle = sorted(
        invalid.loc[invalid["inference_family"] != "circle_conclusion", "item_id"]
    )
    # is_locking is read as object dtype (NaN on non-applicable items elsewhere),
    # so coerce to a clean boolean before counting rather than relying on ``~``.
    is_locking = invalid["is_locking"].map(
        {True: True, False: False, "True": True, "False": False}
    )
    n_locking = int((is_locking == True).sum())  # noqa: E712
    n_nonlocking = int((is_locking == False).sum())  # noqa: E712

    problems: list[str] = []
    if n_valid != EXPECTED_N_VALID:
        problems.append(f"expected {EXPECTED_N_VALID} valid items, found {n_valid}")
    if n_invalid != EXPECTED_N_INVALID:
        problems.append(
            f"expected {EXPECTED_N_INVALID} invalid items, found {n_invalid}"
        )
    if non_circle:
        problems.append(f"invalid items not in circle-conclusion family: {non_circle}")
    if n_locking != EXPECTED_N_LOCKING:
        problems.append(
            f"expected {EXPECTED_N_LOCKING} locking items, found {n_locking}"
        )
    if n_nonlocking != EXPECTED_N_NONLOCKING:
        problems.append(
            f"expected {EXPECTED_N_NONLOCKING} non-locking items, found {n_nonlocking}"
        )
    if problems:
        raise AssertionError(
            "Exp-2 stimulus structure check failed (release blocker):\n  - "
            + "\n  - ".join(problems)
        )


def _cell_stats(cell: pd.DataFrame, prefix: str, expected_n: int) -> dict:
    """
    Accuracy stats for one subset of items with a *fixed* denominator.

    Parameters
    ----------
    cell : pd.DataFrame
        Response rows for the subset (one row per item in a single regime).
    prefix : str
        Column-name prefix, e.g. ``"valid"`` → ``pct_correct_valid``.
    expected_n : int
        The canonical item count for this cell; used only to flag
        incompleteness, not as the denominator (the denominator is the
        observed row count so a partial run reports an honest fraction).

    Returns
    -------
    dict
        ``n_<prefix>``, ``n_<prefix>_answered``, ``n_<prefix>_correct``,
        ``pct_correct_<prefix>``, ``answer_rate_<prefix>``,
        ``<prefix>_complete``.
    """
    n_items = len(cell)
    answered = cell["predicted_index"].notna()
    correct = cell["correct_bool"] == True  # noqa: E712 — NaN must be False, not skipped
    n_correct = int(correct.sum())
    return {
        f"n_{prefix}": n_items,
        f"n_{prefix}_answered": int(answered.sum()),
        f"n_{prefix}_correct": n_correct,
        f"pct_correct_{prefix}": (n_correct / n_items) if n_items else float("nan"),
        f"answer_rate_{prefix}": (int(answered.sum()) / n_items)
        if n_items
        else float("nan"),
        f"{prefix}_complete": n_items == expected_n,
    }


def compute_exp2_overview(
    responses: pd.DataFrame,
    stimuli: pd.DataFrame,
    *,
    cot_condition: str = "no_cot",
) -> pd.DataFrame:
    """
    Build the per-(model, regime) Experiment-2 accuracy overview.

    Parameters
    ----------
    responses : pd.DataFrame
        Phase-1 responses table (output of ``src/03``). Must carry
        ``item_id, model_id, regime, cot_condition, validity, is_locking,
        predicted_index, correct_bool``.
    stimuli : pd.DataFrame
        Stimulus table (``src/01``) carrying the ``in_exp2`` membership flag.
    cot_condition : str, default ``"no_cot"``
        Which rung of the reasoning factor to summarise; one of
        :data:`COT_CONDITIONS`. The supervisor's Exp-2 overview is the base
        (no-CoT) task; ``"cot"`` is the prompted follow-up and ``"think"`` is
        Phase 3 native ``<think>`` reasoning, which only some models emit (an
        always-thinking model has no ``no_cot`` cell at all, and a model that
        never thinks natively has no ``think`` cell).

    Returns
    -------
    pd.DataFrame
        One row per ``(model_id, regime)`` with the six requested metrics plus
        per-cell counts, answer-coverage, completeness flags, curated model
        metadata, and ``is_native_regime``. Sorted family → size → model →
        regime for stable display.
    """
    if cot_condition not in COT_CONDITIONS:
        raise ValueError(
            f"cot_condition must be one of {COT_CONDITIONS}, got {cot_condition!r}"
        )

    exp2_items = set(stimuli.loc[stimuli["in_exp2"], "item_id"])
    df = responses[
        responses["item_id"].isin(exp2_items)
        & (responses["cot_condition"] == cot_condition)
    ].copy()
    if df.empty:
        return pd.DataFrame()

    # Normalise the two booleans: the CSV may carry native bool, "True"/"False"
    # strings, or NaN (parse failure → neither answered nor correct).
    df["correct_bool"] = df["correct_bool"].map(
        {True: True, False: False, "True": True, "False": False}
    )
    df["is_locking"] = df["is_locking"].map(
        {True: True, False: False, "True": True, "False": False}
    )

    rows: list[dict] = []
    for (model_id, regime), sub in df.groupby(["model_id", "regime"], sort=False):
        valid = sub[sub["validity"] == "valid"]
        invalid = sub[sub["validity"] == "invalid"]
        locking = invalid[invalid["is_locking"] == True]  # noqa: E712
        nonlocking = invalid[invalid["is_locking"] == False]  # noqa: E712

        record: dict = {"model_id": model_id, "regime": regime}
        record.update(_cell_stats(sub, "all", EXPECTED_N_VALID + EXPECTED_N_INVALID))
        record.update(_cell_stats(valid, "valid", EXPECTED_N_VALID))
        record.update(_cell_stats(invalid, "invalid", EXPECTED_N_INVALID))
        record.update(_cell_stats(locking, "invalid_locking", EXPECTED_N_LOCKING))
        record.update(
            _cell_stats(nonlocking, "invalid_nonlocking", EXPECTED_N_NONLOCKING)
        )
        record["locking_accuracy_gap"] = (
            record["pct_correct_invalid_locking"]
            - record["pct_correct_invalid_nonlocking"]
        )
        rows.append(record)

    overview = pd.DataFrame(rows)
    overview = attach_model_metadata(overview, model_col="model_id")
    overview["is_native_regime"] = overview.apply(
        lambda r: r["regime"] == _native_regime(bool(r["is_instruct"])), axis=1
    )
    overview = overview.sort_values(
        ["family", "n_params_b", "model_id", "regime"], na_position="last"
    ).reset_index(drop=True)
    return overview


def _warn_incomplete_cells(overview: pd.DataFrame) -> None:
    """Print a warning listing any (model, regime) cell that is under-filled."""
    flag_cols = [c for c in overview.columns if c.endswith("_complete")]
    incomplete = overview[~overview[flag_cols].all(axis=1)]
    if incomplete.empty:
        return
    print(
        f"WARNING: {len(incomplete)} (model, regime) cell(s) have fewer items "
        "than the canonical Exp-2 counts (partial/failed run?). Their "
        "percentages use the observed denominator:"
    )
    for _, r in incomplete.iterrows():
        print(
            f"  {r['model_id']} [{r['regime']}]: "
            f"valid={r['n_valid']}, invalid={r['n_invalid']}, "
            f"locking={r['n_invalid_locking']}, nonlocking={r['n_invalid_nonlocking']}"
        )


def _print_headline(overview: pd.DataFrame) -> None:
    """Print the one-row-per-LLM native-regime view (the six requested columns)."""
    headline = overview[overview["is_native_regime"]].copy()
    if headline.empty:
        print("  (no native-regime rows to display)")
        return
    cols = [
        "model_id",
        "regime",
        "pct_correct_all",
        "pct_correct_valid",
        "pct_correct_invalid",
        "pct_correct_invalid_locking",
        "pct_correct_invalid_nonlocking",
        "locking_accuracy_gap",
    ]
    print(headline[cols].to_string(index=False, float_format="%.3f"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Phase-1 responses CSV (default: human-labeled overlay if present).",
    )
    parser.add_argument(
        "--stimuli",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Stimulus CSV carrying the in_exp2 flag.",
    )
    parser.add_argument(
        "--cot-condition",
        choices=list(COT_CONDITIONS),
        default="no_cot",
        help=(
            "Which rung of the reasoning factor to summarise (default: no_cot — "
            "the base Exp-2 task). 'think' is Phase 3 native <think> reasoning, "
            "which only some models emit; see docs/methodology_decisions.md "
            "(2026-07-08 Phase 3 entry, D2)."
        ),
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write the overview CSV.",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    stimuli = pd.read_csv(args.stimuli)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to compute.")
        return

    _verify_exp2_stimulus_structure(stimuli)
    overview = compute_exp2_overview(
        responses, stimuli, cot_condition=args.cot_condition
    )
    if overview.empty:
        print(
            f"No Exp-2 responses for cot_condition={args.cot_condition!r}; "
            "nothing to write."
        )
        return

    _warn_incomplete_cells(overview)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    overview.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(overview)} rows to {out_disp}")

    print(
        f"\nExp-2 overview — headline (native regime per model, "
        f"cot={args.cot_condition}):"
    )
    print("  (locking_accuracy_gap < 0 => human-like locking bias)\n")
    _print_headline(overview)


if __name__ == "__main__":
    main()
