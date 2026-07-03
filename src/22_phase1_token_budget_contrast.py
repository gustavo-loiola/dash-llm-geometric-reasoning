"""
src/22_phase1_token_budget_contrast.py

Auditable 256-vs-1024 token-budget contrast backing the canonical-bucket
switch (``docs/methodology_decisions.md``, 2026-07-02 entry; the budget
raise itself is the 2026-06-25 entry).

For every model present in **both** responses tables, per
``(regime, cot_condition)``:

- **answer rate** (share of the 78 items with a parsed/derived
  prediction) at each budget — the quantity the budget raise was meant
  to recover for ``verbalized_fc``;
- **fixed-denominator accuracy** (parse failure counts as incorrect,
  the table21 convention — comparable across budgets precisely because
  coverage itself moves) on invalid and valid items;
- **locking accuracy gap** (fixed-denominator accuracy on locking minus
  non-locking circle-conclusion invalid items; negative = human-like) —
  the headline H1 quantity, at each budget;
- **logprob invariance check**: for the no-CoT ``raw_logprob`` /
  ``dc_pmi`` rows the predictions must be identical across buckets
  (the score cache key has no token budget; the tok1024 bucket was
  seeded from the 256 scores), so ``n_pred_mismatch`` must be 0.
  ``n_logprob_mismatch`` separates provenance from substance: a model
  whose ``logprob_full`` values differ was **re-scored** rather than
  seeded (e.g. the Qwen2.5-7B duplicate-dir merge) — hardware
  nondeterminism moves logprobs in the 3rd decimal; what matters
  scientifically is whether any **prediction** flipped.

Models present in only one bucket (e.g. ``Qwen/Qwen3-4B-Base``, which
has no 256-token twin) are excluded by construction and listed on
stdout. Both tables are read as **parser-only baselines** (not the
human-labeled overlays): the 256 bucket has been labeled and the 1024
bucket has not, so overlays would confound the budget contrast with
labeling coverage.

Usage
-----
    python -m src.22_phase1_token_budget_contrast

Inputs
------
    data/processed/phase1_responses.csv           (256-token bucket)
    data/processed/phase1_responses_tok1024.csv   (canonical 1024-token bucket)

Outputs
-------
    results/tables/table23_token_budget_contrast.csv
        One row per (model_id, regime, cot_condition) shared across
        buckets. Columns: n_items, answer_rate_tok256/_tok1024/_delta,
        acc_invalid_tok256/_tok1024/_delta, acc_valid_tok256/_tok1024/
        _delta, locking_gap_tok256/_tok1024/_delta (circle-conclusion
        invalid items; NaN when a side has no locking-labeled
        predictions), n_pred_mismatch (no-CoT logprob rows only; must
        be 0) and n_logprob_mismatch (0 = seeded copy; >0 = re-scored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESPONSES, RESPONSES_TOK256, ROOT, TABLES

DEFAULT_TOK256 = RESPONSES_TOK256
DEFAULT_TOK1024 = RESPONSES
DEFAULT_TABLE = TABLES / "table23_token_budget_contrast.csv"

LOGPROB_REGIMES = ("raw_logprob", "dc_pmi")


def _normalize(responses: pd.DataFrame) -> pd.DataFrame:
    """Coerce the CSV round-trip types the contrast relies on."""
    df = responses.copy()
    if "cot_condition" not in df.columns:
        df["cot_condition"] = "no_cot"
    df["has_prediction"] = df["predicted_index"].astype(str).str.strip() != ""
    # Numeric, not string: the CSV round-trips the same prediction as
    # "4" or "4.0" depending on the per-model dtype at write time.
    df["predicted_index_num"] = pd.to_numeric(df["predicted_index"], errors="coerce")
    df["logprob_full_num"] = (
        pd.to_numeric(df["logprob_full"], errors="coerce")
        if "logprob_full" in df.columns
        else np.nan
    )
    correct = df["correct_bool"].astype(str).str.lower()
    # Fixed-denominator correctness: parse failure ("" round-trip) = 0.
    df["correct_fixed"] = correct.map({"true": 1}).fillna(0).astype(int)
    df["is_locking_str"] = df["is_locking"].astype(str).str.strip()
    return df


def _cell_metrics(cell: pd.DataFrame) -> dict:
    """Answer rate, fixed-denominator accuracies, and the locking gap
    for one (model, regime, cot_condition) slice of one bucket."""
    invalid = cell[cell["validity"] == "invalid"]
    valid = cell[cell["validity"] == "valid"]
    circle_invalid = invalid[invalid["inference_family"] == "circle_conclusion"]
    locking = circle_invalid[circle_invalid["is_locking_str"] == "True"]
    nonlocking = circle_invalid[circle_invalid["is_locking_str"] == "False"]

    def _rate(sub: pd.DataFrame, col: str) -> float:
        return float(sub[col].mean()) if len(sub) else float("nan")

    gap = (
        _rate(locking, "correct_fixed") - _rate(nonlocking, "correct_fixed")
        if len(locking) and len(nonlocking)
        else float("nan")
    )
    return {
        "n_items": len(cell),
        "answer_rate": _rate(cell, "has_prediction"),
        "acc_invalid": _rate(invalid, "correct_fixed"),
        "acc_valid": _rate(valid, "correct_fixed"),
        "locking_gap": gap,
    }


def compute_contrast(
    tok256: pd.DataFrame,
    tok1024: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build the per-(model, regime, cot_condition) budget-contrast table.

    Parameters
    ----------
    tok256, tok1024 : pd.DataFrame
        The two parser-only responses tables (same schema as
        ``phase1_responses.csv``).

    Returns
    -------
    (pd.DataFrame, list[str])
        The contrast table, and the model ids present in only one
        bucket (excluded by construction).
    """
    a = _normalize(tok256)
    b = _normalize(tok1024)
    models_a = set(a["model_id"])
    models_b = set(b["model_id"])
    shared = sorted(models_a & models_b)
    only_one = sorted(models_a ^ models_b)

    rows: list[dict] = []
    for model_id in shared:
        sub_a = a[a["model_id"] == model_id]
        sub_b = b[b["model_id"] == model_id]
        cells = pd.concat(
            [
                sub_a[["regime", "cot_condition"]],
                sub_b[["regime", "cot_condition"]],
            ]
        ).drop_duplicates()
        for _, (regime, cot_condition) in cells.iterrows():
            cell_a = sub_a[
                (sub_a["regime"] == regime) & (sub_a["cot_condition"] == cot_condition)
            ]
            cell_b = sub_b[
                (sub_b["regime"] == regime) & (sub_b["cot_condition"] == cot_condition)
            ]
            if cell_a.empty or cell_b.empty:
                continue
            m_a = _cell_metrics(cell_a)
            m_b = _cell_metrics(cell_b)
            row: dict = {
                "model_id": model_id,
                "regime": regime,
                "cot_condition": cot_condition,
                "n_items": max(m_a["n_items"], m_b["n_items"]),
            }
            for key in ("answer_rate", "acc_invalid", "acc_valid", "locking_gap"):
                row[f"{key}_tok256"] = m_a[key]
                row[f"{key}_tok1024"] = m_b[key]
                row[f"{key}_delta"] = m_b[key] - m_a[key]
            # Logprob-invariance check (seeded scores must be identical):
            # only meaningful for the budget-independent no-CoT logprob rows.
            if regime in LOGPROB_REGIMES and cot_condition == "no_cot":
                joined = cell_a[
                    ["item_id", "predicted_index_num", "logprob_full_num"]
                ].merge(
                    cell_b[["item_id", "predicted_index_num", "logprob_full_num"]],
                    on="item_id",
                    suffixes=("_256", "_1024"),
                )
                pred_a = joined["predicted_index_num_256"]
                pred_b = joined["predicted_index_num_1024"]
                row["n_pred_mismatch"] = int(
                    ((pred_a != pred_b) & ~(pred_a.isna() & pred_b.isna())).sum()
                )
                lp_a = joined["logprob_full_num_256"]
                lp_b = joined["logprob_full_num_1024"]
                row["n_logprob_mismatch"] = int(
                    ((lp_a != lp_b) & ~(lp_a.isna() & lp_b.isna())).sum()
                )
            else:
                row["n_pred_mismatch"] = np.nan
                row["n_logprob_mismatch"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows), only_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tok256",
        type=Path,
        default=DEFAULT_TOK256,
        help="256-token responses CSV (parser-only baseline).",
    )
    parser.add_argument(
        "--tok1024",
        type=Path,
        default=DEFAULT_TOK1024,
        help="1024-token (canonical) responses CSV (parser-only baseline).",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write table23_token_budget_contrast.csv.",
    )
    args = parser.parse_args()

    for path in (args.tok256, args.tok1024):
        if not path.exists():
            print(f"Responses table not found at {path}; nothing to do.")
            return

    tok256 = pd.read_csv(args.tok256, keep_default_na=False)
    tok1024 = pd.read_csv(args.tok1024, keep_default_na=False)
    table, only_one = compute_contrast(tok256, tok1024)
    if table.empty:
        print("No shared (model, regime, cot_condition) cells across buckets.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(table)} rows to {out_disp}")
    if only_one:
        print("Excluded (present in one bucket only): " + ", ".join(only_one))

    mismatches = table[table["n_pred_mismatch"].fillna(0) > 0]
    if mismatches.empty:
        print("Logprob-invariance check: OK (0 no-CoT logprob prediction mismatches).")
    else:
        print("WARNING — logprob PREDICTIONS differ across buckets (expected 0):")
        print(
            mismatches[
                ["model_id", "regime", "n_pred_mismatch", "n_logprob_mismatch"]
            ].to_string(index=False)
        )
    rescored = table[
        (table["n_logprob_mismatch"].fillna(0) > 0) & (table["n_pred_mismatch"] == 0)
    ]["model_id"].unique()
    if len(rescored):
        print(
            "Re-scored (logprobs differ, predictions stable): " + ", ".join(rescored)
        )

    verbalized = table[
        (table["regime"] == "verbalized_fc") & (table["cot_condition"] == "no_cot")
    ]
    if not verbalized.empty:
        print("\nverbalized_fc no-CoT recovery (answer rate 256 -> 1024):")
        cols = [
            "model_id",
            "answer_rate_tok256",
            "answer_rate_tok1024",
            "answer_rate_delta",
            "locking_gap_tok256",
            "locking_gap_tok1024",
            "locking_gap_delta",
        ]
        print(
            verbalized[cols]
            .sort_values("answer_rate_delta", ascending=False)
            .to_string(index=False, float_format="%.3f")
        )


if __name__ == "__main__":
    main()
