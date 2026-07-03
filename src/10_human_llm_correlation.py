"""
src/10_human_llm_correlation.py

Per-item human↔LLM correlation analysis.

For each ``(model_id, regime, cot_condition)`` cell, this script
matches the LLM's per-item accuracy against the human per-item accuracy
on the **same PPCC items**, and reports:

- Pearson r and 95% CI (Fisher z-transform).
- Spearman ρ (rank-based, robust to non-linearity).
- A scatter plot (one panel per cell, x = human accuracy, y = LLM
  accuracy) with the identity line and a least-squares fit overlaid.

Cells are restricted to PPCC items where **both** sides have data on
the same item (the intersection). For Exp 2's 18-item invalid set the
intersection is 18; for Exp 1's 70 items the intersection can reach
~70 if the LLM ran on all of them. The minimum n for a correlation is
4 items.

Inputs
------
    data/processed/phase1_responses.csv
        LLM per-item responses (must carry ``predicted_index`` and
        ``correct_bool``). Produced by ``03_compute_phase1_responses.py``.
    data/processed/human_per_item_rates.csv
        Human per-item accuracy by experiment. Produced by
        ``09_compute_human_rates.py``.

Outputs
-------
    results/tables/table05_human_llm_correlation.csv
        One row per ``(model_id, regime, cot_condition, experiment)``.
        Columns: ``n_items``, ``pearson_r``, ``pearson_p``,
        ``pearson_ci_lower``, ``pearson_ci_upper``, ``spearman_rho``,
        ``spearman_p``, ``llm_mean_accuracy``, ``human_mean_accuracy``.
    results/figures/fig08_human_llm_correlation.{png,pdf}
        Scatter plot grid: rows = ``(model_id, regime, cot_condition)``,
        cols = experiment. Per-panel Pearson r and n annotated.

Usage
-----
    python -m src.10_human_llm_correlation

Notes
-----
The LLM accuracy is computed on items with a parseable prediction;
items with ``predicted_index = NaN`` are dropped. Per-item LLM accuracy
is binary (one trial per item per model per regime), so the correlation
is between **a binary LLM accuracy vector and a continuous human rate**.
This is a known mismatch in the literature — Lampinen et al. (2024)
handle it the same way (correlating per-item % correct on each side);
we follow that convention here. A Bayesian per-item difficulty model
is a planned upgrade for a later phase.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import responses_table_path

DEFAULT_RESPONSES = responses_table_path()  # human-labeled overlay if present
DEFAULT_HUMAN_RATES = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table05_human_llm_correlation.csv"
DEFAULT_FIG = FIGURES / "fig08_human_llm_correlation"

MIN_ITEMS_FOR_CORRELATION = 4


def _llm_per_item_accuracy(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce the long-format responses to one row per
    ``(model_id, regime, cot_condition, problem_number)`` carrying the
    per-item binary accuracy (1 = correct, 0 = wrong, NaN = no
    prediction).

    Each (model, regime, cot, item) cell has at most one trial in the
    Phase 1/2 design, so the reduction is identity for those that have
    a parseable prediction.

    ``correct_bool`` round-trips through the CSV as ``"True"`` /
    ``"False"`` / empty strings (the Python ``None`` from 03 becomes
    ``""``); coerce explicitly.
    """
    df = responses.copy()
    # Drop rows with no parsed prediction *before* coercing correct_bool
    # so the mapping doesn't need to handle the empty case.
    if "predicted_index" in df.columns:
        df = df[df["predicted_index"].astype(str) != ""]
        df = df.dropna(subset=["predicted_index"])
    if "cot_condition" not in df.columns:
        df["cot_condition"] = "no_cot"
    if df["correct_bool"].dtype == object:
        accuracy = (
            df["correct_bool"].astype(str).str.lower().map({"true": 1, "false": 0})
        )
    else:
        accuracy = df["correct_bool"].astype(int)
    df = df.assign(accuracy=accuracy)
    df = df.dropna(subset=["accuracy"])
    df["accuracy"] = df["accuracy"].astype(int)
    return df[
        ["model_id", "regime", "cot_condition", "problem_number", "accuracy"]
    ].copy()


def _pearson_fisher_ci(
    r: float,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """95 % CI on Pearson r via the Fisher z-transform."""
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    z_crit = 1.959963984540054  # two-sided 95%
    lo_z = z - z_crit * se
    hi_z = z + z_crit * se
    return math.tanh(lo_z), math.tanh(hi_z)


def compute_correlations(
    responses: pd.DataFrame,
    human_rates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Per (model_id, regime, cot_condition, experiment) cell, correlate
    LLM per-item accuracy against human per-item accuracy on the
    common PPCC items.
    """
    llm_per_item = _llm_per_item_accuracy(responses)
    if llm_per_item.empty or human_rates.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    cells = (
        llm_per_item[["model_id", "regime", "cot_condition"]]
        .drop_duplicates()
        .sort_values(["model_id", "regime", "cot_condition"])
    )
    experiments = sorted(human_rates["experiment"].unique())

    for _, (model_id, regime, cot_condition) in cells.iterrows():
        llm_sub = llm_per_item[
            (llm_per_item["model_id"] == model_id)
            & (llm_per_item["regime"] == regime)
            & (llm_per_item["cot_condition"] == cot_condition)
        ].set_index("problem_number")["accuracy"]
        for exp in experiments:
            human_sub = human_rates[
                (human_rates["experiment"] == exp)
                & (human_rates["problem_number"] != "")
            ].set_index("problem_number")["accuracy"]
            common = llm_sub.index.intersection(human_sub.index)
            n_items = len(common)
            if n_items < MIN_ITEMS_FOR_CORRELATION:
                continue
            llm_vec = llm_sub.loc[common].astype(float).to_numpy()
            human_vec = human_sub.loc[common].astype(float).to_numpy()
            # Skip degenerate vectors (no variance on either side).
            if (np.std(llm_vec) == 0) or (np.std(human_vec) == 0):
                rows.append(
                    {
                        "model_id": model_id,
                        "regime": regime,
                        "cot_condition": cot_condition,
                        "experiment": int(exp),
                        "n_items": n_items,
                        "pearson_r": float("nan"),
                        "pearson_p": float("nan"),
                        "pearson_ci_lower": float("nan"),
                        "pearson_ci_upper": float("nan"),
                        "spearman_rho": float("nan"),
                        "spearman_p": float("nan"),
                        "llm_mean_accuracy": float(llm_vec.mean()),
                        "human_mean_accuracy": float(human_vec.mean()),
                        "note": "constant accuracy on one side; correlation undefined",
                    }
                )
                continue
            p_r = pearsonr(llm_vec, human_vec)
            s_r = spearmanr(llm_vec, human_vec)
            ci_lo, ci_hi = _pearson_fisher_ci(float(p_r.statistic), n_items)
            rows.append(
                {
                    "model_id": model_id,
                    "regime": regime,
                    "cot_condition": cot_condition,
                    "experiment": int(exp),
                    "n_items": n_items,
                    "pearson_r": float(p_r.statistic),
                    "pearson_p": float(p_r.pvalue),
                    "pearson_ci_lower": float(ci_lo),
                    "pearson_ci_upper": float(ci_hi),
                    "spearman_rho": float(s_r.statistic),
                    "spearman_p": float(s_r.pvalue),
                    "llm_mean_accuracy": float(llm_vec.mean()),
                    "human_mean_accuracy": float(human_vec.mean()),
                    "note": "",
                }
            )
    return pd.DataFrame(rows)


def _draw_scatter_grid(
    correlations: pd.DataFrame,
    responses: pd.DataFrame,
    human_rates: pd.DataFrame,
    output_base: Path,
) -> None:
    """
    Scatter-plot grid: one row per ``(model_id, regime, cot_condition)``,
    one column per experiment. x = human accuracy, y = LLM accuracy on
    the shared items.
    """
    set_default_style()
    if correlations.empty:
        return

    llm_per_item = _llm_per_item_accuracy(responses)
    rows = (
        correlations[["model_id", "regime", "cot_condition"]]
        .drop_duplicates()
        .sort_values(["model_id", "regime", "cot_condition"])
        .reset_index(drop=True)
    )
    experiments = sorted(correlations["experiment"].unique())
    n_rows = len(rows)
    n_cols = len(experiments)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.3 * n_cols, 2.8 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for ri, (_, row) in enumerate(rows.iterrows()):
        llm_sub = llm_per_item[
            (llm_per_item["model_id"] == row["model_id"])
            & (llm_per_item["regime"] == row["regime"])
            & (llm_per_item["cot_condition"] == row["cot_condition"])
        ].set_index("problem_number")["accuracy"]
        for ci, exp in enumerate(experiments):
            ax = axes[ri, ci]
            human_sub = human_rates[
                (human_rates["experiment"] == exp)
                & (human_rates["problem_number"] != "")
            ].set_index("problem_number")["accuracy"]
            common = llm_sub.index.intersection(human_sub.index)
            if len(common) < MIN_ITEMS_FOR_CORRELATION:
                ax.set_title(f"Exp {exp}\n(n<{MIN_ITEMS_FOR_CORRELATION})", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            x = human_sub.loc[common].astype(float).to_numpy()
            y = llm_sub.loc[common].astype(float).to_numpy()
            ax.scatter(x, y, s=14, alpha=0.7, edgecolor="black", linewidth=0.4)
            ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.6)
            if (np.std(x) > 0) and (np.std(y) > 0) and len(common) >= 3:
                slope, intercept = np.polyfit(x, y, 1)
                xs = np.array([0.0, 1.0])
                ax.plot(xs, slope * xs + intercept, "-", color="black", linewidth=0.8)
            cell = correlations[
                (correlations["model_id"] == row["model_id"])
                & (correlations["regime"] == row["regime"])
                & (correlations["cot_condition"] == row["cot_condition"])
                & (correlations["experiment"] == exp)
            ]
            if not cell.empty:
                r_val = cell.iloc[0]["pearson_r"]
                r_str = (
                    "n/a"
                    if (isinstance(r_val, float) and math.isnan(r_val))
                    else f"r={r_val:.2f}"
                )
                ax.set_title(
                    f"Exp {exp} · {r_str} · n={int(cell.iloc[0]['n_items'])}",
                    fontsize=8,
                )
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            if ci == 0:
                label = (
                    f"{row['model_id']}\n{REGIME_LABELS.get(row['regime'], row['regime'])}"
                    f" / {row['cot_condition']}"
                )
                ax.set_ylabel(label, fontsize=7)
            if ri == n_rows - 1:
                ax.set_xlabel("human accuracy", fontsize=8)

    fig.suptitle("Per-item human↔LLM accuracy correlation", y=1.00, fontsize=10)
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--responses",
        type=Path,
        default=DEFAULT_RESPONSES,
        help="Path to phase1_responses.csv.",
    )
    parser.add_argument(
        "--human-rates",
        type=Path,
        default=DEFAULT_HUMAN_RATES,
        help="Path to human_per_item_rates.csv.",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write the correlation table.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for the scatter-grid figure (no extension).",
    )
    args = parser.parse_args()

    if not args.responses.exists():
        print(f"LLM responses not found at {args.responses}; nothing to do.")
        return
    if not args.human_rates.exists():
        print(
            f"Human rates not found at {args.human_rates}. Run "
            "`python -m src.09_compute_human_rates` first."
        )
        return

    responses = pd.read_csv(args.responses, keep_default_na=False)
    human_rates = pd.read_csv(args.human_rates)
    # `responses` carries blanks as "" for `is_locking` etc; we don't
    # need those here.

    correlations = compute_correlations(responses, human_rates)
    if correlations.empty:
        print("No (model, regime, exp) cells have enough overlap to correlate.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    correlations.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(correlations)} rows to {out_disp}")

    _draw_scatter_grid(correlations, responses, human_rates, args.output_fig_base)
    try:
        fig_disp = args.output_fig_base.relative_to(ROOT)
    except ValueError:
        fig_disp = args.output_fig_base
    print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")

    print("\nPer-cell summary:")
    cols = [
        "model_id",
        "regime",
        "cot_condition",
        "experiment",
        "n_items",
        "pearson_r",
        "pearson_p",
        "spearman_rho",
        "llm_mean_accuracy",
        "human_mean_accuracy",
    ]
    print(correlations[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
