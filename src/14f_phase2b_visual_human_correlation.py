"""
src/14f_phase2b_visual_human_correlation.py

Phase 2b vision↔human per-item correlation (vision analog of
``10_human_llm_correlation.py``). Pre-registered in
docs/methodology_decisions.md (2026-06-22 vision-supplementary-analyses
entry, analysis 4).

PRIMARY (clean): per-item **accuracy** correlation. For each
``(model_id, regime, image_condition)`` cell we match the model's per-item
accuracy against the human Exp-4 per-item accuracy on the shared PPCC items
(``human_per_item_rates.csv``, ``experiment == 4``) and report Pearson r
(Fisher-z 95% CI) and Spearman ρ.

CAVEAT (must be respected — see the methodology entry): H&A 2024 Exp 4 is
**between-subjects** (a locked-group of n=31 vs a nonlocked-group of n=25 saw
*different* diagrams), whereas the LLM design is **within-model** (each model
sees both). The human per-item table carries no image-condition split, so this
is NOT an item-level paired bias correlation — it correlates per-item
*accuracy* only. The two human aggregate cells
(``human_aggregates.csv``, Exp 4) are surfaced as a **descriptive reference**
in the figure and printed summary, explicitly labeled between-subjects. Each
correlation row also carries a ``human_design`` flag and a ``note`` recording
this. No item-level human *bias* correlation is claimed.

Inputs
------
    data/processed/exp4_visual_responses.csv      (or *_labeled.csv if present)
    data/processed/human_per_item_rates.csv       (experiment == 4 rows used)
    data/processed/human_aggregates.csv           (Exp-4 descriptive reference)

Outputs
-------
    results/tables/table13_exp4_visual_human_correlation.csv
    results/figures/fig15_exp4_visual_human_correlation.{png,pdf}

Usage
-----
    python -m src.14f_phase2b_visual_human_correlation
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import load_visual_responses_table, visual_responses_table_path

DEFAULT_HUMAN_RATES = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_HUMAN_AGG = DATA_PROCESSED / "human_aggregates.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table13_exp4_visual_human_correlation.csv"
DEFAULT_FIG = FIGURES / "fig15_exp4_visual_human_correlation"

EXPERIMENT = 4
MIN_ITEMS_FOR_CORRELATION = 4
HUMAN_DESIGN = "between-subjects (Exp 4)"
CAVEAT_NOTE = (
    "accuracy correlation only; human Exp-4 is between-subjects vs "
    "within-model LLM, so no item-level bias correlation is claimed"
)


def _llm_per_item_accuracy(responses: pd.DataFrame) -> pd.DataFrame:
    """One row per (model_id, regime, image_condition, problem_number) with the
    per-item binary accuracy. Mirrors ``10._llm_per_item_accuracy`` but keyed on
    image_condition instead of cot_condition."""
    df = responses.copy()
    df = df[df["predicted_index"].astype(str) != ""]
    df = df.dropna(subset=["predicted_index"])
    if df["correct_bool"].dtype == object:
        accuracy = df["correct_bool"].astype(str).str.lower().map(
            {"true": 1, "false": 0}
        )
    else:
        accuracy = df["correct_bool"].astype(int)
    df = df.assign(accuracy=accuracy).dropna(subset=["accuracy"])
    df["accuracy"] = df["accuracy"].astype(int)
    return df[
        ["model_id", "regime", "image_condition", "problem_number", "accuracy"]
    ].copy()


def _pearson_fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """95% CI on Pearson r via the Fisher z-transform (identical to ``10``)."""
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    z_crit = 1.959963984540054
    return math.tanh(z - z_crit * se), math.tanh(z + z_crit * se)


def compute_correlations(
    responses: pd.DataFrame,
    human_rates: pd.DataFrame,
) -> pd.DataFrame:
    """Per (model, regime, image_condition): correlate model per-item accuracy
    against human Exp-4 per-item accuracy on the shared PPCC items."""
    llm = _llm_per_item_accuracy(responses)
    if llm.empty or human_rates.empty:
        return pd.DataFrame()
    human_sub = human_rates[
        (human_rates["experiment"] == EXPERIMENT)
        & (human_rates["problem_number"].astype(str) != "")
    ].set_index("problem_number")["accuracy"]
    if human_sub.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    cells = (
        llm[["model_id", "regime", "image_condition"]]
        .drop_duplicates()
        .sort_values(["model_id", "regime", "image_condition"])
    )
    for _, (model_id, regime, cond) in cells.iterrows():
        llm_sub = llm[
            (llm["model_id"] == model_id)
            & (llm["regime"] == regime)
            & (llm["image_condition"] == cond)
        ].set_index("problem_number")["accuracy"]
        common = llm_sub.index.intersection(human_sub.index)
        n_items = len(common)
        if n_items < MIN_ITEMS_FOR_CORRELATION:
            continue
        llm_vec = llm_sub.loc[common].astype(float).to_numpy()
        human_vec = human_sub.loc[common].astype(float).to_numpy()
        base = {
            "model_id": model_id, "regime": regime, "image_condition": cond,
            "experiment": EXPERIMENT, "n_items": n_items,
            "llm_mean_accuracy": float(llm_vec.mean()),
            "human_mean_accuracy": float(human_vec.mean()),
            "human_design": HUMAN_DESIGN, "note": CAVEAT_NOTE,
        }
        if (np.std(llm_vec) == 0) or (np.std(human_vec) == 0):
            rows.append(
                {
                    **base,
                    "pearson_r": float("nan"), "pearson_p": float("nan"),
                    "pearson_ci_lower": float("nan"), "pearson_ci_upper": float("nan"),
                    "spearman_rho": float("nan"), "spearman_p": float("nan"),
                    "note": "constant accuracy on one side; correlation undefined",
                }
            )
            continue
        p_r = pearsonr(llm_vec, human_vec)
        s_r = spearmanr(llm_vec, human_vec)
        ci_lo, ci_hi = _pearson_fisher_ci(float(p_r.statistic), n_items)
        rows.append(
            {
                **base,
                "pearson_r": float(p_r.statistic), "pearson_p": float(p_r.pvalue),
                "pearson_ci_lower": float(ci_lo), "pearson_ci_upper": float(ci_hi),
                "spearman_rho": float(s_r.statistic), "spearman_p": float(s_r.pvalue),
            }
        )
    return pd.DataFrame(rows)


def _human_reference(human_agg: pd.DataFrame) -> str:
    """One-line between-subjects descriptive reference from the Exp-4 cells."""
    if human_agg.empty:
        return ""
    exp4 = human_agg[human_agg["experiment"] == EXPERIMENT]
    parts = [
        f"{r['cell']}: {r['mean_accuracy']:.2f} (n={int(r['n_participants'])})"
        for _, r in exp4.iterrows()
    ]
    return "; ".join(parts)


def _draw_scatter_grid(
    correlations: pd.DataFrame,
    responses: pd.DataFrame,
    human_rates: pd.DataFrame,
    human_ref: str,
    output_base: Path,
) -> None:
    """Scatter grid: one panel per (model, regime, image_condition).
    x = human accuracy, y = model accuracy on shared Exp-4 items."""
    if correlations.empty:
        return
    set_default_style()
    llm = _llm_per_item_accuracy(responses)
    human_sub = human_rates[
        (human_rates["experiment"] == EXPERIMENT)
        & (human_rates["problem_number"].astype(str) != "")
    ].set_index("problem_number")["accuracy"]

    cells = correlations[["model_id", "regime", "image_condition"]].drop_duplicates()
    cells = cells.sort_values(["model_id", "regime", "image_condition"]).reset_index(
        drop=True
    )
    n = len(cells)
    n_cols = min(4, max(1, n))
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.3 * n_cols, 3.0 * n_rows),
        sharex=True, sharey=True, squeeze=False,
    )
    for idx in range(n_rows * n_cols):
        ax = axes[idx // n_cols][idx % n_cols]
        if idx >= n:
            ax.axis("off")
            continue
        row = cells.iloc[idx]
        llm_sub = llm[
            (llm["model_id"] == row["model_id"])
            & (llm["regime"] == row["regime"])
            & (llm["image_condition"] == row["image_condition"])
        ].set_index("problem_number")["accuracy"]
        common = llm_sub.index.intersection(human_sub.index)
        x = human_sub.loc[common].astype(float).to_numpy()
        y = llm_sub.loc[common].astype(float).to_numpy()
        ax.scatter(x, y, s=16, alpha=0.7, edgecolor="black", linewidth=0.4)
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.6)
        if (np.std(x) > 0) and (np.std(y) > 0) and len(common) >= 3:
            slope, intercept = np.polyfit(x, y, 1)
            xs = np.array([0.0, 1.0])
            ax.plot(xs, slope * xs + intercept, "-", color="black", linewidth=0.8)
        cell = correlations.iloc[idx]
        r_val = cell["pearson_r"]
        r_str = "n/a" if (isinstance(r_val, float) and math.isnan(r_val)) else f"r={r_val:.2f}"
        ax.set_title(
            f"{row['model_id'].split('/')[-1]}\n"
            f"{REGIME_LABELS.get(row['regime'], row['regime'])} · {row['image_condition']}"
            f" · {r_str} · n={int(cell['n_items'])}",
            fontsize=7,
        )
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        if idx % n_cols == 0:
            ax.set_ylabel("model accuracy", fontsize=8)
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel("human accuracy", fontsize=8)

    caption = "Per-item vision↔human accuracy correlation (Exp 4)"
    if human_ref:
        caption += (
            f"\nHuman reference (between-subjects, valid items): {human_ref}"
        )
    fig.suptitle(caption, y=1.0, fontsize=9)
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--human-rates", type=Path, default=DEFAULT_HUMAN_RATES)
    parser.add_argument("--human-agg", type=Path, default=DEFAULT_HUMAN_AGG)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if args.input is not None:
        responses = pd.read_csv(args.input, encoding="utf-8", keep_default_na=False)
        src_path = args.input
    else:
        responses = load_visual_responses_table()
        src_path = visual_responses_table_path()
    if responses.empty:
        print(f"No vision responses in {_display(src_path)}; nothing to do.")
        return
    if not args.human_rates.exists():
        print(
            f"Human rates not found at {args.human_rates}. Run "
            "`python -m src.09_compute_human_rates` first."
        )
        return

    human_rates = pd.read_csv(args.human_rates)
    human_agg = (
        pd.read_csv(args.human_agg) if args.human_agg.exists() else pd.DataFrame()
    )
    human_ref = _human_reference(human_agg)

    correlations = compute_correlations(responses, human_rates)
    if correlations.empty:
        print(
            f"No (model, regime, image_condition) cell shares ≥"
            f"{MIN_ITEMS_FOR_CORRELATION} Exp-4 items with the human data."
        )
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    correlations.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Read {_display(src_path)}")
    print(f"Wrote {len(correlations)} rows to {_display(args.output_table)}")

    _draw_scatter_grid(
        correlations, responses, human_rates, human_ref, args.output_fig_base
    )
    print(
        f"Wrote {_display(args.output_fig_base)}.png and "
        f"{_display(args.output_fig_base)}.pdf"
    )
    if human_ref:
        print(f"\nHuman Exp-4 reference (between-subjects, descriptive): {human_ref}")
    print(f"\nCAVEAT: {CAVEAT_NOTE}")
    cols = [
        "model_id", "regime", "image_condition", "n_items",
        "pearson_r", "pearson_p", "spearman_rho",
        "llm_mean_accuracy", "human_mean_accuracy",
    ]
    print(correlations[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
