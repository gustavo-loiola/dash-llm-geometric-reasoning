"""
src/04_plot_phase1_accuracy.py

Phase 1 / Phase 2 headline figure: per-model accuracy by scoring regime,
split by validity. Bars with bootstrap 95% confidence intervals.
Bootstrap seed is ``RANDOM_SEED`` from ``src.config`` for reproducibility.

A second auxiliary figure splits the same data by inference family
(circle-conclusion vs. point-conclusion) to surface family-specific
effects (e.g. the locking-property bias is family-specific).

Each figure is drawn once per ``cot_condition`` present in the input
responses. The headline ``fig01`` and family-split ``fig02`` are the
no-CoT views; ``fig01_cot`` and ``fig02_cot`` are the matching CoT
views when CoT data is present.

Usage
-----
    python -m src.04_plot_phase1_accuracy

Inputs
------
    data/processed/phase1_responses.csv

Outputs
-------
    results/figures/fig01_phase1_overall_accuracy.{png,pdf}
    results/figures/fig02_phase1_accuracy_by_family.{png,pdf}
    results/figures/fig01_cot_phase1_overall_accuracy.{png,pdf}    (CoT only)
    results/figures/fig02_cot_phase1_accuracy_by_family.{png,pdf}  (CoT only)

Notes
-----
Accuracy is computed over items that produced a prediction
(``predicted_index`` not null). For regime 1 (verbalized FC) on models
that rarely emit a parseable letter commitment, the bar may be empty
or rest on very few items — see the per-bar item counts annotated above
each bar.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES, RANDOM_SEED, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import responses_table_path

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
VALIDITY_ORDER = ["invalid", "valid"]
FAMILY_ORDER = ["circle_conclusion", "point_conclusion"]
FAMILY_LABELS = {
    "circle_conclusion": "Circle conclusion",
    "point_conclusion": "Point conclusion",
}

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_FIG1 = FIGURES / "fig01_phase1_overall_accuracy"
DEFAULT_FIG2 = FIGURES / "fig02_phase1_accuracy_by_family"
DEFAULT_FIG1_COT = FIGURES / "fig01_cot_phase1_overall_accuracy"
DEFAULT_FIG2_COT = FIGURES / "fig02_cot_phase1_accuracy_by_family"

COT_NO = "no_cot"
COT_YES = "cot"
COT_LABELS = {COT_NO: "no-CoT", COT_YES: "with CoT"}

_BOOT_N = 1000


def _prepare(responses: pd.DataFrame) -> pd.DataFrame:
    """Filter to rows that produced a prediction; coerce correct_bool to int.

    A missing ``cot_condition`` column is back-filled to ``"no_cot"`` so
    pre-Phase-2 response CSVs flow through unchanged.
    """
    out = responses.dropna(subset=["predicted_index"]).copy()
    if "cot_condition" not in out.columns:
        out["cot_condition"] = COT_NO
    else:
        out["cot_condition"] = out["cot_condition"].fillna(COT_NO)
    out["correct_int"] = out["correct_bool"].astype(int)
    return out


def _count_table(prepared: pd.DataFrame) -> pd.DataFrame:
    """
    Per (model, regime, cot_condition, validity, family) item count +
    accuracy. The figure shows the visual; this table is printed to
    stdout so a reader can verify which bars are backed by enough items
    to trust their CIs.
    """
    grouped = prepared.groupby(
        ["model_id", "regime", "cot_condition", "inference_family", "validity"],
        sort=False,
        observed=True,
    )
    rows: list[dict] = []
    for (model_id, regime, cot_condition, family, validity), sub in grouped:
        n = len(sub)
        n_correct = int(sub["correct_int"].sum())
        rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "cot_condition": cot_condition,
                "family": family,
                "validity": validity,
                "n_predicted": n,
                "n_correct": n_correct,
                "accuracy": n_correct / n if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _draw_overall(
    prepared: pd.DataFrame,
    output_base: Path,
    cot_condition: str = COT_NO,
) -> None:
    """
    Headline figure: one subplot per model. Within each, x=regime,
    hue=validity, y=accuracy with bootstrap 95% CI. ``cot_condition``
    is annotated in the title and the input is assumed to already be
    filtered to that condition.
    """
    set_default_style()
    models = sorted(prepared["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(4.2 * n_models, 4.2),
        sharey=True,
        squeeze=False,
    )

    for ax, model_id in zip(axes[0], models):
        sub = prepared[prepared["model_id"] == model_id]
        sns.barplot(
            data=sub,
            x="regime",
            y="correct_int",
            hue="validity",
            order=REGIME_ORDER,
            hue_order=VALIDITY_ORDER,
            ax=ax,
            errorbar=("ci", 95),
            n_boot=_BOOT_N,
            seed=RANDOM_SEED,
        )
        ax.set_title(model_id, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(range(len(REGIME_ORDER)))
        ax.set_xticklabels(
            [REGIME_LABELS[r] for r in REGIME_ORDER], rotation=20, ha="right"
        )
        ax.set_xlabel("")
        ax.set_ylabel("Accuracy (over predicted)" if ax is axes[0, 0] else "")
        ax.legend(title="Validity", loc="lower right", framealpha=0.85)

    fig.suptitle(
        f"Phase 1: model accuracy by scoring regime " f"[{COT_LABELS[cot_condition]}]",
        y=1.02,
    )
    fig.tight_layout()

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_by_family(
    prepared: pd.DataFrame,
    output_base: Path,
    cot_condition: str = COT_NO,
) -> None:
    """
    Auxiliary figure: rows = models, cols = inference family.
    Within each cell, x=regime, hue=validity. ``cot_condition`` is
    annotated in the title; the input is assumed to be already filtered
    to that condition.
    """
    set_default_style()
    models = sorted(prepared["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        n_models,
        len(FAMILY_ORDER),
        figsize=(4.2 * len(FAMILY_ORDER), 3.5 * n_models),
        sharey=True,
        squeeze=False,
    )

    for row_idx, model_id in enumerate(models):
        for col_idx, family in enumerate(FAMILY_ORDER):
            ax = axes[row_idx, col_idx]
            sub = prepared[
                (prepared["model_id"] == model_id)
                & (prepared["inference_family"] == family)
            ]
            if sub.empty:
                ax.set_title(
                    f"{model_id} — {FAMILY_LABELS[family]}\n(no data)",
                    fontsize=9,
                )
                ax.set_xticks([])
                continue
            sns.barplot(
                data=sub,
                x="regime",
                y="correct_int",
                hue="validity",
                order=REGIME_ORDER,
                hue_order=VALIDITY_ORDER,
                ax=ax,
                errorbar=("ci", 95),
                n_boot=_BOOT_N,
                seed=RANDOM_SEED,
            )
            ax.set_title(f"{model_id} — {FAMILY_LABELS[family]}", fontsize=9)
            ax.set_ylim(0, 1.12)
            ax.set_xticks(range(len(REGIME_ORDER)))
            ax.set_xticklabels(
                [REGIME_LABELS[r] for r in REGIME_ORDER],
                rotation=20,
                ha="right",
            )
            ax.set_xlabel("")
            ax.set_ylabel("Accuracy" if col_idx == 0 else "")
            ax.get_legend().remove() if ax.get_legend() else None

    # Single legend for the whole figure.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            title="Validity",
            loc="upper right",
            framealpha=0.85,
        )
    fig.suptitle(
        f"Phase 1: accuracy by inference family " f"[{COT_LABELS[cot_condition]}]",
        y=1.00,
    )
    fig.tight_layout()

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the phase 1 responses CSV (default: data/processed/phase1_responses.csv).",
    )
    parser.add_argument(
        "--fig1-base",
        type=Path,
        default=DEFAULT_FIG1,
        help="Output stem for the no-CoT overall-accuracy figure (no extension).",
    )
    parser.add_argument(
        "--fig2-base",
        type=Path,
        default=DEFAULT_FIG2,
        help="Output stem for the no-CoT per-family figure (no extension).",
    )
    parser.add_argument(
        "--fig1-cot-base",
        type=Path,
        default=DEFAULT_FIG1_COT,
        help="Output stem for the CoT overall-accuracy figure (no extension).",
    )
    parser.add_argument(
        "--fig2-cot-base",
        type=Path,
        default=DEFAULT_FIG2_COT,
        help="Output stem for the CoT per-family figure (no extension).",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to plot.")
        return

    prepared = _prepare(responses)
    if prepared.empty:
        print(f"All rows in {args.input} have predicted_index=NaN; nothing to plot.")
        return

    written: list[Path] = []
    for cot_condition, fig1_base, fig2_base in (
        (COT_NO, args.fig1_base, args.fig2_base),
        (COT_YES, args.fig1_cot_base, args.fig2_cot_base),
    ):
        sub = prepared[prepared["cot_condition"] == cot_condition]
        if sub.empty:
            continue
        _draw_overall(sub, fig1_base, cot_condition=cot_condition)
        _draw_by_family(sub, fig2_base, cot_condition=cot_condition)
        written.extend([fig1_base, fig2_base])

    for base in written:
        try:
            rel = base.relative_to(ROOT)
        except ValueError:
            rel = base
        print(f"Wrote {rel}.png and {rel}.pdf")

    print("\nPer-cell counts (n_predicted is the number of items in that bar):")
    print(_count_table(prepared).to_string(index=False))


if __name__ == "__main__":
    main()
