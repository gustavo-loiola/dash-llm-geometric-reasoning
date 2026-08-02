"""
src/25_competence_vs_alignment.py

The competence–alignment dissociation (2026-07-07 methodology entry,
sub-decision b) — the organizing "spine" of the supervisor-question program.

On a *bias* task the human signal (the locking bias) is an **error**, so
competence and human-likeness can move in opposite directions: a stronger model
resists the lure, scores higher, and thereby looks *less* like the biased human.
This script tests that directly. It joins:

- **competence** = balanced accuracy ``mean(pct_correct_valid,
  pct_correct_invalid)`` read from ``table21`` (no recompute); and
- **alignment** = the direction (Spearman ρ) and level (mean signed gap,
  RMSE-to-human) components from ``table25`` on the headline locking cell
  (verbalized_fc, no_cot, Exp 2, circle-conclusion),

then reports, per regime and across the panel, the Spearman correlation between
competence and each alignment component (the "dissociation" rows). The headline
reading is whether competence buys *direction* alignment while costing *level*
alignment. This is observational (one point per model), not a causal claim.

Usage
-----
    python -m src.25_competence_vs_alignment

Inputs
------
    results/tables/table21_exp2_model_overview.csv     (from src/20)
    results/tables/table25_human_alignment.csv         (from src/24)

Outputs
-------
    results/tables/table26_competence_alignment.csv
        ``row_type="model"``: one row per (model_id, regime) with competence +
        the headline-cell alignment components + metadata.
        ``row_type="dissociation"``: one row per (regime, component) with the
        panel-level Spearman between balanced accuracy and that component.
    results/figures/fig25_competence_alignment.{png,pdf}
        Two scatters on the headline regime — competence vs direction, and
        competence vs level — with the panel Spearman annotated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DATA_PROCESSED, FIGURES, RESULTS
from src.utils import display_path as _display

DEFAULT_TABLE21 = RESULTS / "tables" / "table21_exp2_model_overview.csv"
DEFAULT_TABLE25 = RESULTS / "tables" / "table25_human_alignment.csv"
DEFAULT_DECONFOUND = DATA_PROCESSED / "table25b_locking_deconfound.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table26_competence_alignment.csv"
DEFAULT_FIG = FIGURES / "fig25_competence_alignment"

# Headline alignment cell (matches src/24) and the instruct-headline regime for
# the figure. table26 carries every regime; the figure shows one.
HEADLINE_COT = "no_cot"
HEADLINE_EXP = 2
HEADLINE_FAMILY = "circle_conclusion"
HEADLINE_REGIME = "verbalized_fc"

# Alignment components crossed against competence. Sign note: for mean_signed_gap
# a *larger positive* value means the LLM beats the biased human (worse level
# alignment); for spearman_rho larger means better direction alignment.
COMPONENTS: list[tuple[str, str]] = [
    ("spearman_rho", "direction (Spearman ρ)"),
    ("mean_signed_gap", "level (mean signed gap)"),
    ("rmse_to_human", "level (RMSE to human)"),
]


def build_model_table(table21: pd.DataFrame, table25: pd.DataFrame) -> pd.DataFrame:
    """Join competence (table21, per model×regime) to the headline-cell alignment
    components (table25). One row per (model_id, regime)."""
    comp = table21[
        [
            "model_id",
            "regime",
            "pct_correct_valid",
            "pct_correct_invalid",
            "pct_correct_invalid_locking",
            "locking_accuracy_gap",
            "family",
            "n_params_b",
            "is_instruct",
        ]
    ].copy()
    comp["balanced_acc"] = comp[["pct_correct_valid", "pct_correct_invalid"]].mean(
        axis=1
    )

    align = table25[
        (table25["cot_condition"] == HEADLINE_COT)
        & (table25["experiment"] == HEADLINE_EXP)
        & (table25["inference_family"] == HEADLINE_FAMILY)
    ][
        [
            "model_id",
            "regime",
            "n_items",
            "spearman_rho",
            "rmse_to_human",
            "mean_signed_gap",
            "locking_commitment_rate",
        ]
    ].copy()

    merged = comp.merge(align, on=["model_id", "regime"], how="inner")
    merged.insert(0, "row_type", "model")
    return merged


def compute_dissociation(model_table: pd.DataFrame) -> pd.DataFrame:
    """Per (regime, component): panel-level Spearman between balanced accuracy and
    the alignment component, over models with both defined."""
    rows: list[dict] = []
    for regime, sub in model_table.groupby("regime"):
        for col, _label in COMPONENTS:
            pair = sub[["balanced_acc", col]].dropna()
            if len(pair) < 4 or pair["balanced_acc"].std() == 0 or pair[col].std() == 0:
                rho, p = float("nan"), float("nan")
            else:
                res = spearmanr(pair["balanced_acc"], pair[col])
                rho, p = float(res.statistic), float(res.pvalue)
            rows.append(
                {
                    "row_type": "dissociation",
                    "regime": regime,
                    "component": col,
                    "panel_spearman_rho": rho,
                    "panel_spearman_p": p,
                    "n_models": int(len(pair)),
                }
            )
    return pd.DataFrame(rows)


def compute_deconfounded_dissociation(deconfound: pd.DataFrame) -> pd.DataFrame:
    """Panel Spearman of non-locking competence vs the locking-only signed gap, per
    regime (methodology 2026-07-08, sub-decision i).

    ``deconfound`` (from ``src/24``'s ``table25b``) measures competence and level on
    **disjoint** item sets, so a surviving positive correlation here — unlike the
    ``mean_signed_gap`` row of ``compute_dissociation`` — cannot be a shared-variance
    artifact. A collapse toward 0 means the level dissociation was mostly definitional.
    """
    rows: list[dict] = []
    if deconfound.empty:
        return pd.DataFrame(rows)
    for regime, sub in deconfound.groupby("regime"):
        pair = sub[["nonlocking_competence", "locking_signed_gap"]].dropna()
        if (
            len(pair) < 4
            or pair["nonlocking_competence"].std() == 0
            or pair["locking_signed_gap"].std() == 0
        ):
            rho, p = float("nan"), float("nan")
        else:
            res = spearmanr(pair["nonlocking_competence"], pair["locking_signed_gap"])
            rho, p = float(res.statistic), float(res.pvalue)
        rows.append(
            {
                "row_type": "dissociation_deconfounded",
                "regime": regime,
                "component": "locking_signed_gap",
                "panel_spearman_rho": rho,
                "panel_spearman_p": p,
                "n_models": int(len(pair)),
            }
        )
    return pd.DataFrame(rows)


def _draw_dissociation(
    model_table: pd.DataFrame,
    dissociation: pd.DataFrame,
    deconfound: pd.DataFrame,
    deconf_diss: pd.DataFrame,
    output_base: Path,
) -> None:
    """Scatters on the headline regime: competence vs direction, competence vs level,
    and (deconfounded) non-locking competence vs the locking-only level gap."""
    from src.plotting import set_default_style

    set_default_style()
    cell = model_table[
        (model_table["regime"] == HEADLINE_REGIME) & model_table["n_params_b"].notna()
    ].copy()
    if cell.empty:
        return
    families = sorted(cell["family"].dropna().unique())
    palette = dict(
        zip(families, plt.cm.tab10(np.linspace(0, 1, max(len(families), 1))))
    )

    deco_cell = pd.DataFrame()
    if not deconfound.empty:
        fam_map = model_table[["model_id", "family"]].drop_duplicates()
        deco_cell = deconfound[deconfound["regime"] == HEADLINE_REGIME].merge(
            fam_map, on="model_id", how="left"
        )

    n_panels = 3 if not deco_cell.empty else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.6))
    diss = dissociation[dissociation["regime"] == HEADLINE_REGIME].set_index(
        "component"
    )
    panels = [
        ("spearman_rho", "direction (Spearman ρ)"),
        ("mean_signed_gap", "level (mean signed gap)"),
    ]
    for ax, (col, ylabel) in zip(axes, panels):
        pair = cell.dropna(subset=["balanced_acc", col])
        for fam in families:
            sub = pair[pair["family"] == fam]
            ax.scatter(
                sub["balanced_acc"],
                sub[col],
                color=palette.get(fam),
                s=34,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.3,
                label=fam,
            )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
        ax.set_xlabel("balanced accuracy (competence)")
        ax.set_ylabel(ylabel)
        if col in diss.index:
            rho = diss.loc[col, "panel_spearman_rho"]
            p = diss.loc[col, "panel_spearman_p"]
            ax.set_title(f"ρ_panel = {rho:.2f} (p = {p:.3f})", fontsize=9)

    if not deco_cell.empty:
        ax = axes[2]
        for fam in families:
            sub = deco_cell[deco_cell["family"] == fam]
            ax.scatter(
                sub["nonlocking_competence"],
                sub["locking_signed_gap"],
                color=palette.get(fam),
                s=34,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.3,
                label=fam,
            )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
        ax.set_xlabel("competence on non-locking items")
        ax.set_ylabel("level gap on locking items (LLM − human)")
        drow = deconf_diss[deconf_diss["regime"] == HEADLINE_REGIME]
        if not drow.empty:
            rho = float(drow["panel_spearman_rho"].iloc[0])
            p = float(drow["panel_spearman_p"].iloc[0])
            ax.set_title(f"deconfounded: ρ = {rho:.2f} (p = {p:.3f})", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(families), fontsize=8)
    fig.suptitle(
        "Competence vs human-likeness (verbalized_fc, Exp 2 circle-conclusion set)\n"
        "does resisting the lure buy accuracy at the cost of matching the human rate?",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table21", type=Path, default=DEFAULT_TABLE21)
    parser.add_argument("--table25", type=Path, default=DEFAULT_TABLE25)
    parser.add_argument("--deconfound", type=Path, default=DEFAULT_DECONFOUND)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    for path, producer in [
        (args.table21, "src.20_exp2_model_overview"),
        (args.table25, "src.24_human_alignment_decomposition"),
    ]:
        if not path.exists():
            print(f"Missing {path}. Run `python -m {producer}` first.")
            return

    table21 = pd.read_csv(args.table21)
    table25 = pd.read_csv(args.table25)

    model_table = build_model_table(table21, table25)
    if model_table.empty:
        print("No (model, regime) cells with both competence and alignment.")
        return
    dissociation = compute_dissociation(model_table)

    # Deconfounded spine (methodology 2026-07-08 (i)): non-locking competence vs the
    # locking-only level gap, on disjoint item sets. Optional — skipped if src/24
    # has not emitted table25b yet.
    if args.deconfound.exists():
        deconfound = pd.read_csv(args.deconfound)
    else:
        deconfound = pd.DataFrame()
        print(
            f"(deconfounded input {_display(args.deconfound)} absent — run "
            "`python -m src.24_human_alignment_decomposition`; skipping deconfounded rows)"
        )
    deconf_diss = compute_deconfounded_dissociation(deconfound)
    out = pd.concat([model_table, dissociation, deconf_diss], ignore_index=True)

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(out)} rows to {_display(args.output_table)}")

    _draw_dissociation(
        model_table, dissociation, deconfound, deconf_diss, args.output_fig_base
    )
    print(f"Wrote {_display(args.output_fig_base)}.png/.pdf")

    print("\nDissociation (panel Spearman: competence vs alignment component):")
    print(
        dissociation[
            [
                "regime",
                "component",
                "panel_spearman_rho",
                "panel_spearman_p",
                "n_models",
            ]
        ].to_string(index=False, float_format="%.3f")
    )
    if not deconf_diss.empty:
        print("\nDeconfounded (non-locking competence vs locking-only gap):")
        print(
            deconf_diss[
                [
                    "regime",
                    "component",
                    "panel_spearman_rho",
                    "panel_spearman_p",
                    "n_models",
                ]
            ].to_string(index=False, float_format="%.3f")
        )


if __name__ == "__main__":
    main()
