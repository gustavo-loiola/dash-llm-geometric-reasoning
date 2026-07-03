"""
src/14d_phase2b_visual_regime_agreement.py

Phase 2b convergent-validity check (vision analog of
``07_phase1_regime_agreement.py``): per item, do the three scoring
regimes (verbalized FC, raw logprob, DC-PMI) agree on the predicted
option? Computed separately per ``image_condition`` (locked / nonlocked),
because the regimes could converge under one diagram and diverge under
the other. Pre-registered in docs/methodology_decisions.md (2026-06-22
vision-supplementary-analyses entry, analysis 2).

For each ``(model_id, image_condition, item_id)`` we record the
predicted_index under each regime (NaN if the regime didn't predict).
Then per ``(model_id, image_condition, regime_a, regime_b)`` we report
``n_both`` / ``n_agree`` / ``rate_agree`` (Clopper–Pearson 95% CI) and
Cohen's kappa.

Inputs
------
    data/processed/exp4_visual_responses.csv      (or *_labeled.csv if present)

Outputs
-------
    results/tables/table11_exp4_visual_regime_agreement.csv
    results/figures/fig13_exp4_visual_regime_agreement.{png,pdf}

Usage
-----
    python -m src.14d_phase2b_visual_regime_agreement
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import load_visual_responses_table, visual_responses_table_path

DEFAULT_TABLE = RESULTS / "tables" / "table11_exp4_visual_regime_agreement.csv"
DEFAULT_FIG = FIGURES / "fig13_exp4_visual_regime_agreement"

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
IMAGE_ORDER = ["locked", "nonlocked"]


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two integer-categorical vectors of equal length.

    Identical to ``07_phase1_regime_agreement.cohen_kappa``; returns ``nan``
    when the chance-agreement denominator is zero."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    n = a.size
    categories = np.unique(np.concatenate([a, b]))
    p_a = np.array([(a == k).sum() for k in categories], dtype=float) / n
    p_b = np.array([(b == k).sum() for k in categories], dtype=float) / n
    p_o = float((a == b).sum()) / n
    p_e = float(np.sum(p_a * p_b))
    if 1.0 - p_e == 0.0:
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def _wide_predictions(responses: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per (model_id, image_condition, item_id); columns =
    each regime's predicted_index (NaN where the regime didn't predict)."""
    long = responses[
        ["model_id", "image_condition", "item_id", "regime", "predicted_index"]
    ].copy()
    long["predicted_index"] = pd.to_numeric(long["predicted_index"], errors="coerce")
    wide = long.pivot_table(
        index=["model_id", "image_condition", "item_id"],
        columns="regime",
        values="predicted_index",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    for regime in REGIME_ORDER:
        if regime not in wide.columns:
            wide[regime] = np.nan
    return wide


def _self_pair_row(model_id, cond, regime, n_both) -> dict:
    if n_both == 0:
        ci_lower = ci_upper = float("nan")
        rate = kappa = float("nan")
    else:
        ci_lower, ci_upper = proportion_confint(
            count=n_both, nobs=n_both, alpha=0.05, method="beta"
        )
        rate = kappa = 1.0
    return {
        "model_id": model_id, "image_condition": cond,
        "regime_a": regime, "regime_b": regime,
        "n_both": n_both, "n_agree": n_both if n_both else 0,
        "rate_agree": rate, "ci_lower": float(ci_lower), "ci_upper": float(ci_upper),
        "cohen_kappa": kappa,
    }


def compute_agreement(responses: pd.DataFrame) -> pd.DataFrame:
    """Pairwise inter-regime agreement per (model_id, image_condition,
    regime_a, regime_b). One row per pair, including self-pairs (rate=1)."""
    wide = _wide_predictions(responses)
    rows: list[dict] = []
    for (model_id, cond), sub in wide.groupby(
        ["model_id", "image_condition"], sort=False
    ):
        for regime_a in REGIME_ORDER:
            for regime_b in REGIME_ORDER:
                if regime_a == regime_b:
                    rows.append(
                        _self_pair_row(
                            model_id, cond, regime_a, len(sub[regime_a].dropna())
                        )
                    )
                    continue
                both = sub[[regime_a, regime_b]].dropna()
                n_both = len(both)
                if n_both == 0:
                    rows.append(
                        {
                            "model_id": model_id, "image_condition": cond,
                            "regime_a": regime_a, "regime_b": regime_b,
                            "n_both": 0, "n_agree": 0, "rate_agree": float("nan"),
                            "ci_lower": float("nan"), "ci_upper": float("nan"),
                            "cohen_kappa": float("nan"),
                        }
                    )
                    continue
                a = both[regime_a].astype(int).to_numpy()
                b = both[regime_b].astype(int).to_numpy()
                n_agree = int((a == b).sum())
                ci_lower, ci_upper = proportion_confint(
                    count=n_agree, nobs=n_both, alpha=0.05, method="beta"
                )
                rows.append(
                    {
                        "model_id": model_id, "image_condition": cond,
                        "regime_a": regime_a, "regime_b": regime_b,
                        "n_both": n_both, "n_agree": n_agree,
                        "rate_agree": n_agree / n_both,
                        "ci_lower": float(ci_lower), "ci_upper": float(ci_upper),
                        "cohen_kappa": cohen_kappa(a, b),
                    }
                )
    return pd.DataFrame(rows)


def _draw_figure(agreement: pd.DataFrame, output_base: Path) -> None:
    """Grid of 3×3 agreement heatmaps: rows = models, cols = image_condition."""
    if agreement.empty:
        return
    set_default_style()
    models = sorted(agreement["model_id"].unique())
    conds = [c for c in IMAGE_ORDER if c in set(agreement["image_condition"])]
    n_rows = max(1, len(models))
    n_cols = max(1, len(conds))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.0 * n_cols, 3.8 * n_rows), squeeze=False
    )
    for ri, model_id in enumerate(models):
        for ci, cond in enumerate(conds):
            ax = axes[ri][ci]
            sub = agreement[
                (agreement["model_id"] == model_id)
                & (agreement["image_condition"] == cond)
            ]
            matrix = (
                sub.pivot_table(index="regime_a", columns="regime_b", values="rate_agree")
                .reindex(index=REGIME_ORDER, columns=REGIME_ORDER)
                .to_numpy()
            )
            n_matrix = (
                sub.pivot_table(index="regime_a", columns="regime_b", values="n_both")
                .reindex(index=REGIME_ORDER, columns=REGIME_ORDER)
                .to_numpy()
            )
            im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_title(f"{model_id.split('/')[-1]} — {cond}", fontsize=9)
            ax.set_xticks(range(len(REGIME_ORDER)))
            ax.set_yticks(range(len(REGIME_ORDER)))
            ax.set_xticklabels(
                [REGIME_LABELS[r] for r in REGIME_ORDER], rotation=20, ha="right"
            )
            ax.set_yticklabels([REGIME_LABELS[r] for r in REGIME_ORDER])
            for i in range(len(REGIME_ORDER)):
                for j in range(len(REGIME_ORDER)):
                    rate = matrix[i, j]
                    n = int(n_matrix[i, j]) if not np.isnan(n_matrix[i, j]) else 0
                    txt = "n/a" if np.isnan(rate) else f"{rate:.2f}\n(n={n})"
                    color = "white" if (not np.isnan(rate) and rate < 0.5) else "black"
                    ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Phase 2b: inter-regime agreement (per model × image condition)", y=1.01)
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
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if args.input is not None:
        responses = pd.read_csv(args.input, encoding="utf-8")
        src_path = args.input
    else:
        responses = load_visual_responses_table()
        src_path = visual_responses_table_path()
    if responses.empty:
        print(f"No vision responses in {_display(src_path)}; nothing to compute.")
        return

    agreement = compute_agreement(responses)
    if agreement.empty:
        print("No predictions to compare; agreement table is empty.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    agreement.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Read {_display(src_path)}")
    print(f"Wrote {len(agreement)} rows to {_display(args.output_table)}")

    _draw_figure(agreement, args.output_fig_base)
    print(
        f"Wrote {_display(args.output_fig_base)}.png and "
        f"{_display(args.output_fig_base)}.pdf"
    )

    print("\nOff-diagonal agreement summary:")
    off = agreement[agreement["regime_a"] != agreement["regime_b"]]
    cols = [
        "model_id", "image_condition", "regime_a", "regime_b",
        "n_both", "n_agree", "rate_agree", "cohen_kappa",
    ]
    print(off[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
