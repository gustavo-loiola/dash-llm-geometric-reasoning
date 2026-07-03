"""
src/07_phase1_regime_agreement.py

Convergent-validity sanity check: per item, do the three scoring regimes
(verbalized FC, raw logprob, DC-PMI) agree on the predicted option?

This script is **not** an H1 measurement. Its job is to flag the case
where the three regimes give materially different per-item predictions,
which would mean the choice of regime is itself doing experimental
work — a finding worth surfacing before any cross-regime comparison in
the paper.

For each ``(model_id, item_id)`` we record the predicted_index under
each regime (NaN if the regime didn't produce a prediction). Then
per ``(model_id, regime_a, regime_b)`` we compute:

- ``n_both`` — items where both regimes produced predictions,
- ``n_agree`` — items where both predictions coincide,
- ``rate_agree`` — agreement rate over ``n_both``,
- ``ci_lower`` / ``ci_upper`` — Clopper–Pearson 95 % CI.

We also report **Cohen's kappa** for inter-regime agreement on items
where both regimes predicted; kappa adjusts for chance agreement,
which differs by family because the option count differs.

Usage
-----
    python -m src.07_phase1_regime_agreement

Inputs
------
    data/processed/phase1_responses.csv

Outputs
-------
    results/tables/table03_phase1_regime_agreement.csv
        One row per (model_id, regime_a, regime_b). Includes both
        pooled-across-families numbers and a family column for the
        per-family breakdown when needed by the figure.
    results/figures/fig05_phase1_regime_agreement.{png,pdf}
        Heatmap (one panel per model) of pairwise regime agreement
        rates, with diagonal = 1.0 by construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import responses_table_path

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_TABLE = RESULTS / "tables" / "table03_phase1_regime_agreement.csv"
DEFAULT_FIG = FIGURES / "fig05_phase1_regime_agreement"

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cohen's kappa for two integer-categorical rating vectors of equal
    length. ``kappa = (p_o − p_e) / (1 − p_e)`` where ``p_o`` is observed
    agreement and ``p_e`` is the agreement expected from the marginal
    distributions.

    Returns ``nan`` when the denominator is zero (single-category data
    on both sides — kappa is undefined).
    """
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
    """
    Pivot the long-format responses into wide form:
    one row per ``(model_id, cot_condition, item_id)``, columns =
    each regime's predicted_index (NaN where the regime didn't predict).

    A missing ``cot_condition`` column is back-filled to ``"no_cot"``
    so pre-Phase-2 CSVs still flow through.
    """
    long = responses[
        ["model_id", "item_id", "inference_family", "regime", "predicted_index"]
        + (["cot_condition"] if "cot_condition" in responses.columns else [])
    ].copy()
    if "cot_condition" not in long.columns:
        long["cot_condition"] = "no_cot"
    else:
        long["cot_condition"] = long["cot_condition"].fillna("no_cot")
    wide = long.pivot_table(
        index=["model_id", "cot_condition", "item_id", "inference_family"],
        columns="regime",
        values="predicted_index",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    for regime in REGIME_ORDER:
        if regime not in wide.columns:
            wide[regime] = np.nan
    return wide


def _self_pair_row(
    model_id: str,
    cot_condition: str,
    regime: str,
    n_both: int,
) -> dict:
    """Build a self-pair (regime_a == regime_b) agreement row."""
    if n_both == 0:
        return {
            "model_id": model_id,
            "cot_condition": cot_condition,
            "regime_a": regime,
            "regime_b": regime,
            "n_both": 0,
            "n_agree": 0,
            "rate_agree": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "cohen_kappa": float("nan"),
        }
    ci_lower, ci_upper = proportion_confint(
        count=n_both, nobs=n_both, alpha=0.05, method="beta"
    )
    return {
        "model_id": model_id,
        "cot_condition": cot_condition,
        "regime_a": regime,
        "regime_b": regime,
        "n_both": n_both,
        "n_agree": n_both,
        "rate_agree": 1.0,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "cohen_kappa": 1.0,
    }


def compute_agreement(
    responses: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute pairwise inter-regime agreement per (model_id, cot_condition,
    regime_a, regime_b), pooled across families.

    Returns one row per pair (including same-regime self-pairs, where
    rate=1.0 by construction).
    """
    wide = _wide_predictions(responses)
    rows: list[dict] = []
    grouped = wide.groupby(["model_id", "cot_condition"], sort=False)
    for (model_id, cot_condition), sub in grouped:
        for regime_a in REGIME_ORDER:
            for regime_b in REGIME_ORDER:
                if regime_a == regime_b:
                    valid = sub[regime_a].dropna()
                    rows.append(
                        _self_pair_row(
                            model_id,
                            cot_condition,
                            regime_a,
                            len(valid),
                        )
                    )
                    continue

                both = sub[[regime_a, regime_b]].dropna()
                n_both = len(both)
                if n_both == 0:
                    rows.append(
                        {
                            "model_id": model_id,
                            "cot_condition": cot_condition,
                            "regime_a": regime_a,
                            "regime_b": regime_b,
                            "n_both": 0,
                            "n_agree": 0,
                            "rate_agree": float("nan"),
                            "ci_lower": float("nan"),
                            "ci_upper": float("nan"),
                            "cohen_kappa": float("nan"),
                        }
                    )
                    continue
                a = both[regime_a].astype(int).to_numpy()
                b = both[regime_b].astype(int).to_numpy()
                n_agree = int((a == b).sum())
                rate = n_agree / n_both
                ci_lower, ci_upper = proportion_confint(
                    count=n_agree, nobs=n_both, alpha=0.05, method="beta"
                )
                rows.append(
                    {
                        "model_id": model_id,
                        "cot_condition": cot_condition,
                        "regime_a": regime_a,
                        "regime_b": regime_b,
                        "n_both": n_both,
                        "n_agree": n_agree,
                        "rate_agree": rate,
                        "ci_lower": float(ci_lower),
                        "ci_upper": float(ci_upper),
                        "cohen_kappa": cohen_kappa(a, b),
                    }
                )
    return pd.DataFrame(rows)


def _draw_figure(agreement: pd.DataFrame, output_base: Path) -> None:
    """
    Per-model 3×3 agreement-rate heatmap. Diagonal is 1.0 by
    construction (a regime always agrees with itself). Off-diagonal
    cells show the agreement rate over items where both regimes
    produced a prediction.
    """
    set_default_style()
    if agreement.empty:
        return

    models = sorted(agreement["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(4.2 * n_models, 4.0),
        squeeze=False,
    )

    for ax, model_id in zip(axes[0], models):
        sub = agreement[agreement["model_id"] == model_id]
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
        ax.set_title(model_id, fontsize=10)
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
                if np.isnan(rate):
                    txt = "n/a"
                else:
                    txt = f"{rate:.2f}\n(n={n})"
                color = "white" if (not np.isnan(rate) and rate < 0.5) else "black"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Phase 1: inter-regime agreement rate (per model)", y=1.02)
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
        help="Path to phase1_responses.csv (default: data/processed/phase1_responses.csv).",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write the long-format agreement table.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for the agreement-heatmap figure (no extension).",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to compute.")
        return

    agreement = compute_agreement(responses)
    if agreement.empty:
        print("No predictions to compare; agreement table is empty.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    agreement.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(agreement)} rows to {out_disp}")

    _draw_figure(agreement, args.output_fig_base)
    try:
        fig_disp = args.output_fig_base.relative_to(ROOT)
    except ValueError:
        fig_disp = args.output_fig_base
    print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")

    print("\nOff-diagonal agreement summary:")
    off = agreement[agreement["regime_a"] != agreement["regime_b"]]
    cols = [
        "model_id",
        "regime_a",
        "regime_b",
        "n_both",
        "n_agree",
        "rate_agree",
        "cohen_kappa",
    ]
    print(off[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
