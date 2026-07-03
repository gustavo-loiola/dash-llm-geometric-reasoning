"""
src/14c_phase2b_visual_accuracy.py

Phase 2b descriptive companion to the paired test (``14``): accuracy and
the two commitment metrics by ``model × regime × image_condition``, with
Wilson 95% CIs. Pre-registered in docs/methodology_decisions.md
(2026-06-22 vision-supplementary-analyses entry, analysis 1).

Unlike ``14_phase2b_visual_paired.py`` (which pairs locked vs nonlocked
per item and tests the difference), this script reports the *marginal*
rate in each image condition — the raw per-condition picture behind the
paired effect. Three metrics:

- ``accuracy``: predicted_index == correct_answer_index (all 16 items).
- ``topological_commitment``: any non-NOTA pick on invalid items.
- ``locked_config_commitment``: predicted_index == locked_config_index on
  the 4 locking-invalid items.

Reads the human-labeled vision overlay when present (``results/raw/`` only,
via ``load_visual_responses_table``).

Inputs
------
    data/processed/exp4_visual_responses.csv      (or *_labeled.csv if present)

Outputs
-------
    results/tables/table10_exp4_visual_accuracy.csv
    results/figures/fig12_exp4_visual_accuracy.{png,pdf}

Usage
-----
    python -m src.14c_phase2b_visual_accuracy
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

DEFAULT_TABLE = RESULTS / "tables" / "table10_exp4_visual_accuracy.csv"
DEFAULT_FIG = FIGURES / "fig12_exp4_visual_accuracy"

METRIC_ACCURACY = "accuracy"
METRIC_TOPOLOGICAL = "topological_commitment"
METRIC_LOCKED_CONFIG = "locked_config_commitment"
METRIC_ORDER = [METRIC_ACCURACY, METRIC_TOPOLOGICAL, METRIC_LOCKED_CONFIG]

IMAGE_ORDER = ["locked", "nonlocked"]
HEADLINE_REGIME = "dc_pmi"  # regime drawn in the figure; the table has all three
NOTA_INDEX = 4  # circle-conclusion items: (e) "none of the above" = index 4


def _coerce_numeric(responses: pd.DataFrame) -> pd.DataFrame:
    """CSV round-trip leaves index columns as strings/blank; coerce to float."""
    out = responses.copy()
    for col in ("predicted_index", "correct_answer_index", "locked_config_index"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _metric_flag(metric: str, row: pd.Series) -> int | None:
    """1 if the row exhibits ``metric``, 0 if not, None if inapplicable.

    Mirrors ``14_phase2b_visual_paired._bias_flag`` but operates on a long
    response row (the paired script operates on a pivoted wide row)."""
    predicted = row["predicted_index"]
    if pd.isna(predicted):
        return None
    predicted = int(predicted)
    if metric == METRIC_ACCURACY:
        return int(predicted == int(row["correct_answer_index"]))
    if metric == METRIC_TOPOLOGICAL:
        if row["validity"] != "invalid":
            return None
        return int(predicted != NOTA_INDEX)
    if metric == METRIC_LOCKED_CONFIG:
        if row["validity"] != "invalid" or str(row["is_locking"]) != "True":
            return None
        if pd.isna(row["locked_config_index"]):
            return None
        return int(predicted == int(row["locked_config_index"]))
    raise ValueError(f"Unknown metric: {metric}")


def compute_rates(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model, regime, image_condition, metric): rate + Wilson 95% CI."""
    df = _coerce_numeric(responses)
    rows: list[dict] = []
    grouped = df.groupby(["model_id", "regime", "image_condition"], sort=False)
    for (model_id, regime, cond), sub in grouped:
        for metric in METRIC_ORDER:
            flags = [
                f for f in (_metric_flag(metric, r) for _, r in sub.iterrows())
                if f is not None
            ]
            n = len(flags)
            if n == 0:
                continue
            n_bias = int(sum(flags))
            rate = n_bias / n
            lo, hi = proportion_confint(
                count=n_bias, nobs=n, alpha=0.05, method="wilson"
            )
            rows.append(
                {
                    "model_id": model_id,
                    "regime": regime,
                    "image_condition": cond,
                    "metric": metric,
                    "n": n,
                    "n_bias": n_bias,
                    "rate": rate,
                    "ci_lower": float(lo),
                    "ci_upper": float(hi),
                }
            )
    return pd.DataFrame(rows)


def _draw_figure(rates: pd.DataFrame, output_base: Path) -> None:
    """One subplot per metric; x = model, grouped bars = image_condition,
    drawn for the headline DC-PMI regime with Wilson 95% CIs."""
    if rates.empty:
        return
    set_default_style()
    sub_regime = rates[rates["regime"] == HEADLINE_REGIME]
    if sub_regime.empty:
        sub_regime = rates  # fall back to whatever is present
    models = sorted(sub_regime["model_id"].unique())
    x = np.arange(len(models))
    width = 0.38

    fig, axes = plt.subplots(
        1, len(METRIC_ORDER), figsize=(4.6 * len(METRIC_ORDER), 4.2), squeeze=False
    )
    for ax, metric in zip(axes[0], METRIC_ORDER):
        cell = sub_regime[sub_regime["metric"] == metric]
        for offset, cond in zip((-width / 2, width / 2), IMAGE_ORDER):
            vals, los, his = [], [], []
            for model_id in models:
                r = cell[(cell["model_id"] == model_id) & (cell["image_condition"] == cond)]
                if r.empty:
                    vals.append(np.nan)
                    los.append(0.0)
                    his.append(0.0)
                else:
                    rate = float(r.iloc[0]["rate"])
                    vals.append(rate)
                    los.append(rate - float(r.iloc[0]["ci_lower"]))
                    his.append(float(r.iloc[0]["ci_upper"]) - rate)
            ax.bar(
                x + offset, vals, width, label=cond,
                yerr=[los, his], capsize=3,
            )
        ax.set_title(metric, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels([m.split("/")[-1] for m in models], rotation=30, ha="right")
        ax.set_ylabel("rate" if ax is axes[0, 0] else "")
        ax.legend(title="image condition", fontsize=8)

    fig.suptitle(
        f"Phase 2b: per-condition rates by metric "
        f"[{REGIME_LABELS.get(HEADLINE_REGIME, HEADLINE_REGIME)} regime]",
        y=1.02,
    )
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

    rates = compute_rates(responses)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    rates.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Read {_display(src_path)}")
    print(f"Wrote {len(rates)} rows to {_display(args.output_table)}")

    _draw_figure(rates, args.output_fig_base)
    print(
        f"Wrote {_display(args.output_fig_base)}.png and "
        f"{_display(args.output_fig_base)}.pdf"
    )

    if not rates.empty:
        print("\nPer (model, regime, image_condition, metric): rate [Wilson 95% CI]")
        print(rates.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
