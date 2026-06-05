"""
src/14_phase2b_visual_paired.py

Phase 2b paired analysis: paired McNemar test on
``locked_config_commitment`` across the locked vs non-locked image
conditions, plus accuracy + topological-commitment rates.

Pre-registered in ``docs/methodology_decisions.md`` (2026-05-30 entry,
decision (6)): "The Phase 2b primary test is paired McNemar exact
(two-sided) on ``locked_config_commitment`` across the 4 locking
invalid items, comparing ``image_condition ∈ {locked, nonlocked}``."

Mirrors ``src/08_phase2_cot_effect.py`` structurally but swaps the
``cot_condition`` axis for ``image_condition``. Three bias metrics
are emitted:

- ``accuracy``: predicted_index == correct_answer_index (valid +
  invalid items, all 16 Exp 4 items).
- ``topological_commitment``: any non-NOTA pick on invalid items
  (broader bias — chance (n-1)/n = 4/5 for circle-conclusion).
- ``locked_config_commitment``: predicted_index ==
  ``locked_config_index`` on the 4 locking invalid items (chance 1/5).

Inputs
------
    data/processed/exp4_visual_responses.csv

Outputs
-------
    results/tables/table06_exp4_visual_paired.csv
    results/figures/fig09_exp4_visual_paired.{png,pdf}

Usage
-----
    python -m src.14_phase2b_visual_paired
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style

DEFAULT_INPUT = DATA_PROCESSED / "exp4_visual_responses.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table06_exp4_visual_paired.csv"
DEFAULT_FIG = FIGURES / "fig09_exp4_visual_paired"

METRIC_ACCURACY = "accuracy"
METRIC_TOPOLOGICAL = "topological_commitment"
METRIC_LOCKED_CONFIG = "locked_config_commitment"

NOTA_INDEX = 4  # circle-conclusion items have 5 options; (e) NOTA = index 4


def _bias_flag(
    metric: str,
    predicted_index: int,
    correct_index: int,
    is_locking: bool,
    locked_config_index: int | None,
) -> int | None:
    """1 if the row exhibits the bias for ``metric``, 0 if not, None
    if the metric is not applicable to this row (e.g. locked-config
    on a non-locking item)."""
    if metric == METRIC_ACCURACY:
        return int(predicted_index == correct_index)
    if metric == METRIC_TOPOLOGICAL:
        # Defined only on invalid items (caller filters).
        return int(predicted_index != NOTA_INDEX)
    if metric == METRIC_LOCKED_CONFIG:
        if not is_locking or locked_config_index is None:
            return None
        return int(predicted_index == locked_config_index)
    raise ValueError(f"Unknown metric: {metric}")


def _paired_wald_ci(
    n: int,
    b: int,
    c: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Wald 95% CI on the paired-proportions difference rate_locked -
    rate_nonlocked. With N pairs, the SE of the difference is
    sqrt((b + c - (b-c)^2/N) / N^2). Returns (lo, hi)."""
    if n == 0:
        return float("nan"), float("nan")
    diff = (c - b) / n  # rate_nonlocked - rate_locked → sign convention
    var = (b + c - (b - c) ** 2 / n) / n**2
    if var < 0:
        var = 0.0
    se = math.sqrt(var)
    z = 1.959963984540054  # 0.975 quantile
    return diff - z * se, diff + z * se


def compute_paired(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model_id, regime, metric): paired stats on the locked vs
    nonlocked image conditions."""
    # Restrict to rows with a predicted_index (parser/argmax succeeded).
    df = responses.dropna(subset=["predicted_index"]).copy()
    df["predicted_index"] = df["predicted_index"].astype(int)

    rows: list[dict] = []
    for (model_id, regime), sub in df.groupby(
        ["model_id", "regime"],
        sort=False,
    ):
        # Pivot to (item × image_condition).
        wide = sub.pivot_table(
            index="item_id",
            columns="image_condition",
            values="predicted_index",
            aggfunc="first",
        )
        if not {"locked", "nonlocked"}.issubset(wide.columns):
            continue
        meta = sub.drop_duplicates("item_id").set_index("item_id")[
            ["correct_answer_index", "is_locking", "locked_config_index", "validity"]
        ]
        wide = wide.join(meta, how="inner").reset_index()
        wide = wide.dropna(subset=["locked", "nonlocked"])
        if wide.empty:
            continue
        wide["locked"] = wide["locked"].astype(int)
        wide["nonlocked"] = wide["nonlocked"].astype(int)

        for metric in (METRIC_ACCURACY, METRIC_TOPOLOGICAL, METRIC_LOCKED_CONFIG):
            cell = wide
            if metric == METRIC_TOPOLOGICAL:
                cell = cell[cell["validity"] == "invalid"]
            elif metric == METRIC_LOCKED_CONFIG:
                cell = cell[
                    (cell["validity"] == "invalid")
                    & (cell["is_locking"].astype(str) == "True")
                ]
                # Need a defined locked_config_index.
                cell = cell.dropna(subset=["locked_config_index"])
            if cell.empty:
                continue

            locked_flags: list[int] = []
            nonlocked_flags: list[int] = []
            for _, r in cell.iterrows():
                lcfg = r["locked_config_index"]
                lcfg_int = int(lcfg) if pd.notna(lcfg) and lcfg != "" else None
                f_l = _bias_flag(
                    metric,
                    int(r["locked"]),
                    int(r["correct_answer_index"]),
                    bool(str(r["is_locking"]) == "True"),
                    lcfg_int,
                )
                f_n = _bias_flag(
                    metric,
                    int(r["nonlocked"]),
                    int(r["correct_answer_index"]),
                    bool(str(r["is_locking"]) == "True"),
                    lcfg_int,
                )
                if f_l is None or f_n is None:
                    continue
                locked_flags.append(f_l)
                nonlocked_flags.append(f_n)

            n_pair = len(locked_flags)
            if n_pair == 0:
                continue
            n_locked = sum(locked_flags)
            n_nonlocked = sum(nonlocked_flags)
            rate_locked = n_locked / n_pair
            rate_nonlocked = n_nonlocked / n_pair
            # McNemar: b = locked has bias & nonlocked doesn't;
            #          c = nonlocked has bias & locked doesn't.
            b = sum(
                1
                for fl, fn in zip(locked_flags, nonlocked_flags)
                if fl == 1 and fn == 0
            )
            c = sum(
                1
                for fl, fn in zip(locked_flags, nonlocked_flags)
                if fl == 0 and fn == 1
            )
            if b + c > 0:
                p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
            else:
                p = 1.0
            lo, hi = _paired_wald_ci(n_pair, b, c)
            rows.append(
                {
                    "model_id": model_id,
                    "regime": regime,
                    "metric": metric,
                    "n_paired": n_pair,
                    "n_bias_locked": n_locked,
                    "n_bias_nonlocked": n_nonlocked,
                    "rate_locked": rate_locked,
                    "rate_nonlocked": rate_nonlocked,
                    "rate_diff": rate_nonlocked - rate_locked,
                    "rate_diff_ci_lower": lo,
                    "rate_diff_ci_upper": hi,
                    "mcnemar_b": b,
                    "mcnemar_c": c,
                    "mcnemar_p_value": p,
                }
            )
    return pd.DataFrame(rows)


def _draw_figure(effects: pd.DataFrame, output_base: Path) -> None:
    """Forest plot: per (model, regime, metric), x = rate_nonlocked −
    rate_locked with 95% CI. Vertical line at 0.

    The H&A 2024 paper's prediction: non-locked images REDUCE the
    locking bias → ``rate_nonlocked < rate_locked`` for
    ``locked_config_commitment`` → negative rate_diff."""
    if effects.empty:
        return
    set_default_style()

    metrics = sorted(effects["metric"].unique())
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5 * len(metrics), 3 + 0.3 * effects["model_id"].nunique()),
        sharex=False,
        squeeze=False,
    )
    for ax, metric in zip(axes[0], metrics):
        sub = effects[effects["metric"] == metric].copy()
        sub["label"] = sub.apply(
            lambda r: f"{r['model_id'].split('/')[-1]} • "
            f"{REGIME_LABELS.get(r['regime'], r['regime'])}",
            axis=1,
        )
        sub = sub.sort_values(["model_id", "regime"]).reset_index(drop=True)
        y_pos = list(range(len(sub)))
        ax.errorbar(
            sub["rate_diff"],
            y_pos,
            xerr=[
                sub["rate_diff"] - sub["rate_diff_ci_lower"],
                sub["rate_diff_ci_upper"] - sub["rate_diff"],
            ],
            fmt="o",
            capsize=3,
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["label"])
        ax.set_xlabel("rate_nonlocked − rate_locked")
        ax.set_title(metric)
        # Annotate p-values and n alongside each row.
        for i, r in sub.iterrows():
            ax.text(
                ax.get_xlim()[1],
                i,
                f"  n={int(r['n_paired'])}, "
                f"b={int(r['mcnemar_b'])}, c={int(r['mcnemar_c'])}, "
                f"p={r['mcnemar_p_value']:.3f}",
                va="center",
                fontsize=7,
            )
    fig.suptitle(
        "Phase 2b: paired image-condition effect on Exp 4 items "
        "(McNemar two-sided exact)",
        fontsize=11,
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
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    responses = pd.read_csv(args.input, encoding="utf-8", keep_default_na=False)
    # CSV round-trip leaves predicted_index/locked_config_index as strings.
    responses["predicted_index"] = pd.to_numeric(
        responses["predicted_index"],
        errors="coerce",
    )
    responses["correct_answer_index"] = pd.to_numeric(
        responses["correct_answer_index"],
        errors="coerce",
    )
    responses["locked_config_index"] = pd.to_numeric(
        responses["locked_config_index"],
        errors="coerce",
    )

    effects = compute_paired(responses)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    effects.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(effects)} rows to {_display(args.output_table)}")

    _draw_figure(effects, args.output_fig_base)
    print(
        f"Wrote {_display(args.output_fig_base)}.png and "
        f"{_display(args.output_fig_base)}.pdf"
    )

    print(
        "\nH3 summary " "(paired rate_diff = rate_nonlocked − rate_locked, McNemar p):"
    )
    cols = [
        "model_id",
        "regime",
        "metric",
        "n_paired",
        "rate_locked",
        "rate_nonlocked",
        "rate_diff",
        "rate_diff_ci_lower",
        "rate_diff_ci_upper",
        "mcnemar_b",
        "mcnemar_c",
        "mcnemar_p_value",
    ]
    if not effects.empty:
        print(effects[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
