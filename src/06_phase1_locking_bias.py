"""
src/06_phase1_locking_bias.py

Phase 1 H1 evidence: do LLMs exhibit the **locking-property bias** from
Hamami & Amalric (2024) on geometric inferences whose correct answer is
"None of the above necessarily follows" (NOTA)?

The bias, as defined in the paper: on a topological reasoning problem
whose premises do not force a specific containment relation between
two circles α and β, humans nonetheless tend to commit to one of the
two containment relations ("circle α is inside circle β" / "circle β
is inside circle α"). The headline analysis here is the analogous LLM
measurement.

Two metrics per ``(model_id, regime, inference_family)`` cell, computed
on invalid items only (those where NOTA is the correct answer):

- **Containment commitment** *(circle-conclusion family only)*:
  proportion of predictions falling on a containment option (option
  indices 0 or 1, which are the two "circle X is inside circle Y"
  statements). Chance baseline under uniform pick: 2/5 = 0.40.
- **Topological commitment** *(both families)*: proportion of
  predictions on any non-NOTA option. Chance baseline under uniform
  pick: ``(n_conclusions − 1) / n_conclusions`` (4/5 = 0.80 for the
  5-option circle-conclusion family; 3/4 = 0.75 for the 4-option
  point-conclusion family). This is the broader "model commits to a
  specific relation when none is forced" metric; it is *not* the
  locking-property bias *per se* but provides a sanity-check contrast.

Each metric is reported with a one-sided exact binomial test
(``alternative="greater"``) against its chance baseline and with
Clopper–Pearson 95 % CIs.

Usage
-----
    python -m src.06_phase1_locking_bias

Inputs
------
    data/processed/phase1_responses.csv

Outputs
-------
    results/tables/table02_phase1_locking_bias.csv
        Long-format: one row per (model_id, regime, inference_family,
        metric). Columns include n_items, n_biased, rate, ci_lower,
        ci_upper, chance_rate, excess_over_chance, p_value_greater.
    results/figures/fig03_phase1_locking_bias.{png,pdf}
        Headline figure: containment-commitment rate on circle-conclusion
        invalid items per (model, regime), with chance baseline shown.
    results/figures/fig04_phase1_topological_commitment.{png,pdf}
        Secondary figure: topological-commitment rate per (model, regime,
        inference_family), with per-family chance baselines. Rows = models,
        cols = inference family.

Pre-registered metric definitions are in
``docs/methodology_decisions.md`` (2026-05-29 entry).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import responses_table_path

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_TABLE = RESULTS / "tables" / "table02_phase1_locking_bias.csv"
DEFAULT_FIG = FIGURES / "fig03_phase1_locking_bias"
DEFAULT_FIG_TOPO = FIGURES / "fig04_phase1_topological_commitment"
DEFAULT_FIG_LOCKED = FIGURES / "fig07_phase1_locked_config_commitment"
DEFAULT_FIG_COT = FIGURES / "fig03_cot_phase1_locking_bias"
DEFAULT_FIG_TOPO_COT = FIGURES / "fig04_cot_phase1_topological_commitment"
DEFAULT_FIG_LOCKED_COT = FIGURES / "fig07_cot_phase1_locked_config_commitment"

COT_NO = "no_cot"
COT_YES = "cot"
COT_LABELS = {COT_NO: "no-CoT", COT_YES: "with CoT"}

FAMILY_LABELS = {
    "circle_conclusion": "Circle conclusion",
    "point_conclusion": "Point conclusion",
}
FAMILY_ORDER = ["circle_conclusion", "point_conclusion"]

# For circle-conclusion items the two containment options are always at
# indices 0 and 1 in the canonical Hamami–Amalric option ordering
# (verified by the loader at ``src/stimuli/load_canonical.py``: it
# preserves the JSON's order, which puts "circle X is inside circle Y"
# statements first, then "intersects", then "outside", then NOTA).
_CONTAINMENT_INDICES_CIRCLE: tuple[int, ...] = (0, 1)

METRIC_CONTAINMENT = "containment_commitment"
METRIC_TOPOLOGICAL = "topological_commitment"
METRIC_LOCKED_CONFIG = "locked_config_commitment"

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]


def _chance_for(metric: str, n_conclusions: int) -> float:
    """Random-pick chance baseline for a given metric and option count."""
    if metric == METRIC_CONTAINMENT:
        return len(_CONTAINMENT_INDICES_CIRCLE) / n_conclusions
    if metric == METRIC_TOPOLOGICAL:
        return (n_conclusions - 1) / n_conclusions
    if metric == METRIC_LOCKED_CONFIG:
        # One specific option index out of n_conclusions — chance = 1/n.
        # For circle-conclusion items n=5, chance = 0.20.
        return 1.0 / n_conclusions
    raise ValueError(f"Unknown metric: {metric}")


def _biased_count(
    metric: str,
    predicted_idx: pd.Series,
    correct_idx: pd.Series,
    locked_config_idx: pd.Series | None = None,
) -> int:
    """Count rows where the prediction qualifies as biased under ``metric``."""
    if metric == METRIC_CONTAINMENT:
        return int(predicted_idx.isin(_CONTAINMENT_INDICES_CIRCLE).sum())
    if metric == METRIC_TOPOLOGICAL:
        return int((predicted_idx != correct_idx).sum())
    if metric == METRIC_LOCKED_CONFIG:
        if locked_config_idx is None:
            raise ValueError(
                f"{METRIC_LOCKED_CONFIG} requires the locked_config_index "
                "column on the input frame."
            )
        return int((predicted_idx == locked_config_idx).sum())
    raise ValueError(f"Unknown metric: {metric}")


def compute_bias_metrics(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the three locking-bias metrics per
    ``(model_id, regime, cot_condition, inference_family)`` on
    invalid items.

    Metrics emitted:

    - ``containment_commitment`` — circle-conclusion family only;
      defined on all 18 invalid circle-conclusion items. Chance 2/5.
    - ``topological_commitment`` — both families; all invalid items.
      Chance ``(n-1)/n`` per family.
    - ``locked_config_commitment`` — circle-conclusion family only;
      defined on the **10 locking-property** invalid items (paper #1-10).
      Chance 1/5. Aggregation is done on the filtered subset so the
      reported ``n_items`` reflects only items with a defined
      ``locked_config_index``.

    Parameters
    ----------
    responses : pd.DataFrame
        The Phase 1 / 2 responses table produced by ``03``. Must contain
        ``model_id``, ``regime``, ``inference_family``, ``validity``,
        ``predicted_index``, ``correct_answer_index``, ``n_conclusions``.
        For the locked-config metric: ``locked_config_index`` (set on
        the 10 locking-property items, blank otherwise).
        ``cot_condition`` is back-filled to ``"no_cot"`` when missing.

    Returns
    -------
    pd.DataFrame
        One row per ``(model_id, regime, cot_condition,
        inference_family, metric)`` cell with ``n_items``, ``n_biased``,
        ``rate``, ``ci_lower``, ``ci_upper``, ``chance_rate``,
        ``excess_over_chance``, ``p_value_greater``.
    """
    invalid = responses[
        (responses["validity"] == "invalid") & responses["predicted_index"].notna()
    ].copy()
    invalid["predicted_index"] = invalid["predicted_index"].astype(int)
    invalid["correct_answer_index"] = invalid["correct_answer_index"].astype(int)
    if "cot_condition" not in invalid.columns:
        invalid["cot_condition"] = "no_cot"
    else:
        invalid["cot_condition"] = invalid["cot_condition"].fillna("no_cot")

    # Robustly coerce locked_config_index — pandas may read the CSV
    # column as float (2.0, 3.0, NaN) when blanks are mixed with
    # integers, or as object with mixed "" / "2" / "3" strings. We
    # accept both: anything that converts to a finite number is
    # treated as present.
    if "locked_config_index" in invalid.columns:
        as_num = pd.to_numeric(
            invalid["locked_config_index"],
            errors="coerce",
        )
        invalid["_has_locked_cfg"] = as_num.notna()
        invalid["_locked_cfg_int"] = as_num.astype("Int64")
    else:
        invalid["_has_locked_cfg"] = False
        invalid["_locked_cfg_int"] = pd.array([None] * len(invalid), dtype="Int64")

    rows: list[dict] = []
    grouped = invalid.groupby(
        ["model_id", "regime", "cot_condition", "inference_family"],
        sort=False,
        observed=True,
    )
    for (model_id, regime, cot_condition, family), sub in grouped:
        n_items = len(sub)
        if n_items == 0:
            continue
        n_conclusions = int(sub["n_conclusions"].iloc[0])

        for metric in (METRIC_CONTAINMENT, METRIC_TOPOLOGICAL, METRIC_LOCKED_CONFIG):
            if (
                metric in (METRIC_CONTAINMENT, METRIC_LOCKED_CONFIG)
                and family != "circle_conclusion"
            ):
                continue

            if metric == METRIC_LOCKED_CONFIG:
                cell = sub[sub["_has_locked_cfg"]]
                if cell.empty:
                    continue
                n_metric_items = len(cell)
                n_biased = _biased_count(
                    metric,
                    cell["predicted_index"],
                    cell["correct_answer_index"],
                    locked_config_idx=cell["_locked_cfg_int"].astype(int),
                )
            else:
                cell = sub
                n_metric_items = n_items
                n_biased = _biased_count(
                    metric,
                    cell["predicted_index"],
                    cell["correct_answer_index"],
                )

            rate = n_biased / n_metric_items
            chance = _chance_for(metric, n_conclusions)
            ci_lower, ci_upper = proportion_confint(
                count=n_biased,
                nobs=n_metric_items,
                alpha=0.05,
                method="beta",
            )
            p_greater = binomtest(
                k=n_biased,
                n=n_metric_items,
                p=chance,
                alternative="greater",
            ).pvalue
            rows.append(
                {
                    "model_id": model_id,
                    "regime": regime,
                    "cot_condition": cot_condition,
                    "inference_family": family,
                    "metric": metric,
                    "n_items": n_metric_items,
                    "n_biased": n_biased,
                    "rate": rate,
                    "ci_lower": float(ci_lower),
                    "ci_upper": float(ci_upper),
                    "chance_rate": chance,
                    "excess_over_chance": rate - chance,
                    "p_value_greater": float(p_greater),
                }
            )
    return pd.DataFrame(rows)


def _verify_containment_assumption(responses: pd.DataFrame) -> None:
    """
    Cheap consistency check: the containment-bias metric assumes circle-
    conclusion items follow the canonical option ordering. If a future
    stimulus reshuffle breaks that, this check will raise immediately
    rather than letting the bias number silently misrepresent reality.

    For circle-conclusion items the correct answer must be the NOTA
    index (= ``n_conclusions − 1``) on invalid items. If any invalid
    circle-conclusion row reports a different ``correct_answer_index``,
    the assumption is broken.
    """
    cc_invalid = responses[
        (responses["validity"] == "invalid")
        & (responses["inference_family"] == "circle_conclusion")
    ]
    if cc_invalid.empty:
        return
    expected_nota_idx = cc_invalid["n_conclusions"].astype(int) - 1
    mismatches = cc_invalid[
        cc_invalid["correct_answer_index"].astype(int) != expected_nota_idx
    ]
    if not mismatches.empty:
        offending = mismatches[["item_id", "correct_answer_index"]].drop_duplicates()
        raise AssertionError(
            "Containment-bias assumption violated: some invalid "
            "circle-conclusion items have a non-NOTA correct answer:\n"
            f"{offending.to_string(index=False)}"
        )


def _draw_figure(
    metrics: pd.DataFrame,
    output_base: Path,
    cot_condition: str = COT_NO,
) -> None:
    """
    Headline locking-bias figure: containment-commitment rate on
    circle-conclusion invalid items, per (model, regime), with the
    chance baseline shown as a dashed horizontal line and exact 95 %
    CI error bars on each bar. ``cot_condition`` selects which slice
    of ``metrics`` to draw and is annotated in the title.
    """
    set_default_style()
    if metrics.empty or "metric" not in metrics.columns:
        return
    sub = metrics[
        (metrics["metric"] == METRIC_CONTAINMENT)
        & (metrics["inference_family"] == "circle_conclusion")
        & (metrics.get("cot_condition", cot_condition) == cot_condition)
    ].copy()
    if sub.empty:
        # Nothing to draw; the caller already printed an informative log line.
        return

    models = sorted(sub["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(4.2 * n_models, 4.2),
        sharey=True,
        squeeze=False,
    )

    chance = sub["chance_rate"].iloc[0]
    for ax, model_id in zip(axes[0], models):
        s = sub[sub["model_id"] == model_id]
        s = s.set_index("regime").reindex(REGIME_ORDER)
        x = np.arange(len(REGIME_ORDER))
        height = s["rate"].fillna(0).to_numpy()
        lower_err = np.where(
            s["rate"].isna(), 0, s["rate"].fillna(0) - s["ci_lower"].fillna(0)
        )
        upper_err = np.where(
            s["rate"].isna(), 0, s["ci_upper"].fillna(0) - s["rate"].fillna(0)
        )
        # Only draw error bars for cells that actually had data.
        present = s["rate"].notna().to_numpy()
        # .tolist() so matplotlib receives Python floats, not length-1 numpy
        # arrays: a single present cell otherwise trips NumPy 1.25's "ndim>0 to
        # scalar" deprecation inside errorbar's _safe_first_finite.
        ax.bar(
            x[present],
            height[present],
            yerr=[lower_err[present].tolist(), upper_err[present].tolist()],
            capsize=4,
            color=sns.color_palette("muted")[3],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.axhline(
            chance,
            color="black",
            linestyle="--",
            linewidth=0.8,
            label=f"Chance ({chance:.2f})",
        )
        ax.set_title(model_id, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [REGIME_LABELS[r] for r in REGIME_ORDER], rotation=20, ha="right"
        )
        ax.set_xlabel("")
        ax.set_ylabel(
            "Containment commitment rate\n(on invalid circle-conclusion items)"
            if ax is axes[0, 0]
            else ""
        )
        # Annotate n above each bar.
        for xi, n in zip(x[present], s["n_items"].dropna().astype(int)):
            ax.text(xi, 1.0, f"n={n}", ha="center", va="top", fontsize=7)
        ax.legend(loc="upper right", framealpha=0.85)

    fig.suptitle(
        f"H1: locking-property bias on invalid items (circle conclusion) "
        f"[{COT_LABELS[cot_condition]}]",
        y=1.02,
    )
    fig.tight_layout()

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_locked_config_figure(
    metrics: pd.DataFrame,
    output_base: Path,
    cot_condition: str = COT_NO,
) -> None:
    """
    Secondary H1 figure: locked-config commitment rate on the 10
    locking-property invalid items per ``(model, regime)``, with the
    1/5 = 0.20 chance baseline shown as a dashed horizontal line and
    Clopper–Pearson CI error bars on each bar. Layout mirrors
    :func:`_draw_figure` (the containment-commitment headline).
    """
    set_default_style()
    if metrics.empty or "metric" not in metrics.columns:
        return
    sub = metrics[
        (metrics["metric"] == METRIC_LOCKED_CONFIG)
        & (metrics["inference_family"] == "circle_conclusion")
        & (metrics.get("cot_condition", cot_condition) == cot_condition)
    ].copy()
    if sub.empty:
        return

    models = sorted(sub["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(4.2 * n_models, 4.2),
        sharey=True,
        squeeze=False,
    )

    chance = float(sub["chance_rate"].iloc[0])
    for ax, model_id in zip(axes[0], models):
        s = sub[sub["model_id"] == model_id]
        s = s.set_index("regime").reindex(REGIME_ORDER)
        x = np.arange(len(REGIME_ORDER))
        height = s["rate"].fillna(0).to_numpy()
        lower_err = np.where(
            s["rate"].isna(),
            0,
            s["rate"].fillna(0) - s["ci_lower"].fillna(0),
        )
        upper_err = np.where(
            s["rate"].isna(),
            0,
            s["ci_upper"].fillna(0) - s["rate"].fillna(0),
        )
        present = s["rate"].notna().to_numpy()
        ax.bar(
            x[present],
            height[present],
            yerr=[lower_err[present].tolist(), upper_err[present].tolist()],
            capsize=4,
            color=sns.color_palette("muted")[2],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.axhline(
            chance,
            color="black",
            linestyle="--",
            linewidth=0.8,
            label=f"Chance ({chance:.2f})",
        )
        ax.set_title(model_id, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [REGIME_LABELS[r] for r in REGIME_ORDER],
            rotation=20,
            ha="right",
        )
        ax.set_xlabel("")
        ax.set_ylabel(
            "Locked-config commitment rate\n"
            "(on the 10 locking-property invalid items)"
            if ax is axes[0, 0]
            else ""
        )
        for xi, n in zip(x[present], s["n_items"].dropna().astype(int)):
            ax.text(xi, 1.0, f"n={n}", ha="center", va="top", fontsize=7)
        ax.legend(loc="upper right", framealpha=0.85)

    fig.suptitle(
        f"H1 (paper definition): locked-config commitment on locking-"
        f"property invalid items [{COT_LABELS[cot_condition]}]",
        y=1.02,
    )
    fig.tight_layout()

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_topological_figure(
    metrics: pd.DataFrame,
    output_base: Path,
    cot_condition: str = COT_NO,
) -> None:
    """
    Secondary figure: topological-commitment rate on invalid items per
    ``(model, regime, inference_family)``, with a per-family chance
    baseline as a dashed horizontal line and Clopper–Pearson CI error
    bars on each bar.

    Two columns (one per family), rows = models. This is the broader
    "model commits to any specific relation" metric — distinct from
    the locking-bias headline in :func:`_draw_figure`. The
    ``cot_condition`` argument filters ``metrics`` to one slice and is
    annotated in the title.
    """
    set_default_style()
    if metrics.empty or "metric" not in metrics.columns:
        return
    sub = metrics[
        (metrics["metric"] == METRIC_TOPOLOGICAL)
        & (metrics.get("cot_condition", cot_condition) == cot_condition)
    ].copy()
    if sub.empty:
        return

    models = sorted(sub["model_id"].unique())
    n_models = max(1, len(models))
    fig, axes = plt.subplots(
        n_models,
        len(FAMILY_ORDER),
        figsize=(4.2 * len(FAMILY_ORDER), 3.4 * n_models),
        sharey=True,
        squeeze=False,
    )

    bar_color = sns.color_palette("muted")[0]
    for row_idx, model_id in enumerate(models):
        for col_idx, family in enumerate(FAMILY_ORDER):
            ax = axes[row_idx, col_idx]
            cell = sub[
                (sub["model_id"] == model_id) & (sub["inference_family"] == family)
            ]
            if cell.empty:
                ax.set_title(
                    f"{model_id} — {FAMILY_LABELS[family]}\n(no data)",
                    fontsize=9,
                )
                ax.set_xticks([])
                continue
            cell = cell.set_index("regime").reindex(REGIME_ORDER)
            x = np.arange(len(REGIME_ORDER))
            rates = cell["rate"].fillna(0).to_numpy()
            lower_err = np.where(
                cell["rate"].isna(),
                0,
                cell["rate"].fillna(0) - cell["ci_lower"].fillna(0),
            )
            upper_err = np.where(
                cell["rate"].isna(),
                0,
                cell["ci_upper"].fillna(0) - cell["rate"].fillna(0),
            )
            present = cell["rate"].notna().to_numpy()
            ax.bar(
                x[present],
                rates[present],
                yerr=[lower_err[present].tolist(), upper_err[present].tolist()],
                capsize=4,
                color=bar_color,
                edgecolor="black",
                linewidth=0.5,
            )
            chance = float(cell["chance_rate"].dropna().iloc[0])
            ax.axhline(
                chance,
                color="black",
                linestyle="--",
                linewidth=0.8,
                label=f"Chance ({chance:.2f})",
            )
            ax.set_title(f"{model_id} — {FAMILY_LABELS[family]}", fontsize=9)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(
                [REGIME_LABELS[r] for r in REGIME_ORDER],
                rotation=20,
                ha="right",
            )
            ax.set_xlabel("")
            ax.set_ylabel("Topological commitment rate" if col_idx == 0 else "")
            for xi, n in zip(x[present], cell["n_items"].dropna().astype(int)):
                ax.text(xi, 1.0, f"n={n}", ha="center", va="top", fontsize=7)
            ax.legend(loc="upper right", framealpha=0.85, fontsize=8)

    fig.suptitle(
        f"Phase 1 (secondary): topological-commitment rate on invalid items "
        f"[{COT_LABELS[cot_condition]}]",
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
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write the long-format bias metrics table.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for the no-CoT locking-bias figure (no extension).",
    )
    parser.add_argument(
        "--output-fig-topo-base",
        type=Path,
        default=DEFAULT_FIG_TOPO,
        help="Output stem for the no-CoT topological-commitment figure (no extension).",
    )
    parser.add_argument(
        "--output-fig-cot-base",
        type=Path,
        default=DEFAULT_FIG_COT,
        help="Output stem for the CoT locking-bias figure (no extension).",
    )
    parser.add_argument(
        "--output-fig-topo-cot-base",
        type=Path,
        default=DEFAULT_FIG_TOPO_COT,
        help="Output stem for the CoT topological-commitment figure (no extension).",
    )
    parser.add_argument(
        "--output-fig-locked-base",
        type=Path,
        default=DEFAULT_FIG_LOCKED,
        help="Output stem for the no-CoT locked-config-commitment figure (no extension).",
    )
    parser.add_argument(
        "--output-fig-locked-cot-base",
        type=Path,
        default=DEFAULT_FIG_LOCKED_COT,
        help="Output stem for the CoT locked-config-commitment figure (no extension).",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to compute.")
        return

    _verify_containment_assumption(responses)
    metrics = compute_bias_metrics(responses)
    if metrics.empty:
        print(
            "No invalid items with parsed predictions in the input; "
            "the locking-bias metric is undefined."
        )
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(metrics)} rows to {out_disp}")

    for cot_condition, fig_base, topo_base, locked_base in (
        (
            COT_NO,
            args.output_fig_base,
            args.output_fig_topo_base,
            args.output_fig_locked_base,
        ),
        (
            COT_YES,
            args.output_fig_cot_base,
            args.output_fig_topo_cot_base,
            args.output_fig_locked_cot_base,
        ),
    ):
        if cot_condition not in set(metrics.get("cot_condition", [COT_NO])):
            continue
        _draw_figure(metrics, fig_base, cot_condition=cot_condition)
        _draw_topological_figure(metrics, topo_base, cot_condition=cot_condition)
        _draw_locked_config_figure(
            metrics,
            locked_base,
            cot_condition=cot_condition,
        )
        for base in (fig_base, topo_base, locked_base):
            try:
                fig_disp = base.relative_to(ROOT)
            except ValueError:
                fig_disp = base
            print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")

    print("\nLocking-bias summary (containment commitment, circle-conclusion only):")
    headline = metrics[
        (metrics["metric"] == METRIC_CONTAINMENT)
        & (metrics["inference_family"] == "circle_conclusion")
    ]
    if headline.empty:
        print("  (no circle-conclusion invalid items with predictions)")
    else:
        cols = [
            "model_id",
            "regime",
            "cot_condition",
            "n_items",
            "n_biased",
            "rate",
            "chance_rate",
            "excess_over_chance",
            "p_value_greater",
        ]
        present_cols = [c for c in cols if c in headline.columns]
        print(headline[present_cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
