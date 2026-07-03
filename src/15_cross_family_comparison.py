"""
src/15_cross_family_comparison.py

Cross-family view of the H1 locking-bias metrics: put model_id on the
x-axis so the *across-family* trend reads on a single set of axes,
rather than as the per-model subplots of ``06_phase1_locking_bias.py``.

This step does **not** recompute any metric. It is a selection +
rendering layer on top of two existing artifacts:

- ``table02_phase1_locking_bias.csv`` (the bias rates + Clopper-Pearson
  CIs, computed once by step 06 for every model found under
  ``results/raw/``), and
- ``phase1_responses.csv`` (used only to measure per-model item
  coverage for the completeness gate).

**Completeness gate.** A cross-family bar chart is only honest if every
bar is backed by the same item set. A model that was interrupted after
8 of 78 items (or crashed on item 1) must not appear next to a 78-item
model as if comparable. For **logprob-capable** models the gate keeps a
model only if it produced a prediction for at least ``--min-fraction``
of the full stimulus set in the ``raw_logprob`` regime (chosen because
raw-logprob argmax always yields a prediction — unlike ``verbalized_fc``,
whose free-text parse can fail and thus understates coverage). For
**generate-only** models (hosted chat backends like Gemini that have no
logprob regime at all), the gate instead uses ``verbalized_fc`` *attempt*
coverage — items the model was asked and answered, parsed or not — since
``raw_logprob`` does not exist for them and would otherwise drop every
such model silently. See ``docs/methodology_decisions.md`` (2026-06-04
and 2026-06-09 entries) for the rationale.

If fewer than two models pass the gate the step is a graceful no-op
(a single-model "comparison" is meaningless), so this script is safe to
leave in the default orchestration chain.

Usage
-----
    python -m src.15_cross_family_comparison

Inputs
------
    data/processed/phase1_responses.csv
    results/tables/table02_phase1_locking_bias.csv

Outputs
-------
    results/tables/table07_cross_family_bias.csv
        The gated slice of table02 that backs the figure: one row per
        (model_id, regime, metric) for the complete models, no-CoT,
        circle-conclusion family, containment + locked-config metrics.
    results/figures/fig10_cross_family_bias.{png,pdf}
        Two panels (containment commitment, locked-config commitment),
        x = model, hue = scoring regime, with per-panel chance baselines
        and Clopper-Pearson 95% CI error bars.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_COLORS, REGIME_LABELS, set_default_style
from src.utils import responses_table_path

DEFAULT_RESPONSES = responses_table_path()  # human-labeled overlay if present
DEFAULT_BIAS_TABLE = RESULTS / "tables" / "table02_phase1_locking_bias.csv"
DEFAULT_OUTPUT_TABLE = RESULTS / "tables" / "table07_cross_family_bias.csv"
DEFAULT_OUTPUT_FIG = FIGURES / "fig10_cross_family_bias"

# Mirrors the metric names emitted by ``06_phase1_locking_bias.py``.
METRIC_CONTAINMENT = "containment_commitment"
METRIC_LOCKED_CONFIG = "locked_config_commitment"

# Default slice: the no-CoT, circle-conclusion locking metrics. The two
# bias metrics defined on the circle-conclusion family; topological
# commitment is left to step 06's per-model figures.
COT_NO_CoT = "no_cot"
CIRCLE_FAMILY = "circle_conclusion"
COMPARISON_METRICS = (METRIC_CONTAINMENT, METRIC_LOCKED_CONFIG)

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
REFERENCE_REGIME = "raw_logprob"

# Regimes that require teacher-forced logprob scoring. A model is
# "generate-only" (a hosted chat backend, e.g. Gemini) iff it produced
# none of these — ``verbalized_fc`` is then its only regime.
LOGPROB_REGIMES = ("raw_logprob", "dc_pmi")
GENERATE_ONLY_FALLBACK_REGIME = "verbalized_fc"

METRIC_TITLES = {
    METRIC_CONTAINMENT: "Containment commitment\n(any containment pick — chance 2/5)",
    METRIC_LOCKED_CONFIG: "Locked-config commitment\n(paper-specific topology — chance 1/5)",
}


def _filter_cot(responses: pd.DataFrame, cot_condition: str) -> pd.DataFrame:
    """Rows for one CoT slice. When the responses frame predates the
    ``cot_condition`` column, every row is treated as ``no_cot``."""
    if "cot_condition" in responses.columns:
        return responses[responses["cot_condition"] == cot_condition]
    return responses if cot_condition == COT_NO_CoT else responses.iloc[0:0]


def _generate_only_models(in_cond: pd.DataFrame) -> set[str]:
    """
    Model ids whose ONLY regime is ``verbalized_fc`` — the signature of a
    generate-only hosted backend (no teacher-forced logprob scoring, so no
    ``raw_logprob`` / ``dc_pmi`` rows ever exist; see
    ``docs/methodology_decisions.md`` 2026-06-04 "Hosted Gemini backend").

    A logprob model that merely *lacks* ``raw_logprob`` rows in this slice
    but still has ``dc_pmi`` is **not** generate-only and is intentionally
    excluded from the fallback (it is a partial/failed logprob run, gated
    to zero on the reference regime as before).
    """
    if in_cond.empty:
        return set()
    regimes_by_model = in_cond.groupby("model_id")["regime"].agg(lambda s: set(s))
    return {
        model_id
        for model_id, regimes in regimes_by_model.items()
        if regimes <= {GENERATE_ONLY_FALLBACK_REGIME}
    }


def select_complete_models(
    responses: pd.DataFrame,
    *,
    cot_condition: str = COT_NO_CoT,
    reference_regime: str = REFERENCE_REGIME,
    min_fraction: float = 0.9,
) -> tuple[list[str], int, dict[str, int]]:
    """
    Identify which models have enough item coverage to enter the
    cross-family comparison.

    The reference for "all items" is the number of distinct ``item_id``
    values present anywhere in ``responses`` (the union over models = the
    stimulus set). Per-model coverage is measured under ``cot_condition``,
    but the *basis* depends on the model's scoring capability:

    - **Logprob-capable models** (any ``raw_logprob`` / ``dc_pmi`` rows):
      coverage = distinct items with a non-null ``predicted_index`` in
      ``reference_regime`` (``raw_logprob``). Its argmax prediction never
      fails to resolve, so it reflects how many items the model actually
      ran rather than parser success. (Unchanged from the original gate.)
    - **Generate-only models** (``verbalized_fc`` is the only regime —
      hosted chat backends such as Gemini, which raise
      ``LogprobUnavailableError`` and therefore have no logprob regime by
      construction): coverage = distinct items with a ``verbalized_fc``
      **row**, parsed or not. This *attempt* coverage is the regime-1
      analogue of "ran the battery" — it counts items the model was asked
      and answered, not items whose free-text answer parsed to a committed
      letter. Pre-registered 2026-06-09 (see
      ``docs/methodology_decisions.md``); chosen over parse coverage so a
      hosted model that answered every item is not excluded merely because
      it reasons out loud and overruns the letter parse on some items. The
      per-bar ``n`` + Clopper-Pearson CI in the figure carry the honesty
      about how many of those answers actually parsed.

    Parameters
    ----------
    responses : pd.DataFrame
        The Phase 1 / 2 responses table from step 03. Must contain
        ``item_id``, ``model_id``, ``regime``, ``predicted_index`` and
        ``cot_condition``.
    cot_condition : str, default ``"no_cot"``
        Which CoT slice to measure coverage on.
    reference_regime : str, default ``"raw_logprob"``
        Coverage regime for logprob-capable models (see above).
    min_fraction : float, default ``0.9``
        Minimum fraction of the full item set a model must cover to be
        kept. Must be in ``(0, 1]``.

    Returns
    -------
    keep : list[str]
        Sorted model ids that pass the gate.
    full_n : int
        Number of distinct items in the full stimulus set.
    coverage : dict[str, int]
        Per-model distinct-item count, on whichever basis applied to that
        model. Models with zero qualifying rows are omitted (they cannot
        pass the gate and have no coverage to report).
    """
    if not 0.0 < min_fraction <= 1.0:
        raise ValueError(f"min_fraction must be in (0, 1], got {min_fraction}")
    required = {"item_id", "model_id", "regime", "predicted_index"}
    missing = required - set(responses.columns)
    if missing:
        raise ValueError(f"responses is missing columns: {sorted(missing)}")

    full_n = int(responses["item_id"].nunique())
    if full_n == 0:
        return [], 0, {}

    in_cond = _filter_cot(responses, cot_condition)
    generate_only = _generate_only_models(in_cond)

    # Logprob-capable models: coverage on the reference regime's resolved
    # predictions. A model with dc_pmi but no raw_logprob rows here lands
    # at zero coverage (omitted) — it is a failed logprob run, not a
    # generate-only backend.
    logprob_cov_rows = in_cond[
        (~in_cond["model_id"].isin(generate_only))
        & (in_cond["regime"] == reference_regime)
        & in_cond["predicted_index"].notna()
    ]
    coverage = (
        logprob_cov_rows.groupby("model_id")["item_id"].nunique().astype(int).to_dict()
    )

    # Generate-only models: attempt coverage on verbalized_fc rows
    # (predicted_index not required — a row means the item was answered).
    genonly_cov_rows = in_cond[
        in_cond["model_id"].isin(generate_only)
        & (in_cond["regime"] == GENERATE_ONLY_FALLBACK_REGIME)
    ]
    for model_id, n in (
        genonly_cov_rows.groupby("model_id")["item_id"].nunique().astype(int).items()
    ):
        coverage[model_id] = int(n)

    threshold = min_fraction * full_n
    keep = sorted(model_id for model_id, n in coverage.items() if n >= threshold)
    return keep, full_n, coverage


def build_comparison_table(
    bias_metrics: pd.DataFrame,
    keep_models: list[str],
    *,
    cot_condition: str = COT_NO_CoT,
) -> pd.DataFrame:
    """
    Slice ``table02`` down to the rows that back the cross-family figure.

    Keeps only the complete models, the requested CoT slice, the
    circle-conclusion family, and the two locking metrics
    (``containment_commitment`` and ``locked_config_commitment``).

    Parameters
    ----------
    bias_metrics : pd.DataFrame
        The full ``table02_phase1_locking_bias.csv`` content.
    keep_models : list[str]
        Model ids that passed the completeness gate.
    cot_condition : str, default ``"no_cot"``

    Returns
    -------
    pd.DataFrame
        The filtered slice, index reset. Empty if no rows match.
    """
    if bias_metrics.empty:
        return bias_metrics.copy()
    sub = bias_metrics[
        bias_metrics["model_id"].isin(keep_models)
        & (bias_metrics["cot_condition"] == cot_condition)
        & (bias_metrics["inference_family"] == CIRCLE_FAMILY)
        & bias_metrics["metric"].isin(COMPARISON_METRICS)
    ].copy()
    return sub.reset_index(drop=True)


def _short_model_label(model_id: str) -> str:
    """Drop the org prefix and a trailing instruct/it suffix for axis labels."""
    name = model_id.split("/")[-1]
    for suffix in ("-Instruct", "-it"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _draw_figure(
    comparison: pd.DataFrame,
    output_base: Path,
    *,
    cot_condition: str = COT_NO_CoT,
) -> None:
    """
    Render the cross-family bar chart: one panel per locking metric,
    x = model, grouped bars per scoring regime, Clopper-Pearson CI error
    bars, and a per-panel dashed chance baseline. No-ops on empty input.
    """
    set_default_style()
    if comparison.empty or "metric" not in comparison.columns:
        return

    present_metrics = [m for m in COMPARISON_METRICS if m in set(comparison["metric"])]
    if not present_metrics:
        return

    models = sorted(comparison["model_id"].unique())
    labels = [_short_model_label(m) for m in models]
    x = np.arange(len(models))
    n_regimes = len(REGIME_ORDER)
    bar_w = 0.8 / n_regimes

    fig, axes = plt.subplots(
        1,
        len(present_metrics),
        figsize=(5.0 * len(present_metrics), 4.4),
        sharey=True,
        squeeze=False,
    )

    for ax, metric in zip(axes[0], present_metrics):
        msub = comparison[comparison["metric"] == metric]
        for regime_idx, regime in enumerate(REGIME_ORDER):
            rates = np.full(len(models), np.nan)
            lower_err = np.zeros(len(models))
            upper_err = np.zeros(len(models))
            n_items = np.zeros(len(models), dtype=int)
            for model_idx, model_id in enumerate(models):
                cell = msub[(msub["model_id"] == model_id) & (msub["regime"] == regime)]
                if cell.empty:
                    continue
                row = cell.iloc[0]
                rate = float(row["rate"])
                rates[model_idx] = rate
                lower_err[model_idx] = rate - float(row["ci_lower"])
                upper_err[model_idx] = float(row["ci_upper"]) - rate
                n_items[model_idx] = int(row["n_items"])
            offsets = x + (regime_idx - (n_regimes - 1) / 2) * bar_w
            present = ~np.isnan(rates)
            ax.bar(
                offsets[present],
                rates[present],
                width=bar_w,
                yerr=[lower_err[present], upper_err[present]],
                capsize=3,
                color=REGIME_COLORS[regime],
                edgecolor="black",
                linewidth=0.5,
                label=REGIME_LABELS[regime],
            )
            # Annotate n per bar just above its CI whisker. n varies a lot
            # across regimes (verbalized_fc loses items to parse failure),
            # so a 0/1 cell with a CI reaching ~1.0 must be visibly labeled
            # as low-n rather than read as a large effect.
            for model_idx in np.where(present)[0]:
                y_top = min(rates[model_idx] + upper_err[model_idx] + 0.02, 0.99)
                ax.text(
                    offsets[model_idx],
                    y_top,
                    f"{n_items[model_idx]}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color="black",
                )

        chance_vals = msub["chance_rate"].dropna()
        if not chance_vals.empty:
            chance = float(chance_vals.iloc[0])
            ax.axhline(
                chance,
                color="black",
                linestyle="--",
                linewidth=0.8,
                label=f"Chance ({chance:.2f})",
            )
        ax.set_title(METRIC_TITLES.get(metric, metric), fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Commitment rate" if ax is axes[0, 0] else "")
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8)

    fig.suptitle(
        f"Cross-family locking-bias comparison [{cot_condition}, "
        "circle-conclusion invalid items]",
        y=1.02,
    )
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
        help="Path to the phase 1 responses CSV (for the completeness gate).",
    )
    parser.add_argument(
        "--bias-table",
        type=Path,
        default=DEFAULT_BIAS_TABLE,
        help="Path to table02_phase1_locking_bias.csv (the metric source).",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_OUTPUT_TABLE,
        help="Where to write the gated comparison slice.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_OUTPUT_FIG,
        help="Output stem for the figure (no extension).",
    )
    parser.add_argument(
        "--min-fraction",
        type=float,
        default=0.9,
        help="Min fraction of the item set a model must cover to be included.",
    )
    parser.add_argument(
        "--cot-condition",
        type=str,
        default=COT_NO_CoT,
        help="Which CoT slice to compare (default: no_cot).",
    )
    args = parser.parse_args()

    if not args.responses.exists():
        print(f"No responses file at {args.responses}; nothing to compare.")
        return
    if not args.bias_table.exists():
        print(
            f"No bias table at {args.bias_table}; run "
            "src.06_phase1_locking_bias first."
        )
        return

    responses = pd.read_csv(args.responses)
    bias_metrics = pd.read_csv(args.bias_table)
    if responses.empty or bias_metrics.empty:
        print("Responses or bias table is empty; nothing to compare.")
        return

    keep, full_n, coverage = select_complete_models(
        responses,
        cot_condition=args.cot_condition,
        min_fraction=args.min_fraction,
    )

    # Recompute the generate-only set for the log only, so each line states
    # which basis the coverage was measured on (raw_logprob vs verbalized_fc
    # attempt) — the gate is otherwise silent about why a hosted model is in.
    generate_only = _generate_only_models(_filter_cot(responses, args.cot_condition))
    print(
        f"Completeness gate ({args.cot_condition}, "
        f"threshold={args.min_fraction:.0%} of {full_n} items):"
    )
    for model_id in sorted(coverage):
        status = "KEEP" if model_id in keep else "drop"
        basis = (
            f"{GENERATE_ONLY_FALLBACK_REGIME} attempt"
            if model_id in generate_only
            else REFERENCE_REGIME
        )
        print(
            f"  [{status}] {model_id}: {coverage[model_id]}/{full_n} items "
            f"[{basis}]"
        )

    if len(keep) < 2:
        print(
            f"\nFewer than two models pass the gate ({len(keep)}); a cross-"
            "family comparison needs at least two. Skipping (no-op)."
        )
        return

    comparison = build_comparison_table(
        bias_metrics,
        keep,
        cot_condition=args.cot_condition,
    )
    if comparison.empty:
        print(
            "\nNo circle-conclusion locking-metric rows for the complete "
            "models in the bias table; nothing to draw."
        )
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        table_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        table_disp = args.output_table
    print(f"\nWrote {len(comparison)} rows to {table_disp}")

    _draw_figure(comparison, args.output_fig_base, cot_condition=args.cot_condition)
    try:
        fig_disp = args.output_fig_base.relative_to(ROOT)
    except ValueError:
        fig_disp = args.output_fig_base
    print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")


if __name__ == "__main__":
    main()
