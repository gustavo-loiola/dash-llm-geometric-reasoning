"""
src/08_phase2_cot_effect.py

Phase 2 H2 headline: does chain-of-thought prompting shift the
locking-property bias (and the broader topological-commitment rate) on
invalid items?

For each ``(model_id, regime, inference_family, metric)`` cell, this
script pairs the no-CoT and CoT predictions on the **same items** and
reports:

- ``rate_no_cot``, ``rate_cot`` — biased-pick proportions under each
  condition.
- ``rate_diff`` = ``rate_cot − rate_no_cot``, with an asymptotic Wald CI
  on the difference of paired proportions.
- A within-item **McNemar's test** (exact binomial, ``b vs b+c``) on
  the count of items that flipped between bias states across the two
  conditions. The exact form is used because cell counts are small.

Pre-registered metric definitions (containment-commitment,
topological-commitment, chance baselines, family separation) are
inherited from ``06_phase1_locking_bias.py``; this script does **not**
re-define them. The H2 question is operationalised as "does the
paired-difference of rates between conditions deviate from zero?",
tested item-by-item via McNemar.

Usage
-----
    python -m src.08_phase2_cot_effect

Inputs
------
    data/processed/phase1_responses.csv
        Must carry rows under both ``cot_condition="no_cot"`` and
        ``cot_condition="cot"``. If only one condition is present, the
        script exits with an informative log line and produces no
        artifacts.

Outputs
-------
    results/tables/table04_phase2_cot_effect.csv
        Long-format paired effect table. One row per
        ``(model_id, regime, inference_family, metric)``. Columns:
        n_paired, n_bias_no_cot, n_bias_cot, rate_no_cot, rate_cot,
        rate_diff, rate_diff_ci_lower, rate_diff_ci_upper,
        mcnemar_b (no_cot→cot losses of bias),
        mcnemar_c (no_cot→cot gains of bias),
        mcnemar_p_value (two-sided exact, scipy.stats.binomtest).
    results/figures/fig06_phase2_cot_effect.{png,pdf}
        Forest plot: one row per (model, regime, family, metric), x =
        rate_diff with 95% Wald CI, vertical line at 0. p-values
        annotated alongside.

Notes
-----
- The pairing is by ``item_id`` within each cell. An item that appears
  under only one condition (e.g. the parser missed it on one side) is
  dropped from the paired analysis for that metric.
- ``containment_commitment`` is computed on circle-conclusion items
  only; ``topological_commitment`` is computed on both families. This
  matches the pre-registered definitions in
  ``docs/methodology_decisions.md`` (2026-05-29 locking-bias entry).
- DC-PMI under CoT reuses the unchanged no-CoT baseline (decision (4)
  of the 2026-05-29 Phase 2 entry), so the ``dc_pmi`` regime row of
  this table cleanly compares "same baseline, with vs without CoT
  context".
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

from src.analysis import Z_975
from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import responses_table_path

# Re-import the locking-bias module to share the canonical metric
# definitions (containment-index list, chance baselines, the
# canonical-ordering verifier). Importing by filename via importlib
# because 06_phase1_locking_bias.py starts with a digit.
_LB_PATH = Path(__file__).resolve().parent / "06_phase1_locking_bias.py"
_LB_SPEC = importlib.util.spec_from_file_location("_lb", _LB_PATH)
assert _LB_SPEC is not None and _LB_SPEC.loader is not None
_lb = importlib.util.module_from_spec(_LB_SPEC)
_LB_SPEC.loader.exec_module(_lb)

METRIC_CONTAINMENT = _lb.METRIC_CONTAINMENT
METRIC_TOPOLOGICAL = _lb.METRIC_TOPOLOGICAL
METRIC_LOCKED_CONFIG = _lb.METRIC_LOCKED_CONFIG
_CONTAINMENT_INDICES_CIRCLE = _lb._CONTAINMENT_INDICES_CIRCLE
_verify_containment_assumption = _lb._verify_containment_assumption

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_TABLE = RESULTS / "tables" / "table04_phase2_cot_effect.csv"
DEFAULT_FIG = FIGURES / "fig06_phase2_cot_effect"

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
FAMILY_ORDER = ["circle_conclusion", "point_conclusion"]
FAMILY_LABELS = {
    "circle_conclusion": "Circle conc.",
    "point_conclusion": "Point conc.",
}


def _bias_flag(
    metric: str,
    predicted_index: int,
    correct_index: int,
    locked_config_index: int | None = None,
) -> bool:
    """Per-item bias indicator under a given metric. The locked-config
    metric requires the item's ``locked_config_index``; callers pass
    None for items where it is undefined (i.e. non-locking items)."""
    if metric == METRIC_CONTAINMENT:
        return int(predicted_index) in _CONTAINMENT_INDICES_CIRCLE
    if metric == METRIC_TOPOLOGICAL:
        return int(predicted_index) != int(correct_index)
    if metric == METRIC_LOCKED_CONFIG:
        if locked_config_index is None:
            raise ValueError(f"{METRIC_LOCKED_CONFIG} requires locked_config_index")
        return int(predicted_index) == int(locked_config_index)
    raise ValueError(f"Unknown metric: {metric}")


def _paired_wald_ci(
    p_no_cot: float,
    p_cot: float,
    b: int,
    c: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    95% Wald CI on the difference of paired proportions.

    For paired binary data with discordant counts ``b`` and ``c`` over
    ``n`` items, the standard error of ``d = p_cot − p_no_cot`` is:

        SE(d) = sqrt[(b + c) − (b − c)^2 / n] / n.

    This is the simplest analytic CI for paired proportions. At the
    small n we'll see (~18 paired items in the circle-conclusion cell)
    it is wider than the Newcombe hybrid-score CI but does not require
    a third-party dependency. The Wald CI can fall outside [-1, 1];
    we clamp at the analysis layer, not here.
    """
    if n == 0:
        return float("nan"), float("nan")
    var = ((b + c) - (b - c) ** 2 / n) / (n**2)
    if var <= 0:
        return p_cot - p_no_cot, p_cot - p_no_cot
    se = math.sqrt(var)
    z = Z_975  # two-sided 95%
    d = p_cot - p_no_cot
    return d - z * se, d + z * se


def _mcnemar_exact_p(b: int, c: int) -> float:
    """
    Two-sided exact McNemar p-value.

    Under H0 (no shift between conditions), a flipped item is equally
    likely to flip either direction; with ``n_flips = b + c``, the
    count in either direction follows ``Binomial(n_flips, 0.5)``. The
    two-sided p-value is therefore the standard exact binomial test
    against ``p = 0.5``. Returns 1.0 when there are no discordant
    pairs (no information against H0).
    """
    n_flips = b + c
    if n_flips == 0:
        return 1.0
    return float(
        binomtest(k=min(b, c), n=n_flips, p=0.5, alternative="two-sided").pvalue
    )


def compute_cot_effect(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Pair predictions on the same items under no_cot and cot and compute
    the H2 statistics per (model_id, regime, inference_family, metric).
    """
    if "cot_condition" not in responses.columns:
        return pd.DataFrame()
    invalid = responses[
        (responses["validity"] == "invalid") & responses["predicted_index"].notna()
    ].copy()
    if invalid.empty:
        return pd.DataFrame()
    invalid["predicted_index"] = invalid["predicted_index"].astype(int)
    invalid["correct_answer_index"] = invalid["correct_answer_index"].astype(int)
    invalid["cot_condition"] = invalid["cot_condition"].fillna("no_cot")

    conditions_present = set(invalid["cot_condition"].unique())
    if {"no_cot", "cot"} - conditions_present:
        # Either side missing — no paired analysis is possible.
        return pd.DataFrame()

    # Robustly parse the locked_config_index column (CSV round-trip
    # leaves blanks as "" or NaN). Coerce to nullable Int64; for the
    # locked-config metric we'll filter to rows where this is set.
    if "locked_config_index" in invalid.columns:
        invalid["_locked_cfg_int"] = pd.to_numeric(
            invalid["locked_config_index"],
            errors="coerce",
        ).astype("Int64")
    else:
        invalid["_locked_cfg_int"] = pd.array(
            [None] * len(invalid),
            dtype="Int64",
        )

    rows: list[dict] = []
    grouped = invalid.groupby(
        ["model_id", "regime", "inference_family"],
        sort=False,
        observed=True,
    )
    for (model_id, regime, family), sub in grouped:
        # Build the predicted_index wide pivot (item × cot_condition).
        pred_wide = sub.pivot_table(
            index="item_id",
            columns="cot_condition",
            values="predicted_index",
            aggfunc="first",
        )
        # And carry the per-item metadata needed by the metrics.
        meta = sub.drop_duplicates("item_id").set_index("item_id")[
            ["correct_answer_index", "_locked_cfg_int"]
        ]
        wide = pred_wide.join(meta, how="inner").reset_index()
        # Skip cells where this (model, regime, family) lacks one of
        # the CoT conditions entirely — the paired analysis is undefined
        # there. Top-level dataset-wide check is not sufficient: when
        # some models have CoT data and others do not, the pivot for
        # those models contains only one of the columns.
        if not {"no_cot", "cot"}.issubset(wide.columns):
            continue
        wide = wide.dropna(subset=["no_cot", "cot"])
        if wide.empty:
            continue
        wide["no_cot"] = wide["no_cot"].astype(int)
        wide["cot"] = wide["cot"].astype(int)

        for metric in (METRIC_CONTAINMENT, METRIC_TOPOLOGICAL, METRIC_LOCKED_CONFIG):
            # Containment + locked-config are circle-conclusion only.
            if (
                metric in (METRIC_CONTAINMENT, METRIC_LOCKED_CONFIG)
                and family != "circle_conclusion"
            ):
                continue

            cell = wide
            if metric == METRIC_LOCKED_CONFIG:
                # Restrict to items where locked_config_index is defined.
                cell = wide[wide["_locked_cfg_int"].notna()]
                if cell.empty:
                    continue

            no_cot_flags = cell.apply(
                lambda r, m=metric: _bias_flag(
                    m,
                    int(r["no_cot"]),
                    int(r["correct_answer_index"]),
                    locked_config_index=(
                        int(r["_locked_cfg_int"])
                        if pd.notna(r["_locked_cfg_int"])
                        else None
                    ),
                ),
                axis=1,
            ).astype(bool)
            cot_flags = cell.apply(
                lambda r, m=metric: _bias_flag(
                    m,
                    int(r["cot"]),
                    int(r["correct_answer_index"]),
                    locked_config_index=(
                        int(r["_locked_cfg_int"])
                        if pd.notna(r["_locked_cfg_int"])
                        else None
                    ),
                ),
                axis=1,
            ).astype(bool)
            n_paired = len(cell)
            n_bias_no_cot = int(no_cot_flags.sum())
            n_bias_cot = int(cot_flags.sum())
            rate_no_cot = n_bias_no_cot / n_paired
            rate_cot = n_bias_cot / n_paired
            b = int((no_cot_flags & ~cot_flags).sum())
            c = int((~no_cot_flags & cot_flags).sum())
            ci_lo, ci_hi = _paired_wald_ci(
                rate_no_cot,
                rate_cot,
                b,
                c,
                n_paired,
            )
            rows.append(
                {
                    "model_id": model_id,
                    "regime": regime,
                    "inference_family": family,
                    "metric": metric,
                    "n_paired": n_paired,
                    "n_bias_no_cot": n_bias_no_cot,
                    "n_bias_cot": n_bias_cot,
                    "rate_no_cot": rate_no_cot,
                    "rate_cot": rate_cot,
                    "rate_diff": rate_cot - rate_no_cot,
                    "rate_diff_ci_lower": ci_lo,
                    "rate_diff_ci_upper": ci_hi,
                    "mcnemar_b": b,
                    "mcnemar_c": c,
                    "mcnemar_p_value": _mcnemar_exact_p(b, c),
                }
            )
    return pd.DataFrame(rows)


def _draw_figure(effects: pd.DataFrame, output_base: Path) -> None:
    """
    H2 forest plot: x = rate_diff with 95% Wald CI, one row per
    ``(model_id, regime, family, metric)``. A vertical line at 0
    marks the null. The McNemar p-value is annotated on each row.
    """
    set_default_style()
    if effects.empty:
        return

    plot_df = effects.copy()
    plot_df["label"] = (
        plot_df["model_id"]
        + " — "
        + plot_df["regime"].map(REGIME_LABELS).fillna(plot_df["regime"])
        + " — "
        + plot_df["inference_family"]
        .map(FAMILY_LABELS)
        .fillna(plot_df["inference_family"])
        + " · "
        + plot_df["metric"]
    )
    plot_df = plot_df.sort_values(
        ["metric", "model_id", "regime", "inference_family"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    n_rows = len(plot_df)
    fig_h = max(3.0, 0.35 * n_rows + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, fig_h))

    y = range(n_rows)
    diffs = plot_df["rate_diff"].to_numpy()
    lo = plot_df["rate_diff_ci_lower"].to_numpy()
    hi = plot_df["rate_diff_ci_upper"].to_numpy()
    lower_err = diffs - lo
    upper_err = hi - diffs
    ax.errorbar(
        diffs,
        list(y),
        # .tolist() so a single-row plot passes Python floats, not length-1 numpy
        # arrays, into errorbar (avoids NumPy 1.25's "ndim>0 to scalar" warning).
        xerr=[lower_err.tolist(), upper_err.tolist()],
        fmt="o",
        color="black",
        capsize=3,
        elinewidth=1.0,
        markersize=4,
    )
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot_df["label"].tolist(), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("rate_cot − rate_no_cot  (95% Wald CI)")
    ax.set_title(
        "Phase 2 H2: CoT effect on locking-property / topological commitment",
        fontsize=10,
    )

    # Annotate p-values to the right of each error bar.
    xmax = max(hi.max() if hi.size else 0.0, 0.0) + 0.05
    ax.set_xlim(min(lo.min() if lo.size else 0.0, -0.05) - 0.05, xmax + 0.20)
    for yi, p, n in zip(y, plot_df["mcnemar_p_value"], plot_df["n_paired"]):
        ax.text(
            xmax + 0.02,
            yi,
            f"p={p:.3g}, n={int(n)}",
            va="center",
            fontsize=7,
        )

    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    # Force UTF-8 on stdout so the unicode minus / Greek letters in
    # downstream prints survive Windows cp1252 consoles.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the responses CSV (default: data/processed/phase1_responses.csv).",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write the long-format paired-effect table.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for the forest plot (no extension).",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to compute.")
        return
    if "cot_condition" not in responses.columns:
        print(
            "Responses CSV has no cot_condition column — run "
            "03_compute_phase1_responses.py on a CoT-aware cache first."
        )
        return
    conditions = set(responses["cot_condition"].fillna("no_cot").unique())
    if conditions != {"no_cot", "cot"}:
        print(
            f"Only cot_conditions present: {sorted(conditions)}. "
            "H2 requires both 'no_cot' and 'cot' to pair. Nothing to do."
        )
        return

    _verify_containment_assumption(responses)
    effects = compute_cot_effect(responses)
    if effects.empty:
        print(
            "No invalid items paired across both cot_conditions; " "H2 table is empty."
        )
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    effects.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(effects)} rows to {out_disp}")

    _draw_figure(effects, args.output_fig_base)
    try:
        fig_disp = args.output_fig_base.relative_to(ROOT)
    except ValueError:
        fig_disp = args.output_fig_base
    print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")

    print("\nH2 summary (paired rate_diff = cot − no_cot, with McNemar p):")
    cols = [
        "model_id",
        "regime",
        "inference_family",
        "metric",
        "n_paired",
        "rate_no_cot",
        "rate_cot",
        "rate_diff",
        "rate_diff_ci_lower",
        "rate_diff_ci_upper",
        "mcnemar_b",
        "mcnemar_c",
        "mcnemar_p_value",
    ]
    print(effects[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
