"""
src/21_confidence_rt_correlation.py

Relate LLM answer confidence to human response time (RT) at the item
level, per the frozen specification in ``docs/methodology_decisions.md``
(2026-06-12 "Confidence ↔ human-RT analysis", renumbered by the
2026-07-02 entry: the reserved ``src/16`` / ``table09`` / ``fig11``
names were taken by other artifacts).

Frozen specification
--------------------
1. **LLM confidence** per ``(item, model, cot_condition)``: the logprob
   gap between the top-ranked and second-ranked candidate under the
   ``raw_logprob`` regime (primary), and the analogous DC-PMI gap
   (robustness rows). Generate-only models (no ``scores.jsonl``) have
   no confidence measure and are excluded.
2. **Human RT** per ``(experiment, item)``: mean ``rt_ms`` over
   **correct trials** of subjects retained by
   ``apply_paper_inclusion_criteria`` (``src/load_humans.py``),
   z-scored within experiment. The all-trials variant is reported as a
   robustness column (``*_all_trials``).
3. **Statistics**: per ``(model_id, regime, cot_condition, experiment,
   inference_family)`` cell — Spearman ρ across items (primary;
   monotonicity is the claim), Pearson r with Fisher-z CI alongside;
   plus a pooled mixed-effects linear model across models (one fit per
   (regime, cot_condition, experiment, inference_family);
   ``row_type="pooled_mixed"`` rows). Family separation is enforced
   throughout — 4-option (point-conclusion) and 5-option
   (circle-conclusion) items are never pooled in any cell.
4. **Direction**: the hypothesis is a **negative** correlation (higher
   model confidence on items humans answer faster). All tests are
   reported two-sided regardless.

Registered deviation (2026-07-02 amendment): pooled-model direction
--------------------------------------------------------------------
The 2026-06-12 entry froze the pooled model as
``z_rt ~ z_confidence + validity + (1 | item_id)``. As written it is
**structurally degenerate**: ``z_rt`` is constant within item, so the
item random intercept fits the DV exactly and any non-zero confidence
slope can only add within-item residual variance — the MLE pins the
slope at 0 with SE 0 regardless of the data (verified on the real
panel: every cell returned coef = 0.000, SE = 0.000). The amended
pooled model tests the **same association with the same control**, with
the repeated measure (confidence, which varies across models within an
item) as the DV::

    z_confidence ~ z_rt + C(validity) + (1 | item_id)

A negative ``z_rt`` slope = human-like (models are more confident on
items humans answer faster) — the pre-registered direction is
unchanged. This is a formula-identifiability fix discovered at
implementation time, not tuned on any result; registered in
``docs/methodology_decisions.md`` (2026-07-02 entry).

Implementation notes (documented choices, not part of the frozen spec)
----------------------------------------------------------------------
- Confidence gaps are computed from the raw ``scores.jsonl`` of the
  canonical bucket (the responses CSV keeps only the argmax candidate).
  An item's gap is emitted only when **every** candidate of the item
  was scored; partial candidate coverage would fake a gap.
- ``z_confidence`` is z-scored within ``(model_id, cell)`` so models
  pool on a common scale (this also makes a per-model random intercept
  identically zero, so ``(1 | item_id)`` is the only random term
  needed); models contributing fewer than 3 items (or zero variance)
  to a cell are dropped from that pooled fit.
- Convergence problems are recorded in the ``status`` column, never
  silently dropped.

Usage
-----
    python -m src.21_confidence_rt_correlation

Inputs
------
    results/raw-tok1024/**/scores.jsonl   (canonical bucket)
    data/processed/stimuli_phase1.csv
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp{1,2,4}DataSet.csv

Outputs
-------
    results/tables/table22_confidence_rt.csv
        ``row_type="per_model"`` rows: one per (model_id, regime,
        cot_condition, experiment, inference_family) with n_items,
        spearman_rho/_p (primary, correct-trials RT), pearson_r/_p/
        _ci_lower/_ci_upper (Fisher-z), and the all-trials robustness
        columns. ``row_type="pooled_mixed"`` rows: the mixed-model
        ``z_rt`` fixed effect on z-scored confidence (coef_z_rt,
        std_err, ci, p; negative = human-like), n_obs / n_models /
        n_items, and status.
    results/figures/fig22_confidence_rt.{png,pdf}
        Per (experiment × inference_family) panel: Spearman ρ per model
        under the primary raw_logprob regime, one marker series per
        cot_condition, dashed zero line, pooled coefficient annotated.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import DATA_PROCESSED, FIGURES, RESULTS_RAW_CANONICAL, ROOT, TABLES
from src.load_humans import apply_paper_inclusion_criteria, load_humans
from src.plotting import set_default_style
from src.utils import discover_model_dirs, read_jsonl

DEFAULT_RESULTS_RAW = RESULTS_RAW_CANONICAL
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"
DEFAULT_TABLE = TABLES / "table22_confidence_rt.csv"
DEFAULT_FIG = FIGURES / "fig22_confidence_rt"

MIN_ITEMS_FOR_CORRELATION = 4
MIN_ITEMS_PER_MODEL_POOLED = 3

# variant → cot_condition (mirrors src/03). The baseline variant feeds the
# DC-PMI correction and is not itself a condition.
VARIANT_TO_COT: dict[str, str] = {"full": "no_cot", "full_cot": "cot"}

REGIME_RAW = "raw_logprob"
REGIME_DCPMI = "dc_pmi"


def _dedupe_scores_latest(scores: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (item_id, variant, candidate_index) — the latest
    ``timestamp_utc``. Mirrors ``src/03:_dedupe_scores`` so this script
    and the aggregator resolve re-run duplicates identically."""
    if scores.empty:
        return scores
    return (
        scores.sort_values("timestamp_utc")
        .drop_duplicates(["item_id", "variant", "candidate_index"], keep="last")
        .reset_index(drop=True)
    )


def compute_confidence_gaps_for_model(
    model_dir: Path,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute the top1−top2 confidence gap per (item, cot_condition, regime)
    for one model.

    Parameters
    ----------
    model_dir : Path
        Directory containing ``scores.jsonl`` for a single model.
        Generate-only models (no scores file) yield an empty frame.
    stimuli : pd.DataFrame
        The Phase-1 stimuli table (provides ``n_conclusions`` per item,
        used to require full candidate coverage).

    Returns
    -------
    pd.DataFrame
        Columns: model_id, item_id, cot_condition, regime, confidence.
        ``confidence`` is the (non-negative) logprob gap; DC-PMI rows are
        emitted only when every candidate has a baseline score.
    """
    score_rows = read_jsonl(model_dir / "scores.jsonl")
    if not score_rows:
        return pd.DataFrame()
    scores = _dedupe_scores_latest(pd.DataFrame(score_rows))
    model_id = str(scores["model_id"].iloc[0])

    baseline = scores[scores["variant"] == "baseline"]
    baseline_lookup = (
        baseline.drop_duplicates(["inference_family", "candidate_text"])
        .set_index(["inference_family", "candidate_text"])["sequence_logprob"]
        .to_dict()
    )
    n_by_item = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))

    rows: list[dict] = []
    for variant, cot_condition in VARIANT_TO_COT.items():
        sub = scores[scores["variant"] == variant]
        for item_id, group in sub.groupby("item_id"):
            n_expected = n_by_item.get(item_id)
            if n_expected is None:
                continue
            # Require full candidate coverage: a gap over a partial
            # option set is not the model's confidence over the task.
            indices = set(group["candidate_index"].astype(int))
            if indices != set(range(int(n_expected))):
                continue
            raw = np.sort(group["sequence_logprob"].astype(float).to_numpy())[::-1]
            rows.append(
                {
                    "model_id": model_id,
                    "item_id": item_id,
                    "cot_condition": cot_condition,
                    "regime": REGIME_RAW,
                    "confidence": float(raw[0] - raw[1]),
                }
            )
            family = str(group["inference_family"].iloc[0])
            dcpmi_scores: list[float] = []
            for _, cand in group.iterrows():
                base = baseline_lookup.get((family, cand["candidate_text"]))
                if base is None:
                    break
                dcpmi_scores.append(float(cand["sequence_logprob"]) - float(base))
            else:
                dc = np.sort(np.asarray(dcpmi_scores))[::-1]
                rows.append(
                    {
                        "model_id": model_id,
                        "item_id": item_id,
                        "cot_condition": cot_condition,
                        "regime": REGIME_DCPMI,
                        "confidence": float(dc[0] - dc[1]),
                    }
                )
    return pd.DataFrame(rows)


def compute_human_item_rt(trials: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-trial human data to per-(experiment, item) mean RT,
    z-scored within experiment.

    Parameters
    ----------
    trials : pd.DataFrame
        Output of ``apply_paper_inclusion_criteria(load_humans())``.

    Returns
    -------
    pd.DataFrame
        Columns: experiment, item_id, n_trials, mean_rt_ms, z_rt,
        n_trials_all, mean_rt_ms_all, z_rt_all. The unsuffixed columns
        are the correct-trials primary basis (frozen spec, decision 2);
        ``*_all`` is the all-trials robustness basis. Items without an
        ``item_id`` join (Exp 4 valid trials, untagged in the released
        CSV) are excluded.
    """
    usable = trials[
        trials["item_id"].notna()
        & ~trials["missed"].astype(bool)
        & trials["rt_ms"].notna()
        & (trials["rt_ms"] > 0)
    ].copy()

    def _aggregate(sub: pd.DataFrame, suffix: str) -> pd.DataFrame:
        agg = (
            sub.groupby(["experiment", "item_id"])["rt_ms"]
            .agg(["count", "mean"])
            .reset_index()
            .rename(
                columns={"count": f"n_trials{suffix}", "mean": f"mean_rt_ms{suffix}"}
            )
        )
        # z-score the per-item means within experiment (frozen spec:
        # "z-scored within experiment").
        def _z(values: pd.Series) -> pd.Series:
            sd = values.std(ddof=1)
            if not np.isfinite(sd) or sd == 0:
                return pd.Series(np.nan, index=values.index)
            return (values - values.mean()) / sd

        agg[f"z_rt{suffix}"] = agg.groupby("experiment")[
            f"mean_rt_ms{suffix}"
        ].transform(_z)
        return agg

    correct_basis = _aggregate(usable[usable["correct"] == 1], "")
    all_basis = _aggregate(usable, "_all")
    return correct_basis.merge(all_basis, on=["experiment", "item_id"], how="outer")


def _pearson_fisher_ci(r: float, n: int) -> tuple[float, float]:
    """95% CI on Pearson r via the Fisher z-transform (mirrors src/10)."""
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    z_crit = 1.959963984540054
    return math.tanh(z - z_crit * se), math.tanh(z + z_crit * se)


def _corr_block(conf: np.ndarray, z_rt: np.ndarray) -> dict:
    """Spearman (primary) + Pearson with Fisher-z CI for one cell."""
    n = len(conf)
    if n < MIN_ITEMS_FOR_CORRELATION or np.std(conf) == 0 or np.std(z_rt) == 0:
        return {
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
            "pearson_ci_lower": float("nan"),
            "pearson_ci_upper": float("nan"),
        }
    s = spearmanr(conf, z_rt)
    p = pearsonr(conf, z_rt)
    ci_lo, ci_hi = _pearson_fisher_ci(float(p.statistic), n)
    return {
        "spearman_rho": float(s.statistic),
        "spearman_p": float(s.pvalue),
        "pearson_r": float(p.statistic),
        "pearson_p": float(p.pvalue),
        "pearson_ci_lower": ci_lo,
        "pearson_ci_upper": ci_hi,
    }


def compute_cells(
    confidence: pd.DataFrame,
    human_rt: pd.DataFrame,
) -> pd.DataFrame:
    """
    Per-model correlation cells.

    One row per (model_id, regime, cot_condition, experiment,
    inference_family) on the items shared between the model's confidence
    table and the human RT table. Family separation: cells are keyed on
    ``inference_family``, so 4- and 5-option items never pool.

    Parameters
    ----------
    confidence : pd.DataFrame
        Output of :func:`compute_confidence_gaps_for_model` concatenated
        over models, with ``inference_family`` and ``validity`` merged on.
    human_rt : pd.DataFrame
        Output of :func:`compute_human_item_rt`.

    Returns
    -------
    pd.DataFrame
        The ``row_type="per_model"`` slice of table22.
    """
    rows: list[dict] = []
    cell_keys = ["model_id", "regime", "cot_condition"]
    for (model_id, regime, cot_condition), sub in confidence.groupby(cell_keys):
        merged_all = sub.merge(human_rt, on="item_id", how="inner")
        for (experiment, family), cell in merged_all.groupby(
            ["experiment", "inference_family"]
        ):
            primary = cell.dropna(subset=["confidence", "z_rt"])
            robust = cell.dropna(subset=["confidence", "z_rt_all"])
            if len(primary) < MIN_ITEMS_FOR_CORRELATION:
                continue
            block = _corr_block(
                primary["confidence"].to_numpy(dtype=float),
                primary["z_rt"].to_numpy(dtype=float),
            )
            if len(robust) >= MIN_ITEMS_FOR_CORRELATION:
                s_all = spearmanr(
                    robust["confidence"].to_numpy(dtype=float),
                    robust["z_rt_all"].to_numpy(dtype=float),
                )
                rho_all, p_all = float(s_all.statistic), float(s_all.pvalue)
            else:
                rho_all, p_all = float("nan"), float("nan")
            rows.append(
                {
                    "row_type": "per_model",
                    "model_id": model_id,
                    "regime": regime,
                    "cot_condition": cot_condition,
                    "experiment": int(experiment),
                    "inference_family": family,
                    "n_items": len(primary),
                    **block,
                    "n_items_all_trials": len(robust),
                    "spearman_rho_all_trials": rho_all,
                    "spearman_p_all_trials": p_all,
                }
            )
    return pd.DataFrame(rows)


def fit_pooled_models(
    confidence: pd.DataFrame,
    human_rt: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pooled mixed-effects fits: ``z_confidence ~ z_rt + C(validity) +
    (1 | item_id)`` across models, one fit per (regime, cot_condition,
    experiment, inference_family). See the module docstring for the
    registered deviation from the 2026-06-12 formula (whose DV was
    constant within the random-intercept group and therefore pinned the
    slope at zero by construction).

    ``z_confidence`` is z-scored within (model_id, cell); models with
    fewer than ``MIN_ITEMS_PER_MODEL_POOLED`` items or zero confidence
    variance in the cell are dropped. The ``validity`` term is dropped
    (and recorded in ``status``) when the cell has a single validity
    level.

    Returns
    -------
    pd.DataFrame
        The ``row_type="pooled_mixed"`` slice of table22: the ``z_rt``
        fixed effect (coef, std_err, ci, p) per cell; negative =
        human-like.
    """
    import statsmodels.formula.api as smf

    merged = confidence.merge(human_rt, on="item_id", how="inner").dropna(
        subset=["confidence", "z_rt"]
    )
    rows: list[dict] = []
    for (regime, cot_condition, experiment, family), cell in merged.groupby(
        ["regime", "cot_condition", "experiment", "inference_family"]
    ):
        parts: list[pd.DataFrame] = []
        for _, model_sub in cell.groupby("model_id"):
            sd = model_sub["confidence"].std(ddof=1)
            if len(model_sub) < MIN_ITEMS_PER_MODEL_POOLED or not np.isfinite(sd):
                continue
            if sd == 0:
                continue
            part = model_sub.copy()
            part["z_confidence"] = (
                part["confidence"] - part["confidence"].mean()
            ) / sd
            parts.append(part)
        base = {
            "row_type": "pooled_mixed",
            "model_id": "ALL (pooled)",
            "regime": regime,
            "cot_condition": cot_condition,
            "experiment": int(experiment),
            "inference_family": family,
        }
        if not parts:
            rows.append({**base, "status": "skipped: no model with usable variance"})
            continue
        data = pd.concat(parts, ignore_index=True)
        n_models = data["model_id"].nunique()
        n_items = data["item_id"].nunique()
        if n_models < 2 or n_items < MIN_ITEMS_FOR_CORRELATION:
            rows.append(
                {
                    **base,
                    "n_obs": len(data),
                    "n_models": n_models,
                    "n_items": n_items,
                    "status": "skipped: <2 models or <4 items",
                }
            )
            continue
        has_both_validities = data["validity"].nunique() > 1
        formula = "z_confidence ~ z_rt" + (
            " + C(validity)" if has_both_validities else ""
        )
        status = "ok" if has_both_validities else "ok (validity constant; term dropped)"
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = smf.mixedlm(formula, data, groups=data["item_id"])
                # Powell (derivative-free) first: on these cells lbfgs
                # reliably converges to a false optimum with the group
                # variance pinned at 0 and an absurd (~1e6) fixed-effect
                # SE, while powell/cg/bfgs/nm all agree with each other.
                # A finite-and-sane SE is required before accepting a fit.
                fit = None
                for method in ("powell", "cg"):
                    candidate = model.fit(reml=True, method=method)
                    se_candidate = float(candidate.bse["z_rt"])
                    if math.isfinite(se_candidate) and se_candidate < 1e3:
                        fit = candidate
                        if method != "powell":
                            status += f" ({method} fallback)"
                        break
                if fit is None:
                    raise RuntimeError("no optimizer produced a finite, sane SE")
            if any("onverge" in str(w.message) for w in caught):
                status += " (warning: convergence)"
            coef = float(fit.params["z_rt"])
            se = float(fit.bse["z_rt"])
            rows.append(
                {
                    **base,
                    "coef_z_rt": coef,
                    "std_err": se,
                    "ci_lower": coef - 1.959963984540054 * se,
                    "ci_upper": coef + 1.959963984540054 * se,
                    "p_value": float(fit.pvalues["z_rt"]),
                    "n_obs": len(data),
                    "n_models": n_models,
                    "n_items": n_items,
                    "status": status,
                }
            )
        except Exception as err:  # record, never silently drop (CLAUDE.md §6.1)
            rows.append(
                {
                    **base,
                    "n_obs": len(data),
                    "n_models": n_models,
                    "n_items": n_items,
                    "status": f"failed: {type(err).__name__}: {err}",
                }
            )
    return pd.DataFrame(rows)


def _draw_figure(
    cells: pd.DataFrame,
    pooled: pd.DataFrame,
    output_base: Path,
) -> None:
    """
    Dot plot of per-model Spearman ρ under the primary ``raw_logprob``
    regime: one panel per (experiment, inference_family), one marker
    series per cot_condition, dashed zero line, pooled mixed coefficient
    annotated in the panel title.
    """
    set_default_style()
    primary = cells[cells["regime"] == REGIME_RAW]
    if primary.empty:
        return
    panels = (
        primary[["experiment", "inference_family"]]
        .drop_duplicates()
        .sort_values(["experiment", "inference_family"])
        .reset_index(drop=True)
    )
    models = sorted(primary["model_id"].unique())
    n_panels = len(panels)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(3.6 * n_panels, 0.28 * len(models) + 1.8),
        sharey=True,
        squeeze=False,
    )
    markers = {"no_cot": ("o", "full"), "cot": ("D", "none")}
    for ci, (_, panel) in enumerate(panels.iterrows()):
        ax = axes[0, ci]
        sub = primary[
            (primary["experiment"] == panel["experiment"])
            & (primary["inference_family"] == panel["inference_family"])
        ]
        for cot_condition, (marker, fillstyle) in markers.items():
            cot_sub = sub[sub["cot_condition"] == cot_condition]
            y = [models.index(m) for m in cot_sub["model_id"]]
            ax.plot(
                cot_sub["spearman_rho"],
                y,
                marker,
                fillstyle=fillstyle,
                linestyle="none",
                markersize=5,
                label=cot_condition,
            )
        ax.axvline(0.0, linestyle="--", color="grey", linewidth=0.8)
        pooled_cell = pooled[
            (pooled["regime"] == REGIME_RAW)
            & (pooled["cot_condition"] == "no_cot")
            & (pooled["experiment"] == panel["experiment"])
            & (pooled["inference_family"] == panel["inference_family"])
        ]
        title = f"Exp {panel['experiment']} · {panel['inference_family']}"
        if not pooled_cell.empty and "coef_z_rt" in pooled_cell.columns:
            coef = pooled_cell.iloc[0].get("coef_z_rt")
            p_val = pooled_cell.iloc[0].get("p_value")
            if pd.notna(coef):
                title += f"\npooled β={coef:.2f} (p={p_val:.3f})"
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Spearman ρ (confidence vs z-RT)", fontsize=8)
        ax.set_xlim(-1.05, 1.05)
    axes[0, 0].set_yticks(range(len(models)))
    axes[0, 0].set_yticklabels(models, fontsize=6)
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle(
        "LLM confidence (raw_logprob top1−top2 gap) vs human RT — "
        "negative ρ = human-like",
        fontsize=10,
    )
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help=(
            "Results root whose scores.jsonl files provide the confidence "
            "gaps (default: the canonical results/raw-tok1024/)."
        ),
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Path to the Phase 1 stimuli CSV.",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write table22_confidence_rt.csv.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for fig22 (no extension).",
    )
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli_csv, encoding="utf-8", keep_default_na=False)

    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No model output directories found under {args.results_raw}")
        return
    conf_parts: list[pd.DataFrame] = []
    for model_dir in model_dirs:
        part = compute_confidence_gaps_for_model(model_dir, stimuli)
        if part.empty:
            print(f"  {model_dir.name}: no scores.jsonl — generate-only, excluded")
        else:
            conf_parts.append(part)
    if not conf_parts:
        print("No model produced confidence gaps; nothing to do.")
        return
    confidence = pd.concat(conf_parts, ignore_index=True)
    confidence = confidence.merge(
        stimuli[["item_id", "inference_family", "validity"]], on="item_id", how="left"
    )

    trials = apply_paper_inclusion_criteria(load_humans())
    human_rt = compute_human_item_rt(trials)

    cells = compute_cells(confidence, human_rt)
    pooled = fit_pooled_models(confidence, human_rt)
    table = pd.concat([cells, pooled], ignore_index=True)
    if table.empty:
        print("No cells with enough overlap; nothing to write.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(table)} rows to {out_disp}")

    _draw_figure(cells, pooled, args.output_fig_base)
    try:
        fig_disp = args.output_fig_base.relative_to(ROOT)
    except ValueError:
        fig_disp = args.output_fig_base
    print(f"Wrote {fig_disp}.png and {fig_disp}.pdf")

    pooled_ok = pooled[pooled["status"].astype(str).str.startswith("ok")]
    if not pooled_ok.empty:
        print("\nPooled mixed-model z_rt effects on confidence (negative = human-like):")
        cols = [
            "regime",
            "cot_condition",
            "experiment",
            "inference_family",
            "coef_z_rt",
            "std_err",
            "p_value",
            "n_obs",
            "n_models",
            "status",
        ]
        print(pooled_ok[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
