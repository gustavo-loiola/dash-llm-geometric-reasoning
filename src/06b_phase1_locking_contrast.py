"""
src/06b_phase1_locking_contrast.py

Phase 1 H1, paper-faithful headline: the **locking vs non-locking accuracy
contrast** — the LLM analog of Hamami & Amalric (2024) Experiment 2-D
(``t.test(DL$CRlock, DL$CRnolock, paired = T)`` + ``cohensD(..., method =
"paired")`` ≈ 1; R script lines 291-318).

The paper's signature human result is that accuracy on the 10 *locking*
circle-conclusion invalid inferences is markedly LOWER than on the 8
*non-locking* ones: reasoners commit to the diagram's "locked" containment
even though the premises force no containment, so they fail to answer NOTA.
``06_phase1_locking_bias.py`` measures *which* wrong option a model picks
(``locked_config_commitment``, the analog of the Exp 2-E wrong-answer
preference); this script measures the *accuracy gap itself* (the Exp 2-D
headline), which ``06`` never computes.

Single-subject adaptation
-------------------------
The human test is within-subject (each participant saw both item groups),
aggregated by-subject then paired-t across subjects. An LLM gives one
response per item, so there is no per-item by-subject distribution. We treat
**each model as the unit of analysis** and report two complementary tests per
scoring regime:

1. **Across-model paired contrast** (direct Exp 2-D analog). Per model:
   accuracy on locking vs non-locking items; then, across models, a paired
   t-test and a Wilcoxon signed-rank on the per-model difference, plus a
   paired Cohen's d. Models are the "subjects."
2. **Mixed-effects model** (the recommended pooling).
   ``correct ~ locking + (1 | item) + (1 | model)`` over all model × item
   observations, fit with ``BinomialBayesMixedGLM`` (variational Bayes),
   mirroring the Phase-2b panel ``14b``. ``locking`` is coded 1 = locking,
   0 = non-locking (reference), so the H&A prediction is a **negative**
   coefficient (locking lowers accuracy). ``(1|item)`` absorbs residual item
   heterogeneity, ``(1|model)`` the model baseline (the analog of the human
   by-subject random effect).

Scope: circle-conclusion **invalid** items only (family-separation rule;
``docs/methodology_decisions.md`` 2026-05-28). Pre-registered in
``docs/methodology_decisions.md`` (2026-06-23 entry).

Usage
-----
    python -m src.06b_phase1_locking_contrast

Inputs
------
    data/processed/phase1_responses.csv   (human-labeled overlay if present)

Outputs
-------
    results/tables/table15_phase1_locking_contrast.csv
        One row per (regime, cot_condition): per-model paired contrast
        (t, p, Cohen's d, Wilcoxon) + mixed-effects fixed effect.
    results/figures/fig16_phase1_locking_contrast.{png,pdf}
        Per-model accuracy difference (locking − non-locking) per regime,
        with the zero line, across-model mean, and mixed-effects coefficient
        + paired-test p annotated. A ``_cot`` variant is written when CoT
        rows are present.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_COLORS, REGIME_LABELS, set_default_style
from src.utils import responses_table_path

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_TABLE = RESULTS / "tables" / "table15_phase1_locking_contrast.csv"
DEFAULT_FIG = FIGURES / "fig16_phase1_locking_contrast"
DEFAULT_FIG_COT = FIGURES / "fig16_cot_phase1_locking_contrast"

CIRCLE_FAMILY = "circle_conclusion"
REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
COT_NO = "no_cot"
COT_YES = "cot"
COT_LABELS = {COT_NO: "no-CoT", COT_YES: "with CoT"}
Z_975 = 1.959963984540054


def _prepare(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict to circle-conclusion invalid items with a parsed prediction and
    attach the binary ``correct`` outcome and the ``locking`` indicator.

    Parameters
    ----------
    responses : pd.DataFrame
        Phase-1 responses table from ``03``. Must contain ``model_id``,
        ``item_id``, ``regime``, ``inference_family``, ``validity``,
        ``is_locking``, ``predicted_index``, ``correct_answer_index``.
        ``cot_condition`` is back-filled to ``"no_cot"`` when absent.

    Returns
    -------
    pd.DataFrame
        Columns ``model_id, item_id, regime, cot_condition, locking, correct``
        on the circle-conclusion invalid subset only.
    """
    out_cols = ["model_id", "item_id", "regime", "cot_condition", "locking", "correct"]
    required = {
        "model_id",
        "item_id",
        "regime",
        "inference_family",
        "validity",
        "is_locking",
        "predicted_index",
        "correct_answer_index",
    }
    if responses.empty or not required.issubset(responses.columns):
        return pd.DataFrame(columns=out_cols)

    df = responses.copy()
    if "cot_condition" not in df.columns:
        df["cot_condition"] = COT_NO
    else:
        df["cot_condition"] = df["cot_condition"].fillna(COT_NO)

    df = df[
        (df["inference_family"] == CIRCLE_FAMILY)
        & (df["validity"] == "invalid")
        & df["predicted_index"].notna()
    ].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    df["predicted_index"] = df["predicted_index"].astype(int)
    df["correct_answer_index"] = df["correct_answer_index"].astype(int)
    df["correct"] = (df["predicted_index"] == df["correct_answer_index"]).astype(int)
    # is_locking is serialized as the string "True"/"False" in the CSV.
    df["locking"] = (df["is_locking"].astype(str) == "True").astype(int)
    return df[["model_id", "item_id", "regime", "cot_condition", "locking", "correct"]]


def per_model_accuracies(cell: pd.DataFrame) -> pd.DataFrame:
    """
    Per-model accuracy on locking vs non-locking items, for one
    ``(regime, cot_condition)`` cell.

    A model is kept only when it has at least one parsed prediction in
    **both** the locking and the non-locking group (so the paired
    difference is defined).

    Parameters
    ----------
    cell : pd.DataFrame
        Output of :func:`_prepare` filtered to a single regime + CoT slice.

    Returns
    -------
    pd.DataFrame
        Columns ``model_id, n_locking, n_nonlocking, acc_locking,
        acc_nonlocking, diff`` (``diff = acc_locking - acc_nonlocking``).
    """
    rows: list[dict] = []
    for model_id, sub in cell.groupby("model_id", sort=True):
        lock = sub[sub["locking"] == 1]["correct"]
        nonlock = sub[sub["locking"] == 0]["correct"]
        if lock.empty or nonlock.empty:
            continue
        acc_lock = float(lock.mean())
        acc_nonlock = float(nonlock.mean())
        rows.append(
            {
                "model_id": model_id,
                "n_locking": int(lock.size),
                "n_nonlocking": int(nonlock.size),
                "acc_locking": acc_lock,
                "acc_nonlocking": acc_nonlock,
                "diff": acc_lock - acc_nonlock,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "model_id",
            "n_locking",
            "n_nonlocking",
            "acc_locking",
            "acc_nonlocking",
            "diff",
        ],
    )


def paired_across_models(per_model: pd.DataFrame) -> dict:
    """
    Across-model paired contrast — the direct Exp 2-D analog with models as
    "subjects": paired t-test, Wilcoxon signed-rank, and paired Cohen's d on
    the per-model (locking − non-locking) accuracy difference.

    Parameters
    ----------
    per_model : pd.DataFrame
        Output of :func:`per_model_accuracies`.

    Returns
    -------
    dict
        ``n_models, mean_acc_locking, mean_acc_nonlocking, mean_diff,
        paired_t_stat, paired_t_p, cohens_d_paired, wilcoxon_stat,
        wilcoxon_p``. Test statistics are NaN when fewer than two models
        contribute (a paired test is undefined).
    """
    out: dict = {
        "n_models": int(len(per_model)),
        "mean_acc_locking": float("nan"),
        "mean_acc_nonlocking": float("nan"),
        "mean_diff": float("nan"),
        "paired_t_stat": float("nan"),
        "paired_t_p": float("nan"),
        "cohens_d_paired": float("nan"),
        "wilcoxon_stat": float("nan"),
        "wilcoxon_p": float("nan"),
    }
    if per_model.empty:
        return out

    lock = per_model["acc_locking"].to_numpy()
    nonlock = per_model["acc_nonlocking"].to_numpy()
    diff = per_model["diff"].to_numpy()
    out["mean_acc_locking"] = float(lock.mean())
    out["mean_acc_nonlocking"] = float(nonlock.mean())
    out["mean_diff"] = float(diff.mean())

    if len(per_model) < 2:
        return out

    sd_diff = float(diff.std(ddof=1))
    out["cohens_d_paired"] = out["mean_diff"] / sd_diff if sd_diff > 0 else float("nan")

    t_res = ttest_rel(lock, nonlock)
    out["paired_t_stat"] = float(t_res.statistic)
    out["paired_t_p"] = float(t_res.pvalue)

    # Wilcoxon is undefined when every paired difference is zero (it raises),
    # and its normal approximation divides by a zero SE on fully-tied inputs
    # (a benign RuntimeWarning yielding NaN). Record NaN rather than crash or
    # spam; the paired t-test and mixed-effects fit carry the headline.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            w_res = wilcoxon(lock, nonlock)
        out["wilcoxon_stat"] = float(w_res.statistic)
        out["wilcoxon_p"] = float(w_res.pvalue)
    except ValueError:
        pass
    return out


def fit_mixed(cell: pd.DataFrame) -> dict:
    """
    Fit ``correct ~ locking + (1|item) + (1|model)`` via variational-Bayes
    ``BinomialBayesMixedGLM`` (structurally copied from ``_fit_mixed`` in
    ``14b``). ``locking`` is 1 = locking, 0 = non-locking (reference), so a
    negative coefficient means locking lowers accuracy (the H&A prediction).

    Parameters
    ----------
    cell : pd.DataFrame
        Output of :func:`_prepare` filtered to a single regime + CoT slice,
        with one row per (model, item).

    Returns
    -------
    dict
        Fixed-effect posterior summary (``coef_mean, coef_sd, coef_ci_lower,
        coef_ci_upper, odds_ratio``) plus ``n_obs`` and an ``estimator``
        string recording skip/failure reasons so the table still has a row.
    """
    out: dict = {
        "n_obs": int(len(cell)),
        "estimator": "binomial_bayes_mixed_glm",
        "coef_mean": float("nan"),
        "coef_sd": float("nan"),
        "coef_ci_lower": float("nan"),
        "coef_ci_upper": float("nan"),
        "odds_ratio": float("nan"),
    }
    # Name the actual trigger. The old compound string
    # "skipped (insufficient variation / <2 models)" could not say which
    # condition fired, and readers of the frontier think row (n_models=3,
    # 54/54 correct) misread it as "we only had 3 models" when the real cause
    # was the accuracy ceiling — a scientifically opposite message.
    n_models = int(cell["model_id"].nunique())
    reasons: list[str] = []
    if n_models < 2:
        reasons.append(f"only {n_models} model(s)")
    if cell["correct"].nunique() < 2:
        acc = float(cell["correct"].mean())
        reasons.append(
            f"no variation in `correct`: every one of {len(cell)} observations is "
            f"{'correct' if acc == 1.0 else 'incorrect'} (accuracy {acc:.3f}), so the "
            "cell is at a ceiling/floor and a GLM is not identified"
        )
    if cell["locking"].nunique() < 2:
        reasons.append("only one level of `locking` present")
    if reasons:
        out["estimator"] = "skipped (" + "; ".join(reasons) + ")"
        return out

    vc = {"item": "0 + C(item_id)", "model": "0 + C(model_id)"}
    try:
        model = BinomialBayesMixedGLM.from_formula("correct ~ locking", vc, cell)
        result = model.fit_vb()
        idx = list(model.exog_names).index("locking")
        mean = float(np.asarray(result.fe_mean)[idx])
        sd = float(np.asarray(result.fe_sd)[idx])
    except Exception as exc:  # noqa: BLE001 — record, don't crash the table
        out["estimator"] = f"failed: {type(exc).__name__}"
        return out

    out["coef_mean"] = mean
    out["coef_sd"] = sd
    out["coef_ci_lower"] = mean - Z_975 * sd
    out["coef_ci_upper"] = mean + Z_975 * sd
    out["odds_ratio"] = math.exp(mean)
    return out


def compute_locking_contrast(
    responses: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the locking-vs-non-locking accuracy contrast per
    ``(regime, cot_condition)``.

    Parameters
    ----------
    responses : pd.DataFrame
        The Phase-1 responses table from ``03``.

    Returns
    -------
    summary : pd.DataFrame
        One row per (regime, cot_condition) with the per-model paired
        contrast and the mixed-effects fixed effect.
    per_model : pd.DataFrame
        Per-(regime, cot_condition, model) accuracies, carried for the
        figure. Empty when no circle-conclusion invalid predictions exist.
    """
    prepared = _prepare(responses)
    empty_cols = [
        "model_id",
        "regime",
        "cot_condition",
        "n_locking",
        "n_nonlocking",
        "acc_locking",
        "acc_nonlocking",
        "diff",
    ]
    if prepared.empty:
        return pd.DataFrame(), pd.DataFrame(columns=empty_cols)

    summary_rows: list[dict] = []
    per_model_frames: list[pd.DataFrame] = []
    grouped = prepared.groupby(["regime", "cot_condition"], sort=False)
    for (regime, cot_condition), cell in grouped:
        per_model = per_model_accuracies(cell)
        if not per_model.empty:
            tagged = per_model.copy()
            tagged.insert(0, "cot_condition", cot_condition)
            tagged.insert(0, "regime", regime)
            per_model_frames.append(tagged)

        # Distinct items per group (the design numbers: 10 locking / 8
        # non-locking when fully covered); the total model×item observation
        # count is carried separately as ``n_obs`` from the mixed-model fit.
        row = {
            "regime": regime,
            "cot_condition": cot_condition,
            "n_locking_items": int(cell.loc[cell["locking"] == 1, "item_id"].nunique()),
            "n_nonlocking_items": int(
                cell.loc[cell["locking"] == 0, "item_id"].nunique()
            ),
        }
        row.update(paired_across_models(per_model))
        row.update(fit_mixed(cell))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    per_model_all = (
        pd.concat(per_model_frames, ignore_index=True)
        if per_model_frames
        else pd.DataFrame(columns=empty_cols)
    )
    return summary, per_model_all


def _draw_figure(
    per_model: pd.DataFrame,
    summary: pd.DataFrame,
    output_base: Path,
    *,
    cot_condition: str = COT_NO,
) -> None:
    """
    Per-model accuracy difference (locking − non-locking) per regime, as a
    jittered strip with the zero reference, the across-model mean, and the
    mixed-effects coefficient + paired-test p annotated. Negative = locking
    lowers accuracy (the H&A prediction). No-ops on empty input.
    """
    set_default_style()
    if per_model.empty:
        return
    pm = per_model[per_model["cot_condition"] == cot_condition]
    if pm.empty:
        return
    sm = summary[summary["cot_condition"] == cot_condition]

    regimes = [r for r in REGIME_ORDER if r in set(pm["regime"])]
    if not regimes:
        return

    rng = np.random.default_rng(0)  # jitter only; no statistics depend on it
    fig, ax = plt.subplots(figsize=(1.9 * len(regimes) + 2.0, 4.4))
    for x_pos, regime in enumerate(regimes):
        diffs = pm[pm["regime"] == regime]["diff"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(diffs))
        ax.scatter(
            np.full(len(diffs), x_pos) + jitter,
            diffs,
            color=REGIME_COLORS.get(regime, "#333333"),
            alpha=0.7,
            edgecolor="black",
            linewidth=0.3,
            zorder=3,
        )
        mean_diff = float(diffs.mean())
        ax.hlines(mean_diff, x_pos - 0.25, x_pos + 0.25, color="black", linewidth=2)

        srow = sm[sm["regime"] == regime]
        if not srow.empty:
            coef = float(srow["coef_mean"].iloc[0])
            p = float(srow["paired_t_p"].iloc[0])
            coef_txt = "n/a" if math.isnan(coef) else f"{coef:.2f}"
            p_txt = "n/a" if math.isnan(p) else f"{p:.3f}"
            ax.text(
                x_pos,
                ax.get_ylim()[0],
                f"coef={coef_txt}\npaired p={p_txt}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xticks(range(len(regimes)))
    ax.set_xticklabels([REGIME_LABELS.get(r, r) for r in regimes])
    ax.set_ylabel("Accuracy difference per model\n(locking − non-locking)")
    ax.set_title(
        "Phase 1: locking vs non-locking accuracy contrast "
        f"(Exp 2-D analog) [{COT_LABELS[cot_condition]}]\n"
        "negative = locking lowers accuracy; bar = across-model mean",
        fontsize=10,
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
    parser.add_argument("--output-fig-cot-base", type=Path, default=DEFAULT_FIG_COT)
    args = parser.parse_args()

    if not args.input.exists():
        print(
            f"No responses table at {args.input}. Run "
            "`python -m src.03_compute_phase1_responses` first."
        )
        return

    responses = pd.read_csv(args.input, encoding="utf-8")
    if responses.empty:
        print(f"No responses in {args.input}; nothing to compute.")
        return

    summary, per_model = compute_locking_contrast(responses)
    if summary.empty:
        print(
            "No circle-conclusion invalid items with parsed predictions; "
            "the locking contrast is undefined."
        )
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(summary)} regime row(s) to {_display(args.output_table)}")

    for cot_condition, fig_base in (
        (COT_NO, args.output_fig_base),
        (COT_YES, args.output_fig_cot_base),
    ):
        if cot_condition not in set(summary["cot_condition"]):
            continue
        _draw_figure(per_model, summary, fig_base, cot_condition=cot_condition)
        print(f"Wrote {_display(fig_base)}.png and {_display(fig_base)}.pdf")

    print("\nLocking vs non-locking accuracy contrast (per regime, no-CoT):")
    cols = [
        "regime",
        "cot_condition",
        "n_models",
        "mean_acc_locking",
        "mean_acc_nonlocking",
        "mean_diff",
        "paired_t_p",
        "cohens_d_paired",
        "coef_mean",
        "coef_ci_lower",
        "coef_ci_upper",
        "estimator",
    ]
    present = [c for c in cols if c in summary.columns]
    print(summary[present].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
