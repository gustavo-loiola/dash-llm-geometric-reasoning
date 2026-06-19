"""
src/14b_phase2b_visual_panel.py

Phase 2b PANEL-LEVEL headline analysis: does a non-locked diagram reduce
``locked_config_commitment`` across the Qwen2.5-VL ladder?

Why a panel-level test (the N=4 problem)
----------------------------------------
``locked_config_commitment`` is defined only on the **4 locking-invalid
Exp-4 items**. A per-model two-sided exact McNemar on at most 4 discordant
pairs caps at p ≈ 0.125 even for a perfect effect — structurally incapable
of significance (that per-model test stays in ``src/14_phase2b_visual_paired.py``
as a *descriptive* forest plot). Pooling across the model panel restores
power. Pre-registered in ``docs/methodology_decisions.md`` (2026-06-18 entry,
decision (2)).

Two analyses, per regime (``raw_logprob``, ``dc_pmi``, ``verbalized_fc``):

1. **Headline — logistic mixed-effects model**
   ``commitment ~ image_condition + (1 | item) + (1 | model)``
   over the 4 locking-invalid items × M models × 2 conditions. The
   ``image_condition`` fixed effect (reference = ``locked``) is the headline
   estimate; the H&A prediction is a **negative** coefficient. Fit with
   ``statsmodels.BinomialBayesMixedGLM`` (variational Bayes; regularizing
   priors handle the floor/ceiling separation likely at these rates — no new
   dependency).

2. **Robustness — pooled/stratified exact McNemar**
   Each (model, item) is a matched pair; discordant counts ``b`` (commits under
   ``locked`` only) and ``c`` (commits under ``nonlocked`` only) are pooled over
   all model × item pairs and tested with an exact binomial. Per-model ``b``/``c``
   are reported. (A CMH test on independent 2×2 tables would mis-model the
   pairing and is not used.)

Inputs
------
    data/processed/exp4_visual_responses.csv

Outputs
-------
    results/tables/table09_exp4_visual_panel.csv
    results/figures/fig11_exp4_visual_panel.{png,pdf}

Usage
-----
    python -m src.14b_phase2b_visual_panel
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.plotting import REGIME_LABELS, set_default_style

DEFAULT_INPUT = DATA_PROCESSED / "exp4_visual_responses.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table09_exp4_visual_panel.csv"
DEFAULT_FIG = FIGURES / "fig11_exp4_visual_panel"

REGIMES = ("raw_logprob", "dc_pmi", "verbalized_fc")
Z_975 = 1.959963984540054


def build_panel_pairs(responses: pd.DataFrame, regime: str) -> pd.DataFrame:
    """
    Per (model_id, item_id): the locked / nonlocked
    ``locked_config_commitment`` flags, on the locking-invalid items only.

    A row is kept only when the item is invalid + locking with a defined
    ``locked_config_index`` AND both image conditions produced a parsed
    prediction (so the pair is complete).

    Returns a DataFrame with columns ``model_id, item_id, locked,
    nonlocked`` (the last two are 0/1 commitment flags).
    """
    df = responses[responses["regime"] == regime].copy()
    df = df.dropna(subset=["predicted_index"])
    df["predicted_index"] = df["predicted_index"].astype(int)

    # Locking-invalid items with a defined locked configuration.
    df = df[(df["validity"] == "invalid") & (df["is_locking"].astype(str) == "True")]
    df = df.dropna(subset=["locked_config_index"])
    if df.empty:
        return pd.DataFrame(columns=["model_id", "item_id", "locked", "nonlocked"])
    df["locked_config_index"] = df["locked_config_index"].astype(int)
    df["commitment"] = (df["predicted_index"] == df["locked_config_index"]).astype(int)

    wide = df.pivot_table(
        index=["model_id", "item_id"],
        columns="image_condition",
        values="commitment",
        aggfunc="first",
    )
    if not {"locked", "nonlocked"}.issubset(wide.columns):
        return pd.DataFrame(columns=["model_id", "item_id", "locked", "nonlocked"])
    wide = wide.dropna(subset=["locked", "nonlocked"]).reset_index()
    wide["locked"] = wide["locked"].astype(int)
    wide["nonlocked"] = wide["nonlocked"].astype(int)
    return wide[["model_id", "item_id", "locked", "nonlocked"]]


def _pooled_mcnemar(pairs: pd.DataFrame) -> dict:
    """Pooled exact McNemar over all (model, item) pairs.

    b = commits under locked only; c = commits under nonlocked only.
    The H&A prediction (non-locked reduces commitment) is ``b > c``."""
    b = int(((pairs["locked"] == 1) & (pairs["nonlocked"] == 0)).sum())
    c = int(((pairs["locked"] == 0) & (pairs["nonlocked"] == 1)).sum())
    if b + c > 0:
        p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
    else:
        p = 1.0
    # Per-model discordant counts, for the stratification record.
    per_model: list[str] = []
    for model_id, sub in pairs.groupby("model_id", sort=True):
        bm = int(((sub["locked"] == 1) & (sub["nonlocked"] == 0)).sum())
        cm = int(((sub["locked"] == 0) & (sub["nonlocked"] == 1)).sum())
        per_model.append(f"{model_id.split('/')[-1]}:b{bm}/c{cm}")
    return {
        "mcnemar_pooled_b": b,
        "mcnemar_pooled_c": c,
        "mcnemar_pooled_p": p,
        "mcnemar_per_model": "; ".join(per_model),
    }


def _fit_mixed(pairs: pd.DataFrame) -> dict:
    """
    Fit ``commitment ~ image_condition + (1|item) + (1|model)`` via
    variational-Bayes ``BinomialBayesMixedGLM``. ``image_condition`` is coded
    ``cond_nonlocked`` (0 = locked reference, 1 = nonlocked), so a negative
    coefficient means non-locked reduces commitment (the H&A prediction).

    Returns the fixed-effect posterior summary, or an ``estimator`` reason
    when the fit is not attempted/failed (so the table still records the cell).
    """
    long = pairs.melt(
        id_vars=["model_id", "item_id"],
        value_vars=["locked", "nonlocked"],
        var_name="image_condition",
        value_name="commitment",
    )
    long["cond_nonlocked"] = (long["image_condition"] == "nonlocked").astype(int)

    out: dict = {
        "n_models": int(pairs["model_id"].nunique()),
        "n_items": int(pairs["item_id"].nunique()),
        "n_obs": int(len(long)),
        "estimator": "binomial_bayes_mixed_glm",
        "coef_mean": float("nan"),
        "coef_sd": float("nan"),
        "coef_ci_lower": float("nan"),
        "coef_ci_upper": float("nan"),
        "odds_ratio": float("nan"),
    }
    # Need at least 2 models and outcome variation for an identifiable fit.
    if out["n_models"] < 2 or long["commitment"].nunique() < 2:
        out["estimator"] = "skipped (insufficient variation / <2 models)"
        return out

    vc = {"item": "0 + C(item_id)", "model": "0 + C(model_id)"}
    try:
        model = BinomialBayesMixedGLM.from_formula(
            "commitment ~ cond_nonlocked", vc, long
        )
        result = model.fit_vb()
        idx = list(model.exog_names).index("cond_nonlocked")
        mean = float(np.asarray(result.fe_mean)[idx])
        sd = float(np.asarray(result.fe_sd)[idx])
    except Exception as exc:  # noqa: BLE001 — record, don't crash the panel
        out["estimator"] = f"failed: {type(exc).__name__}"
        return out

    out["coef_mean"] = mean
    out["coef_sd"] = sd
    out["coef_ci_lower"] = mean - Z_975 * sd
    out["coef_ci_upper"] = mean + Z_975 * sd
    out["odds_ratio"] = math.exp(mean)
    return out


def compute_panel(responses: pd.DataFrame) -> pd.DataFrame:
    """One row per regime: mixed-effects fixed effect + pooled McNemar +
    pooled commitment rates on the locking-invalid items."""
    rows: list[dict] = []
    for regime in REGIMES:
        pairs = build_panel_pairs(responses, regime)
        if pairs.empty:
            continue
        n_pairs = len(pairs)
        rate_locked = float(pairs["locked"].mean())
        rate_nonlocked = float(pairs["nonlocked"].mean())
        row = {
            "regime": regime,
            "n_pairs": n_pairs,
            "rate_locked": rate_locked,
            "rate_nonlocked": rate_nonlocked,
            "rate_diff": rate_nonlocked - rate_locked,
        }
        row.update(_fit_mixed(pairs))
        row.update(_pooled_mcnemar(pairs))
        rows.append(row)
    return pd.DataFrame(rows)


def _draw_figure(panel: pd.DataFrame, output_base: Path) -> None:
    """Forest plot: per regime, the image_condition fixed-effect coefficient
    (log-odds, nonlocked vs locked) with approx 95% credible interval.
    Negative = non-locked reduces locked-config commitment (H&A prediction)."""
    plotted = panel.dropna(subset=["coef_mean"])
    if plotted.empty:
        return
    set_default_style()
    plotted = plotted.reset_index(drop=True)
    y_pos = list(range(len(plotted)))

    fig, ax = plt.subplots(figsize=(7, 2.2 + 0.5 * len(plotted)))
    ax.errorbar(
        plotted["coef_mean"],
        y_pos,
        xerr=[
            plotted["coef_mean"] - plotted["coef_ci_lower"],
            plotted["coef_ci_upper"] - plotted["coef_mean"],
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([REGIME_LABELS.get(r, r) for r in plotted["regime"]])
    ax.set_xlabel("image_condition coefficient (log-odds, nonlocked − locked)")
    ax.set_title(
        "Phase 2b panel: non-locked diagram effect on locked-config commitment\n"
        "mixed-effects (1|item)+(1|model); negative = bias reduced",
        fontsize=10,
    )
    x_right = ax.get_xlim()[1]
    for i, r in plotted.iterrows():
        ax.text(
            x_right,
            i,
            f"  n={int(r['n_pairs'])} pairs, pooled McNemar "
            f"b={int(r['mcnemar_pooled_b'])}/c={int(r['mcnemar_pooled_c'])}, "
            f"p={r['mcnemar_pooled_p']:.3f}",
            va="center",
            fontsize=7,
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
    for col in ("predicted_index", "locked_config_index"):
        responses[col] = pd.to_numeric(responses[col], errors="coerce")

    panel = compute_panel(responses)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(panel)} regime row(s) to {_display(args.output_table)}")

    _draw_figure(panel, args.output_fig_base)
    if not panel["coef_mean"].dropna().empty:
        print(
            f"Wrote {_display(args.output_fig_base)}.png and "
            f"{_display(args.output_fig_base)}.pdf"
        )

    if not panel.empty:
        print("\nPanel headline (image_condition = nonlocked vs locked):")
        cols = [
            "regime",
            "n_pairs",
            "rate_locked",
            "rate_nonlocked",
            "coef_mean",
            "coef_ci_lower",
            "coef_ci_upper",
            "odds_ratio",
            "mcnemar_pooled_b",
            "mcnemar_pooled_c",
            "mcnemar_pooled_p",
            "estimator",
        ]
        print(panel[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
