"""
src/26_bias_moderators.py

Does the locking bias vary with model **size**, **family**, and
**base-vs-instruct** tuning? (2026-07-07 methodology entry, sub-decision c;
supervisor question Q10 + follow-up N4.)

Three complementary views, all on circle-conclusion locking items (the
point-conclusion family is the separate control and is never pooled in):

1. **Item-level mixed GLM** (headline). Per regime, on circle-conclusion
   locking-invalid items,
   ``locked_config_commitment ~ log_n_params + C(family) + is_instruct
   + (1|item) + (1|model)`` — the same variational-Bayes machinery as
   ``src/06b``/``src/18``. Negative ``log_n_params`` = larger models resist the
   lure; ``is_instruct`` = the average tuning shift net of size/family.
2. **Model-level OLS** (descriptive). ``locking_accuracy_gap ~ log_n_params
   + C(family) + is_instruct`` read from ``table21`` — the coarse, per-model
   companion to the item-level fit.
3. **Paired base→instruct** (N4). For each base/instruct pair (same family,
   generation, size) the change in locked-config commitment, tested with a
   Wilcoxon signed-rank across pairs — cleaner than the cross-sectional
   ``is_instruct`` regressor and reported alongside it.

Usage
-----
    python -m src.26_bias_moderators

Inputs
------
    data/processed/phase1_responses_tok1024.csv   (or *_labeled.csv if present)
    results/tables/table21_exp2_model_overview.csv (from src/20)

Outputs
-------
    results/tables/table27_bias_moderators.csv
        Long table, discriminated by ``row_type`` ∈ {item_glm, model_ols,
        paired_instruct}.
    results/figures/fig26_bias_moderators.{png,pdf}
        Left: item-level moderator coefficients (headline regime). Right: the
        paired base→instruct change in commitment.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm, wilcoxon
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from src.config import FIGURES, RESULTS, ROOT
from src.model_metadata import attach_model_metadata
from src.plotting import set_default_style
from src.utils import responses_table_path

DEFAULT_RESPONSES = responses_table_path()
DEFAULT_TABLE21 = RESULTS / "tables" / "table21_exp2_model_overview.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table27_bias_moderators.csv"
DEFAULT_FIG = FIGURES / "fig26_bias_moderators"

Z_975 = 1.959963984540054
HEADLINE_COT = "no_cot"
HEADLINE_REGIME = "verbalized_fc"


def _to_binary(series: pd.Series) -> pd.Series:
    truthy = {True, 1, "True", "1", "1.0", "true"}
    return series.map(lambda v: 1 if v in truthy else 0).astype(int)


def _center(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean-center continuous predictors (VB optimiser stability; changes only
    the intercept). Mirrors src/18._center."""
    df = df.copy()
    for col in cols:
        df[col] = df[col] - df[col].mean()
    return df


def build_commitment_items(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model_id, regime, cot_condition, item_id): the locked-config
    commitment (0/1) on circle-conclusion locking-invalid items, with metadata."""
    df = responses.copy()
    if "cot_condition" not in df.columns:
        df["cot_condition"] = "no_cot"
    df = df[
        (df["inference_family"] == "circle_conclusion")
        & (df["validity"] == "invalid")
        & (df["is_locking"].astype(str).str.lower() == "true")
    ].copy()
    df["predicted_index"] = pd.to_numeric(df["predicted_index"], errors="coerce")
    df["locked_config_index"] = pd.to_numeric(
        df["locked_config_index"], errors="coerce"
    )
    df = df.dropna(subset=["predicted_index", "locked_config_index"])
    df["locked_config_commitment"] = (
        df["predicted_index"].astype(int) == df["locked_config_index"].astype(int)
    ).astype(int)
    df = attach_model_metadata(df, warn=False)
    df["is_instruct_int"] = _to_binary(df["is_instruct"])
    return df


def _vb_tidy(res: object, exog_names: list[str], meta: dict, status: str) -> list[dict]:
    mean = np.asarray(res.fe_mean)
    sd = np.asarray(res.fe_sd)
    rows: list[dict] = []
    for i, name in enumerate(exog_names):
        coef = float(mean[i])
        se = float(sd[i])
        z = coef / se if se > 0 else float("nan")
        rows.append(
            {
                **meta,
                "term": name,
                "coef": coef,
                "std_err": se,
                "ci_lower": coef - Z_975 * se,
                "ci_upper": coef + Z_975 * se,
                "odds_ratio": float(np.exp(coef)),
                "z": z,
                "p_value": float(2 * norm.sf(abs(z)))
                if np.isfinite(z)
                else float("nan"),
                "status": status,
            }
        )
    return rows


def fit_item_moderators(items: pd.DataFrame) -> pd.DataFrame:
    """Item-level BinomialBayesMixedGLM per regime (no-CoT slice)."""
    rows: list[dict] = []
    data = items[items["cot_condition"] == HEADLINE_COT].copy()
    data = data[data["log_n_params"].notna()]
    for regime, sub in data.groupby("regime"):
        meta = {
            "row_type": "item_glm",
            "regime": regime,
            "n_obs": int(len(sub)),
            "n_models": int(sub["model_id"].nunique()),
            "n_items": int(sub["item_id"].nunique()),
        }
        if (
            sub["locked_config_commitment"].nunique() < 2
            or sub["model_id"].nunique() < 2
            or sub["family"].nunique() < 2
            or sub["is_instruct_int"].nunique() < 2
        ):
            rows.append(
                {**meta, "term": "(skipped)", "status": "insufficient variation"}
            )
            continue
        centered = _center(sub, ["log_n_params"])
        vc = {"item": "0 + C(item_id)", "model": "0 + C(model_id)"}
        try:
            model = BinomialBayesMixedGLM.from_formula(
                "locked_config_commitment ~ log_n_params + C(family) + is_instruct_int",
                vc,
                centered,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.fit_vb()
            rows += _vb_tidy(res, list(model.exog_names), meta, "ok")
        except Exception as exc:  # noqa: BLE001
            rows.append({**meta, "term": "(failed)", "status": type(exc).__name__})
    return pd.DataFrame(rows)


def fit_model_ols(table21: pd.DataFrame) -> pd.DataFrame:
    """Model-level OLS of the locking accuracy gap on size/family/instruct."""
    df = attach_model_metadata(table21.copy(), warn=False)
    df = df[df["log_n_params"].notna()].copy()
    df["is_instruct_int"] = _to_binary(df["is_instruct"])
    rows: list[dict] = []
    for regime, sub in df.groupby("regime"):
        meta = {"row_type": "model_ols", "regime": regime, "n_obs": int(len(sub))}
        if sub["family"].nunique() < 2 or len(sub) < 6:
            rows.append({**meta, "term": "(skipped)", "status": "insufficient data"})
            continue
        res = smf.ols(
            "locking_accuracy_gap ~ log_n_params + C(family) + is_instruct_int", sub
        ).fit()
        ci = res.conf_int()
        for name in res.params.index:
            rows.append(
                {
                    **meta,
                    "term": name,
                    "coef": float(res.params[name]),
                    "std_err": float(res.bse[name]),
                    "ci_lower": float(ci.loc[name, 0]),
                    "ci_upper": float(ci.loc[name, 1]),
                    "odds_ratio": float("nan"),
                    "z": float(res.tvalues[name]),
                    "p_value": float(res.pvalues[name]),
                    "status": "ok",
                }
            )
    return pd.DataFrame(rows)


def paired_base_instruct(items: pd.DataFrame) -> pd.DataFrame:
    """N4: per-pair base→instruct change in commitment rate, Wilcoxon per regime.
    Pairs share (family, generation, n_params_b) and differ in is_instruct."""
    rate = (
        items[items["cot_condition"] == HEADLINE_COT]
        .groupby(
            ["model_id", "regime", "family", "generation", "n_params_b", "is_instruct"]
        )["locked_config_commitment"]
        .mean()
        .reset_index(name="commit_rate")
    )
    rows: list[dict] = []
    for regime, sub in rate.groupby("regime"):
        deltas: list[float] = []
        for _, grp in sub.groupby(["family", "generation", "n_params_b"]):
            base = grp[~grp["is_instruct"].astype(bool)]["commit_rate"]
            inst = grp[grp["is_instruct"].astype(bool)]["commit_rate"]
            if len(base) == 1 and len(inst) == 1:
                deltas.append(float(inst.iloc[0] - base.iloc[0]))
        meta = {"row_type": "paired_instruct", "regime": regime, "n_pairs": len(deltas)}
        if len(deltas) < 3 or np.allclose(deltas, 0.0):
            rows.append(
                {**meta, "term": "instruct-base delta", "status": "too few pairs"}
            )
            continue
        stat, p = wilcoxon(deltas)
        rows.append(
            {
                **meta,
                "term": "instruct-base delta",
                "coef": float(np.median(deltas)),
                "mean_delta": float(np.mean(deltas)),
                "z": float(stat),
                "p_value": float(p),
                "status": "ok",
            }
        )
    return pd.DataFrame(rows)


def _draw(
    item_glm: pd.DataFrame, paired: pd.DataFrame, items: pd.DataFrame, base: Path
) -> None:
    set_default_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # Left: headline-regime item-GLM coefficients (drop intercept).
    sub = item_glm[
        (item_glm["regime"] == HEADLINE_REGIME)
        & item_glm["coef"].notna()
        & (item_glm["term"] != "Intercept")
    ]
    if not sub.empty:
        y = np.arange(len(sub))
        # Plain floats (not pandas Series): a single-moderator fit otherwise trips
        # matplotlib's "float() on a single-element Series" FutureWarning.
        axes[0].errorbar(
            sub["coef"].to_numpy(dtype=float),
            y,
            xerr=[
                (sub["coef"] - sub["ci_lower"]).tolist(),
                (sub["ci_upper"] - sub["coef"]).tolist(),
            ],
            fmt="o",
            color="#1f77b4",
            ecolor="gray",
            capsize=2,
            linewidth=1,
        )
        axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(sub["term"], fontsize=8)
        axes[0].set_xlabel("logit coefficient")
        axes[0].set_title(
            f"Locking-commitment moderators\n({HEADLINE_REGIME}, item-level GLM)",
            fontsize=9,
        )
    # Right: paired base→instruct deltas per pair, headline regime.
    rate = (
        items[
            (items["cot_condition"] == HEADLINE_COT)
            & (items["regime"] == HEADLINE_REGIME)
        ]
        .groupby(["model_id", "family", "generation", "n_params_b", "is_instruct"])[
            "locked_config_commitment"
        ]
        .mean()
        .reset_index(name="commit_rate")
    )
    deltas = []
    for _, grp in rate.groupby(["family", "generation", "n_params_b"]):
        b = grp[~grp["is_instruct"].astype(bool)]["commit_rate"]
        i = grp[grp["is_instruct"].astype(bool)]["commit_rate"]
        if len(b) == 1 and len(i) == 1:
            deltas.append(
                (
                    f"{grp['family'].iloc[0]}-{grp['n_params_b'].iloc[0]:g}B",
                    float(i.iloc[0] - b.iloc[0]),
                )
            )
    if deltas:
        labels, vals = zip(*sorted(deltas, key=lambda t: t[1]))
        yv = np.arange(len(vals))
        axes[1].barh(yv, vals, color=["#d62728" if v > 0 else "#2ca02c" for v in vals])
        axes[1].axvline(0.0, color="gray", linewidth=0.8)
        axes[1].set_yticks(yv)
        axes[1].set_yticklabels(labels, fontsize=7)
        axes[1].set_xlabel("Δ commitment (instruct − base)")
        axes[1].set_title("Paired base→instruct change", fontsize=9)
    fig.tight_layout()
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"))
    fig.savefig(base.with_suffix(".pdf"))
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
    parser.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument("--table21", type=Path, default=DEFAULT_TABLE21)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if not args.responses.exists():
        print(f"LLM responses not found at {args.responses}; nothing to do.")
        return
    if not args.table21.exists():
        print(
            f"Missing {args.table21}. Run `python -m src.20_exp2_model_overview` first."
        )
        return

    responses = pd.read_csv(args.responses, keep_default_na=False)
    table21 = pd.read_csv(args.table21)
    items = build_commitment_items(responses)

    item_glm = fit_item_moderators(items)
    model_ols = fit_model_ols(table21)
    paired = paired_base_instruct(items)
    out = pd.concat([item_glm, model_ols, paired], ignore_index=True)

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(out)} rows to {_display(args.output_table)}")

    _draw(item_glm, paired, items, args.output_fig_base)
    print(f"Wrote {_display(args.output_fig_base)}.png/.pdf")

    print("\nItem-level moderators of locked-config commitment (per regime):")
    show = item_glm[item_glm["term"].isin(["log_n_params", "is_instruct_int"])]
    if not show.empty:
        print(
            show[
                ["regime", "term", "coef", "odds_ratio", "p_value", "n_models"]
            ].to_string(index=False, float_format="%.3f")
        )
    print("\nPaired base→instruct (Wilcoxon):")
    if not paired.empty:
        cols = [
            c
            for c in ["regime", "n_pairs", "coef", "mean_delta", "p_value", "status"]
            if c in paired.columns
        ]
        print(paired[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
