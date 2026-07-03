"""
src/18_fit_reasoning_models.py

Inferential headline of the reasoning-text analysis: enter model **size**
(``log_n_params``), **family**, and **base-vs-instruct** as formal fixed-effect
predictors of (1) how each model structures its reasoning, and (2) whether
reasoning structure explains the locking bias. Both model families use the CoT
slice (``cot_condition="cot"``) and the variational-Bayes mixed-GLM machinery
already used by ``06b`` / ``14b``. Pre-registered in
``docs/methodology_decisions.md`` (2026-06-24 reasoning-text entry, decision 4).

Model family 1 — size/family → reasoning structure (``table17``):
    For each feature, ``feature ~ log_n_params + C(family) + is_instruct + (1|item)``.
    Logistic (binary features), Poisson with ``log1p(reasoning_word_len)`` as a
    verbosity covariate (count features; size effect is net of length), linear
    on ``log1p(word_len)`` for length. Benjamini–Hochberg FDR across the feature
    family, per term. Hosted models (NaN size) drop from these fits.

Model family 2 — reasoning structure → bias (``table18``):
    On circle-conclusion locking-invalid items,
    ``locked_config_commitment ~ counterexample_markers + log_n_params + C(family)
    + (1|item) + (1|model)``. Tests whether counterexample search reduces the
    locking bias net of size/family (the Hamami prediction → negative
    ``counterexample_markers`` coefficient).

Usage
-----
    python -m src.18_fit_reasoning_models

Inputs
------
    data/processed/reasoning_features.csv          (from src/16)
    data/processed/phase1_responses.csv            (or *_labeled.csv if present)

Outputs
-------
    results/tables/table17_reasoning_structure_coefficients.csv
    results/tables/table18_reasoning_bias_link.csv
    results/figures/fig19_reasoning_structure_forest.{png,pdf}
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
from scipy.stats import norm
from statsmodels.genmod.bayes_mixed_glm import (
    BinomialBayesMixedGLM,
    PoissonBayesMixedGLM,
)
from statsmodels.stats.multitest import multipletests

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.model_metadata import attach_model_metadata
from src.plotting import set_default_style
from src.utils import load_responses_table

DEFAULT_FEATURES = DATA_PROCESSED / "reasoning_features.csv"
DEFAULT_TABLE17 = RESULTS / "tables" / "table17_reasoning_structure_coefficients.csv"
DEFAULT_TABLE18 = RESULTS / "tables" / "table18_reasoning_bias_link.csv"
DEFAULT_FOREST = FIGURES / "fig19_reasoning_structure_forest"

HEADLINE_COT = "cot"
Z_975 = 1.959963984540054

BINARY_FEATURES = ["truncated", "committed", "coordinate_instantiation"]
COUNT_FEATURES = [
    "counterexample_markers",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    "option_enumeration_count",
]
LENGTH_FEATURE = "reasoning_word_len"
FEATURE_ORDER = BINARY_FEATURES + COUNT_FEATURES + [LENGTH_FEATURE]

FEATURE_LABELS: dict[str, str] = {
    "truncated": "truncation",
    "committed": "commit",
    "coordinate_instantiation": "coordinate use",
    "counterexample_markers": "counterexample",
    "definitional_moves": "definitional",
    "logical_connectives": "connectives",
    "hedging": "hedging",
    "self_correction": "self-correction",
    "option_enumeration_count": "option enum.",
    "reasoning_word_len": "word length",
}

_ROW_KEYS = [
    "feature",
    "term",
    "estimator",
    "coef",
    "std_err",
    "ci_lower",
    "ci_upper",
    "ratio",
    "z",
    "p_value",
    "n_obs",
    "n_models",
    "status",
]


def _to_binary(series: pd.Series) -> pd.Series:
    """Coerce a 0/1 or True/False (possibly string) column to int 0/1."""
    truthy = {True, 1, "True", "1", "1.0"}
    return series.map(lambda v: 1 if v in truthy else 0).astype(int)


def _center(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean-center the named continuous columns.

    The variational-Bayes Poisson/logistic optimiser overflows on the raw
    ``log(word_len)`` scale (linear predictor ~ exp of a large offset); centering
    fixes convergence and changes only the intercept, not the reported slopes
    (verified: ``logical_connectives`` gives the same size slope centered or
    raw). See ``docs/methodology_decisions.md`` (2026-06-24, decision 4, impl.
    note)."""
    df = df.copy()
    for col in cols:
        df[col] = df[col] - df[col].mean()
    return df


def _fit_vb_with_status(model: object) -> tuple[object, str]:
    """Fit a Bayes mixed-GLM by VB, recording (and silencing) the
    non-convergence warning so the coefficient table can flag it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit_vb()
    nonconverged = any("did not converge" in str(w.message).lower() for w in caught)
    return result, ("warning: VB did not converge" if nonconverged else "ok")


def _vb_rows(
    result: object,
    exog_names: list[str],
    feature: str,
    estimator: str,
    n_obs: int,
    n_models: int,
    status: str = "ok",
) -> list[dict]:
    """Tidy one VB mixed-GLM fit: posterior mean/sd per fixed effect, with an
    approximate Wald z/p and exp(coef) ratio."""
    mean = np.asarray(result.fe_mean)
    sd = np.asarray(result.fe_sd)
    rows: list[dict] = []
    for i, name in enumerate(exog_names):
        coef = float(mean[i])
        se = float(sd[i])
        z = coef / se if se > 0 else float("nan")
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else float("nan")
        rows.append(
            {
                "feature": feature,
                "term": name,
                "estimator": estimator,
                "coef": coef,
                "std_err": se,
                "ci_lower": coef - Z_975 * se,
                "ci_upper": coef + Z_975 * se,
                "ratio": float(np.exp(coef)),
                "z": z,
                "p_value": p,
                "n_obs": n_obs,
                "n_models": n_models,
                "status": status,
            }
        )
    return rows


def _mixedlm_rows(
    result: object, feature: str, n_obs: int, n_models: int
) -> list[dict]:
    """Tidy a MixedLM fit (linear, single random intercept); drops 'Group Var'."""
    ci = result.conf_int()
    rows: list[dict] = []
    for name in result.params.index:
        if name == "Group Var":
            continue
        rows.append(
            {
                "feature": feature,
                "term": name,
                "estimator": "linear_mixedlm",
                "coef": float(result.params[name]),
                "std_err": float(result.bse[name]),
                "ci_lower": float(ci.loc[name, 0]),
                "ci_upper": float(ci.loc[name, 1]),
                "ratio": float("nan"),
                "z": float(result.tvalues[name]),
                "p_value": float(result.pvalues[name]),
                "n_obs": n_obs,
                "n_models": n_models,
                "status": "ok",
            }
        )
    return rows


def _failed_row(feature: str, estimator: str, n_obs: int, n_models: int, msg: str) -> dict:
    base = dict.fromkeys(_ROW_KEYS, float("nan"))
    base.update(
        feature=feature,
        term="(no fit)",
        estimator=estimator,
        n_obs=n_obs,
        n_models=n_models,
        status=msg,
    )
    return base


def fit_structure_model(data: pd.DataFrame, feature: str, kind: str) -> list[dict]:
    """Fit one feature's size/family model. ``kind`` ∈ {binary, count, length}."""
    n_obs = int(len(data))
    n_models = int(data["model_id"].nunique())
    if n_obs == 0 or n_models < 2 or data["family"].nunique() < 2:
        return [_failed_row(feature, kind, n_obs, n_models, "skipped: insufficient data")]
    try:
        if kind == "length":
            df = data.copy()
            df["_y"] = np.log1p(df[feature].astype(float))
            res = smf.mixedlm(
                "_y ~ log_n_params + C(family) + is_instruct_int",
                df,
                groups=df["item_id"],
            ).fit()
            return _mixedlm_rows(res, feature, n_obs, n_models)
        if kind == "binary":
            data = _center(data, ["log_n_params"])
            formula = f"{feature} ~ log_n_params + C(family) + is_instruct_int"
            model = BinomialBayesMixedGLM.from_formula(
                formula, {"item": "0 + C(item_id)"}, data
            )
            estimator = "logistic_vb"
        else:  # count
            data = _center(data, ["log_n_params", "log_word_len"])
            formula = (
                f"{feature} ~ log_n_params + C(family) + is_instruct_int + log_word_len"
            )
            model = PoissonBayesMixedGLM.from_formula(
                formula, {"item": "0 + C(item_id)"}, data
            )
            estimator = "poisson_vb"
        res, status = _fit_vb_with_status(model)
        return _vb_rows(
            res, list(model.exog_names), feature, estimator, n_obs, n_models, status
        )
    except Exception as exc:  # noqa: BLE001 — record, don't crash the table
        return [_failed_row(feature, kind, n_obs, n_models, f"failed: {type(exc).__name__}")]


def _prepare_structure_data(features: pd.DataFrame) -> pd.DataFrame:
    """CoT slice + metadata; drop hosted models (NaN size) since log_n_params is
    the focal predictor. Adds is_instruct_int and log_word_len."""
    df = features[features["cot_condition"] == HEADLINE_COT].copy()
    df = attach_model_metadata(df, warn=False)
    df = df[df["log_n_params"].notna()].copy()
    df["is_instruct_int"] = _to_binary(df["is_instruct"])
    df["log_word_len"] = np.log1p(pd.to_numeric(df["reasoning_word_len"], errors="coerce"))
    return df


def _add_fdr(table: pd.DataFrame) -> pd.DataFrame:
    """Benjamini–Hochberg FDR across the feature family, within each term."""
    table = table.copy()
    table["p_value_fdr"] = float("nan")
    ok = table[table["p_value"].notna()]
    for _, idx in ok.groupby("term").groups.items():
        pvals = table.loc[idx, "p_value"].to_numpy()
        _, padj, _, _ = multipletests(pvals, method="fdr_bh")
        table.loc[idx, "p_value_fdr"] = padj
    return table


def fit_all_structure(features: pd.DataFrame) -> pd.DataFrame:
    """Model family 1 table (table17): one row per (feature, term) + FDR."""
    data = _prepare_structure_data(features)
    rows: list[dict] = []
    for feature in BINARY_FEATURES:
        sub = data.dropna(subset=[feature, "log_n_params", "is_instruct_int"]).copy()
        sub[feature] = _to_binary(sub[feature])
        rows += fit_structure_model(sub, feature, "binary")
    for feature in COUNT_FEATURES:
        sub = data.dropna(
            subset=[feature, "log_n_params", "is_instruct_int", "log_word_len"]
        ).copy()
        rows += fit_structure_model(sub, feature, "count")
    sub = data.dropna(subset=[LENGTH_FEATURE, "log_n_params", "is_instruct_int"]).copy()
    rows += fit_structure_model(sub, LENGTH_FEATURE, "length")
    return _add_fdr(pd.DataFrame(rows))


def build_bias_link_data(
    features: pd.DataFrame, responses: pd.DataFrame
) -> pd.DataFrame:
    """Join CoT reasoning features to the verbalized-FC predictions and build the
    locked-config-commitment outcome on circle-conclusion locking-invalid items."""
    key = ["model_id", "item_id", "cot_condition", "gen_text_sha256"]
    resp = responses[responses["regime"] == "verbalized_fc"].copy()
    if "cot_condition" not in resp.columns:
        resp["cot_condition"] = "no_cot"
    resp = resp[resp["cot_condition"] == HEADLINE_COT]
    feat = features[features["cot_condition"] == HEADLINE_COT]
    merged = resp.merge(
        feat[key + ["counterexample_markers", "reasoning_word_len"]], on=key, how="inner"
    )
    merged = attach_model_metadata(merged, warn=False)

    merged = merged[
        (merged["inference_family"] == "circle_conclusion")
        & (merged["validity"] == "invalid")
        & (merged["is_locking"].astype(str) == "True")
    ].copy()
    merged["predicted_index"] = pd.to_numeric(merged["predicted_index"], errors="coerce")
    merged["locked_config_index"] = pd.to_numeric(
        merged["locked_config_index"], errors="coerce"
    )
    merged = merged.dropna(
        subset=["predicted_index", "locked_config_index", "log_n_params"]
    )
    merged["locked_config_commitment"] = (
        merged["predicted_index"].astype(int) == merged["locked_config_index"].astype(int)
    ).astype(int)
    return merged


def fit_bias_link(data: pd.DataFrame) -> pd.DataFrame:
    """Model family 2 (table18): locked-config commitment on counterexample search
    + size + family, with item and model random intercepts."""
    n_obs = int(len(data))
    n_models = int(data["model_id"].nunique()) if n_obs else 0
    n_items = int(data["item_id"].nunique()) if n_obs else 0
    meta = {"n_obs": n_obs, "n_models": n_models, "n_items": n_items}
    if (
        n_obs == 0
        or data["locked_config_commitment"].nunique() < 2
        or n_models < 2
        or data["family"].nunique() < 2
    ):
        row = dict.fromkeys(
            ["term", "coef", "std_err", "ci_lower", "ci_upper", "odds_ratio", "z", "p_value"],
            float("nan"),
        )
        row.update(meta, term="(skipped)", estimator="binomial_bayes_mixed_glm",
                   status="skipped: insufficient variation / <2 levels")
        return pd.DataFrame([row])

    data = _center(data, ["counterexample_markers", "log_n_params"])
    vc = {"item": "0 + C(item_id)", "model": "0 + C(model_id)"}
    try:
        model = BinomialBayesMixedGLM.from_formula(
            "locked_config_commitment ~ counterexample_markers + log_n_params + C(family)",
            vc,
            data,
        )
        res, fit_status = _fit_vb_with_status(model)
    except Exception as exc:  # noqa: BLE001
        row = dict.fromkeys(
            ["term", "coef", "std_err", "ci_lower", "ci_upper", "odds_ratio", "z", "p_value"],
            float("nan"),
        )
        row.update(meta, term="(failed)", estimator="binomial_bayes_mixed_glm",
                   status=f"failed: {type(exc).__name__}")
        return pd.DataFrame([row])

    mean = np.asarray(res.fe_mean)
    sd = np.asarray(res.fe_sd)
    rows: list[dict] = []
    for i, name in enumerate(model.exog_names):
        coef = float(mean[i])
        se = float(sd[i])
        z = coef / se if se > 0 else float("nan")
        rows.append(
            {
                **meta,
                "term": name,
                "estimator": "binomial_bayes_mixed_glm",
                "coef": coef,
                "std_err": se,
                "ci_lower": coef - Z_975 * se,
                "ci_upper": coef + Z_975 * se,
                "odds_ratio": float(np.exp(coef)),
                "z": z,
                "p_value": float(2 * norm.sf(abs(z))) if np.isfinite(z) else float("nan"),
                "status": fit_status,
            }
        )
    return pd.DataFrame(rows)


def _draw_forest(table17: pd.DataFrame, output_base: Path) -> None:
    """Forest of the size and instruct fixed effects across features (table17)."""
    set_default_style()
    panels = [
        ("log_n_params", "Size effect (per log-unit params)"),
        ("is_instruct_int", "Instruct effect (instruct − base)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    order_index = {f: i for i, f in enumerate(FEATURE_ORDER)}
    for ax, (term, title) in zip(axes, panels):
        sub = table17[(table17["term"] == term) & table17["coef"].notna()].copy()
        if sub.empty:
            ax.set_title(f"{title}\n(no fits)")
            continue
        sub["_order"] = sub["feature"].map(order_index)
        sub = sub.sort_values("_order", ascending=False)
        y = np.arange(len(sub))
        ax.errorbar(
            sub["coef"],
            y,
            xerr=[sub["coef"] - sub["ci_lower"], sub["ci_upper"] - sub["coef"]],
            fmt="o",
            color="#1f77b4",
            ecolor="gray",
            capsize=2,
            linewidth=1,
        )
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([FEATURE_LABELS.get(f, f) for f in sub["feature"]])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("coefficient (per-feature link scale)")
    fig.suptitle(
        "Size & instruct effects on reasoning structure (CoT; (1|item))\n"
        "logit for binary, log-rate for counts, linear for log word length",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output-table17", type=Path, default=DEFAULT_TABLE17)
    parser.add_argument("--output-table18", type=Path, default=DEFAULT_TABLE18)
    parser.add_argument("--forest-base", type=Path, default=DEFAULT_FOREST)
    args = parser.parse_args()

    if not args.features.exists():
        print(
            f"No reasoning features at {args.features}. Run "
            "`python -m src.16_extract_reasoning_features` first."
        )
        return
    features = pd.read_csv(args.features)
    if features.empty:
        print(f"No rows in {args.features}; nothing to fit.")
        return

    # --- Model family 1: size/family → reasoning structure ---
    table17 = fit_all_structure(features)
    args.output_table17.parent.mkdir(parents=True, exist_ok=True)
    table17.to_csv(args.output_table17, index=False, encoding="utf-8")
    print(f"Wrote {len(table17)} coefficient rows to {_display(args.output_table17)}")
    _draw_forest(table17, args.forest_base)
    print(f"Wrote {_display(args.forest_base)}.png/.pdf")

    # --- Model family 2: reasoning structure → bias ---
    responses = load_responses_table()
    link_data = build_bias_link_data(features, responses)
    table18 = fit_bias_link(link_data)
    table18.to_csv(args.output_table18, index=False, encoding="utf-8")
    print(f"Wrote {len(table18)} row(s) to {_display(args.output_table18)}")

    # --- console summary: the headline size effects ---
    print("\nSize (log_n_params) effect per feature [FDR within term]:")
    size = table17[table17["term"] == "log_n_params"][
        ["feature", "estimator", "coef", "ci_lower", "ci_upper", "p_value", "p_value_fdr"]
    ]
    print(size.to_string(index=False, float_format="%.3f"))

    print("\nBias link — counterexample_markers → locked-config commitment:")
    focal = table18[table18["term"] == "counterexample_markers"]
    if not focal.empty:
        print(
            focal[["coef", "ci_lower", "ci_upper", "odds_ratio", "p_value", "n_obs", "n_models"]]
            .to_string(index=False, float_format="%.3f")
        )
    else:
        print(table18[["term", "status", "n_obs", "n_models"]].to_string(index=False))


if __name__ == "__main__":
    main()
