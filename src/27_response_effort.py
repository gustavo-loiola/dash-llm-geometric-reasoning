"""
src/27_response_effort.py

Is the number of tokens a model spends on an answer related to item difficulty?
(2026-07-07 methodology entry, sub-decision d; supervisor question Q9 + the de
Varda token-length↔human-RT analysis merged from the Phase-3 handoff.)

Three views on the CoT slice, **self-hosted models only** (hosted backends
return no token ids, so ``reasoning_token_len`` is NaN and they are dropped):

1. **length ↔ human difficulty** (across items). Spearman between the model's
   reasoning token length and the *paper-anchored* human difficulty (1 − human
   accuracy) per family-separated cell. Positive = the model writes more on
   items humans find hard.
2. **length ↔ human RT** (across items, the de Varda DV). Spearman between token
   length and human z-scored RT, reusing the RT extraction of ``src/21``; plus a
   pooled mixed model on ``log1p(token_len)``.
3. **length → own correctness** (within item). ``correct ~ z(token_len) +
   C(validity) + (1|item) + (1|model)`` per inference family — does spending more
   tokens help or doom? Reported with a truncation-excluded robustness fit.

Family separation is enforced throughout (4- and 5-option items never pool).

Usage
-----
    python -m src.27_response_effort

Inputs
------
    data/processed/reasoning_features.csv          (from src/16)
    data/processed/phase1_responses_tok1024.csv    (or *_labeled.csv if present)
    data/processed/human_per_item_rates.csv        (from src/09)
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp{1,2,4}DataSet.csv

Outputs
-------
    results/tables/table28_response_effort.csv
        Long table, ``row_type`` ∈ {length_vs_difficulty, length_vs_rt,
        pooled_length_rt, within_item_glm}.
    results/figures/fig27_response_effort.{png,pdf}
        Per-model Spearman of token length vs difficulty and vs human RT.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.load_humans import apply_paper_inclusion_criteria, load_humans
from src.model_metadata import attach_model_metadata
from src.plotting import set_default_style
from src.utils import responses_table_path

# Reuse the RT aggregation from src/21 (single source of truth for the
# correct-trials, within-experiment z-scored human RT). The module name starts
# with a digit, so load it by spec rather than importing.
_S21_PATH = Path(__file__).resolve().parent / "21_confidence_rt_correlation.py"
_S21_SPEC = importlib.util.spec_from_file_location("confidence_rt", _S21_PATH)
assert _S21_SPEC is not None and _S21_SPEC.loader is not None
_confidence_rt = importlib.util.module_from_spec(_S21_SPEC)
_S21_SPEC.loader.exec_module(_confidence_rt)
compute_human_item_rt = _confidence_rt.compute_human_item_rt

DEFAULT_FEATURES = DATA_PROCESSED / "reasoning_features.csv"
DEFAULT_RESPONSES = responses_table_path()
DEFAULT_HUMAN_RATES = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table28_response_effort.csv"
DEFAULT_FIG = FIGURES / "fig27_response_effort"

HEADLINE_COT = "cot"  # reasoning length is only meaningful under CoT
MIN_ITEMS = 4
Z_975 = 1.959963984540054


def _to_binary(series: pd.Series) -> pd.Series:
    truthy = {True, 1, "True", "1", "1.0", "true"}
    return series.map(lambda v: 1 if v in truthy else 0).astype(int)


def build_effort_frame(
    features: pd.DataFrame, responses: pd.DataFrame, human_rates: pd.DataFrame
) -> pd.DataFrame:
    """Per (model_id, item_id) on the CoT slice: token length, correctness, human
    difficulty (1 − accuracy) and z-scored RT, restricted to self-hosted models."""
    feat = features[features["cot_condition"] == HEADLINE_COT].copy()
    feat["reasoning_token_len"] = pd.to_numeric(
        feat["reasoning_token_len"], errors="coerce"
    )
    feat = feat.dropna(subset=["reasoning_token_len"])  # hosted → NaN → dropped
    feat["truncated"] = _to_binary(feat["truncated"])

    resp = responses[responses["regime"] == "verbalized_fc"].copy()
    if "cot_condition" not in resp.columns:
        resp["cot_condition"] = "no_cot"
    resp = resp[resp["cot_condition"] == HEADLINE_COT]
    resp["correct_int"] = _to_binary(resp["correct_bool"])
    feat = feat.merge(
        resp[["model_id", "item_id", "correct_int"]],
        on=["model_id", "item_id"],
        how="left",
    )

    human = human_rates[["experiment", "item_id", "accuracy"]].copy()
    human["human_difficulty"] = 1.0 - human["accuracy"]
    feat = feat.merge(human, on="item_id", how="inner")

    trials = apply_paper_inclusion_criteria(load_humans())
    rt = compute_human_item_rt(trials)[["experiment", "item_id", "z_rt"]]
    feat = feat.merge(rt, on=["experiment", "item_id"], how="left")
    return attach_model_metadata(feat, warn=False)


def _per_model_spearman(
    frame: pd.DataFrame,
    y_col: str,
    row_type: str,
    effort_col: str = "reasoning_token_len",
) -> pd.DataFrame:
    """
    Per (model_id, cot, experiment, inference_family): Spearman(effort, y).

    Parameters
    ----------
    frame : pd.DataFrame
        Long frame with one row per (model_id, item_id) in a cell.
    y_col : str
        The correlate (human difficulty, z-scored RT, …).
    row_type : str
        Value written into the output's ``row_type`` column.
    effort_col : str, optional
        Which effort measure to correlate. Defaults to ``reasoning_token_len``
        (``len(generated_token_ids)``, the WHOLE generation, self-hosted only),
        which is what ``table28`` is built on, so the default keeps that table
        byte-identical. This change deliberately adds **no** output column:
        ``table28`` predates the amendment, and regenerating it to gain a
        constant provenance column would fold in unrelated drift in
        ``reasoning_features.csv``.

        ``src/33`` passes ``n_reasoning_tokens`` instead: the provider-reported
        **trace-only** count, which is the only effort measure available for
        hosted models. The two are different quantities from different sources
        and must never be pooled in one cell, which is why this is an explicit
        argument rather than a fallback chain. A caller that emits rows from more
        than one measure must record which one produced each row in its own
        output.
    """
    rows: list[dict] = []
    keys = ["model_id", "cot_condition", "experiment", "inference_family"]
    for (model_id, cot, exp, fam), cell in frame.groupby(keys):
        pair = cell.dropna(subset=[effort_col, y_col])
        n = len(pair)
        if n < MIN_ITEMS or pair[effort_col].std() == 0 or pair[y_col].std() == 0:
            continue
        res = spearmanr(pair[effort_col], pair[y_col])
        meta = attach_model_metadata(
            pd.DataFrame({"model_id": [model_id]}), warn=False
        ).iloc[0]
        rows.append(
            {
                "row_type": row_type,
                "model_id": model_id,
                "cot_condition": cot,
                "experiment": int(exp),
                "inference_family": fam,
                "n_items": n,
                "spearman_rho": float(res.statistic),
                "spearman_p": float(res.pvalue),
                "family": meta["family"],
                "n_params_b": meta["n_params_b"],
                "is_instruct": meta["is_instruct"],
            }
        )
    return pd.DataFrame(rows)


def fit_pooled_length_rt(frame: pd.DataFrame) -> pd.DataFrame:
    """Pooled de Varda model per (experiment, inference_family): log1p(token_len)
    ~ z_rt + C(validity) + (1|model). Linear on log length (a count-appropriate
    NB mixed model is not available in statsmodels; log1p linearises)."""
    rows: list[dict] = []
    data = frame.dropna(subset=["reasoning_token_len", "z_rt"]).copy()
    data["log_len"] = np.log1p(data["reasoning_token_len"].astype(float))
    for (exp, fam), cell in data.groupby(["experiment", "inference_family"]):
        meta = {
            "row_type": "pooled_length_rt",
            "experiment": int(exp),
            "inference_family": fam,
            "n_obs": int(len(cell)),
            "n_models": int(cell["model_id"].nunique()),
            "n_items": int(cell["item_id"].nunique()),
        }
        if cell["model_id"].nunique() < 2 or len(cell) < 8 or cell["z_rt"].std() == 0:
            rows.append({**meta, "term": "z_rt", "status": "insufficient data"})
            continue
        formula = "log_len ~ z_rt" + (
            " + C(validity)" if cell["validity"].nunique() > 1 else ""
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = smf.mixedlm(formula, cell, groups=cell["model_id"]).fit()
            rows.append(
                {
                    **meta,
                    "term": "z_rt",
                    "coef": float(res.params["z_rt"]),
                    "std_err": float(res.bse["z_rt"]),
                    "ci_lower": float(res.conf_int().loc["z_rt", 0]),
                    "ci_upper": float(res.conf_int().loc["z_rt", 1]),
                    "p_value": float(res.pvalues["z_rt"]),
                    "status": "ok",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {**meta, "term": "z_rt", "status": f"failed: {type(exc).__name__}"}
            )
    return pd.DataFrame(rows)


def fit_within_item(frame: pd.DataFrame, exclude_truncated: bool) -> pd.DataFrame:
    """Within-item: correct ~ z(token_len) + C(validity) + (1|item) + (1|model),
    per inference family. ``exclude_truncated`` gives the robustness variant."""
    rows: list[dict] = []
    data = frame.dropna(subset=["reasoning_token_len", "correct_int"]).copy()
    if exclude_truncated:
        data = data[data["truncated"] == 0]
    tag = "within_item_glm_no_trunc" if exclude_truncated else "within_item_glm"
    for fam, cell in data.groupby("inference_family"):
        meta = {
            "row_type": tag,
            "inference_family": fam,
            "n_obs": int(len(cell)),
            "n_models": int(cell["model_id"].nunique()),
            "n_items": int(cell["item_id"].nunique()),
        }
        if (
            cell["correct_int"].nunique() < 2
            or cell["model_id"].nunique() < 2
            or len(cell) < 20
            or cell["reasoning_token_len"].std() == 0
        ):
            rows.append({**meta, "term": "z_len", "status": "insufficient variation"})
            continue
        cell = cell.copy()
        cell["z_len"] = (
            cell["reasoning_token_len"] - cell["reasoning_token_len"].mean()
        ) / cell["reasoning_token_len"].std()
        formula = "correct_int ~ z_len" + (
            " + C(validity)" if cell["validity"].nunique() > 1 else ""
        )
        vc = {"item": "0 + C(item_id)", "model": "0 + C(model_id)"}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = BinomialBayesMixedGLM.from_formula(formula, vc, cell)
                res = model.fit_vb()
            idx = list(model.exog_names).index("z_len")
            coef = float(np.asarray(res.fe_mean)[idx])
            se = float(np.asarray(res.fe_sd)[idx])
            rows.append(
                {
                    **meta,
                    "term": "z_len",
                    "coef": coef,
                    "std_err": se,
                    "ci_lower": coef - Z_975 * se,
                    "ci_upper": coef + Z_975 * se,
                    "odds_ratio": float(np.exp(coef)),
                    "p_value": float(2 * _norm_sf(abs(coef / se)))
                    if se > 0
                    else float("nan"),
                    "status": "ok",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {**meta, "term": "z_len", "status": f"failed: {type(exc).__name__}"}
            )
    return pd.DataFrame(rows)


def _norm_sf(x: float) -> float:
    """Survival function of the standard normal (avoids a scipy import churn)."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _draw(diff: pd.DataFrame, rt: pd.DataFrame, output_base: Path) -> None:
    set_default_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (tbl, title) in zip(
        axes,
        [(diff, "token length vs human difficulty"), (rt, "token length vs human RT")],
    ):
        if tbl.empty:
            ax.set_title(f"{title}\n(no cells)")
            continue
        sub = tbl.dropna(subset=["spearman_rho", "n_params_b"]).copy()
        sub["log_n_params"] = np.log(sub["n_params_b"].astype(float))
        families = sorted(sub["family"].dropna().unique())
        palette = dict(
            zip(families, plt.cm.tab10(np.linspace(0, 1, max(len(families), 1))))
        )
        for fam in families:
            f = sub[sub["family"] == fam]
            ax.scatter(
                f["log_n_params"],
                f["spearman_rho"],
                color=palette[fam],
                s=30,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.3,
                label=fam,
            )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
        ax.set_xlabel("log params (B)")
        ax.set_ylabel("Spearman ρ")
        ax.set_title(title, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=min(len(labels), 6), fontsize=8
        )
    fig.suptitle(
        "Response effort (CoT reasoning token length), self-hosted models", fontsize=11
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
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
    parser.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument("--human-rates", type=Path, default=DEFAULT_HUMAN_RATES)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    for path, hint in [
        (args.features, "src.16_extract_reasoning_features"),
        (args.human_rates, "src.09_compute_human_rates"),
    ]:
        if not path.exists():
            print(f"Missing {path}. Run `python -m {hint}` first.")
            return
    if not args.responses.exists():
        print(f"LLM responses not found at {args.responses}; nothing to do.")
        return

    features = pd.read_csv(args.features)
    responses = pd.read_csv(args.responses, keep_default_na=False)
    human_rates = pd.read_csv(args.human_rates)

    frame = build_effort_frame(features, responses, human_rates)
    if frame.empty:
        print("No self-hosted CoT rows with token lengths; nothing to do.")
        return

    diff = _per_model_spearman(frame, "human_difficulty", "length_vs_difficulty")
    rt = _per_model_spearman(frame, "z_rt", "length_vs_rt")
    pooled = fit_pooled_length_rt(frame)
    within = fit_within_item(frame, exclude_truncated=False)
    within_nt = fit_within_item(frame, exclude_truncated=True)
    out = pd.concat([diff, rt, pooled, within, within_nt], ignore_index=True)

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(out)} rows to {_display(args.output_table)}")

    _draw(diff, rt, args.output_fig_base)
    print(f"Wrote {_display(args.output_fig_base)}.png/.pdf")

    if not within.empty:
        print("\nWithin-item: token length → own correctness (per family):")
        cols = [
            c
            for c in [
                "inference_family",
                "coef",
                "odds_ratio",
                "p_value",
                "n_obs",
                "status",
            ]
            if c in within.columns
        ]
        print(within[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
