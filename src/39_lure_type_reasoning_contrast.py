"""
src/39_lure_type_reasoning_contrast.py

P-b lure-type stratification and correct-vs-incorrect reasoning contrast
(pre-registered in docs/methodology_decisions.md, 2026-07-22 supervision-meeting-2
entry; supervisor ideas 3 and 4). Two questions on the 10 locking items:
for each lure *type*, what is the lure and how often do models commit to it, and
does the reasoning on correct answers differ from the reasoning on incorrect ones?

Lure type is read from ``locked_config_index``:
- ``2`` -> "circle alpha intersects circle beta" lure (paper #1-5, 7, 8; 7 items),
- ``3`` -> "circle alpha is outside circle beta" lure (paper #6, 9, 10; 3 items).

The whole analysis is circle-conclusion (family separation holds by construction).
Only 3 items carry the outside lure, so that arm is underpowered; a null contrast
is reported plainly.

Two layers, two epistemic statuses:
1. **lure_type_accuracy** (choice-based, STABLE under the R-1 overhaul): per
   (tier, cot, lure_type) the pooled-model accuracy, lure-commitment share
   (parsed answer == the locked-config option) and NOTA share, from
   ``verbalized_fc`` responses; tiers reported separately, never pooled.
2. **correctness_feature_contrast** (feature-based, DEPENDENT on R-1): within the
   locking traces, ``feature_density ~ response_correct + (1|item) + (1|model)``
   per src/16 ``_per_1k`` marker, FDR-corrected across the feature family, with the
   descriptive correct/incorrect means. Reasoning-capable models are pooled across
   tiers with model as a random effect. ``truncated == 1`` rows are excluded.
   These use the CURRENT lexical proxies and will be re-run when R-1 lands.
3. **scaling_by_lure_type** (descriptive): the O-b ``mentions_scaling`` rate and
   accuracy split by lure type and correctness.

**Mandatory caveat carried in the output** (same as O-b): a trace is a verbal
report, not a verified computation, so a feature difference between correct and
incorrect answers is associational, not evidence that the feature caused the
answer.

Usage
-----
    python -m src.39_lure_type_reasoning_contrast

Inputs
------
    data/processed/phase1_responses_tok1024.csv        (tier L, labeled overlay)
    data/processed/phase1_responses_frontier.csv       (tier F, labeled overlay)
    data/processed/reasoning_features.csv              (from src/16; tier L)
    data/processed/reasoning_features_frontier.csv     (from src/16; tier F)
    data/processed/stimuli_phase1.csv

Outputs
-------
    results/tables/table42_lure_type_reasoning_contrast.csv
    results/figures/fig39_lure_type_reasoning_contrast.{png,pdf}
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from src.config import (
    DATA_PROCESSED,
    FIGURES,
    REASONING_FEATURES,
    REASONING_FEATURES_FRONTIER,
    RESPONSES_FRONTIER,
    RESPONSES_FRONTIER_LABELED,
    RESULTS,
    ROOT,
)
from src.plotting import set_default_style
from src.utils import load_responses_table
from src.analysis import to_binary as _to_binary

DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table42_lure_type_reasoning_contrast.csv"
DEFAULT_FIG = FIGURES / "fig39_lure_type_reasoning_contrast"

REGIME = "verbalized_fc"
TRACE_COTS: tuple[str, ...] = ("cot", "think")  # slices with a readable trace

# Lure type from the canonical 5-option ordering (see src/stimuli/load_canonical).
LURE_TYPE_BY_INDEX: dict[int, str] = {2: "intersects_lure", 3: "outside_lure"}

# Theory-relevant marker densities for the correct-vs-incorrect contrast. Negated
# necessity / possibility language is the "invalid, any configuration works" move;
# affirmed necessity is the surface trace of committing to the lure; the scan
# operations and counterexample cue complete the set.
CONTRAST_FEATURES: tuple[str, ...] = (
    "necessity_negation_per_1k",
    "necessity_affirmation_per_1k",
    "possibility_markers_per_1k",
    "counterexample_markers_per_1k",
    "self_correction_per_1k",
    "scaling_operation_per_1k",
    "translation_operation_per_1k",
)

CAVEAT = (
    "associational: a trace is a verbal report, not a verified computation; a "
    "feature difference does not show the feature drove the answer"
)


def _norm_sf(z: float) -> float:
    """Upper-tail standard-normal survival (two-sided p = 2 * sf(|z|))."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _load_frontier_responses() -> pd.DataFrame:
    path = (
        RESPONSES_FRONTIER_LABELED
        if RESPONSES_FRONTIER_LABELED.exists()
        else RESPONSES_FRONTIER
    )
    return pd.read_csv(path)


def build_lure_accuracy(responses: pd.DataFrame, tier: str) -> pd.DataFrame:
    """
    Per (tier, cot, lure_type): pooled-model accuracy, lure-commitment share and
    NOTA share on the locking items, from the verbalized_fc regime.

    Accuracy uses the fixed-denominator convention (an unparsed answer is
    incorrect); the commitment / NOTA shares are over *parsed* answers only, since
    an unparsed answer chose neither.
    """
    lock = responses[
        (responses["regime"] == REGIME)
        & (responses["inference_family"] == "circle_conclusion")
    ].copy()
    lock["lure_index"] = pd.to_numeric(lock["locked_config_index"], errors="coerce")
    lock = lock[lock["lure_index"].isin(LURE_TYPE_BY_INDEX)]
    if lock.empty:
        return pd.DataFrame()
    lock["lure_type"] = lock["lure_index"].astype(int).map(LURE_TYPE_BY_INDEX)
    lock["correct_int"] = _to_binary(lock["correct_bool"])
    lock["predicted_index"] = pd.to_numeric(lock["predicted_index"], errors="coerce")
    lock["nota_index"] = lock["n_conclusions"].astype(int) - 1

    rows: list[dict] = []
    for (cot, lure_type), cell in lock.groupby(["cot_condition", "lure_type"]):
        parsed = cell[cell["predicted_index"].notna()]
        n_parsed = len(parsed)
        rows.append(
            {
                "row_type": "lure_type_accuracy",
                "tier": tier,
                "cot_condition": cot,
                "regime": REGIME,
                "lure_type": lure_type,
                "n_items": int(cell["item_id"].nunique()),
                "n_models": int(cell["model_id"].nunique()),
                "n_obs": int(len(cell)),
                "accuracy": float(cell["correct_int"].mean()),
                "answer_rate": float(cell["predicted_index"].notna().mean()),
                "lure_commitment_share": (
                    float((parsed["predicted_index"] == parsed["lure_index"]).mean())
                    if n_parsed
                    else float("nan")
                ),
                "nota_share": (
                    float((parsed["predicted_index"] == parsed["nota_index"]).mean())
                    if n_parsed
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def build_contrast_frame(
    features: pd.DataFrame, correctness: pd.DataFrame
) -> pd.DataFrame:
    """
    Locking-item trace rows joined to correctness, ready for the contrast.

    Restricts to the readable-trace conditions (cot, think), the locking items and
    non-truncated rows; attaches ``lure_type`` and ``correct_int``.
    """
    feat = features.copy()
    feat["is_locking_b"] = feat["is_locking"].astype(str).isin({"True", "true"})
    feat["trunc"] = pd.to_numeric(feat["truncated"], errors="coerce").fillna(0)
    feat["lure_index"] = pd.to_numeric(feat["locked_config_index"], errors="coerce")
    feat = feat[
        feat["is_locking_b"]
        & feat["cot_condition"].isin(TRACE_COTS)
        & (feat["trunc"] == 0)
        & feat["lure_index"].isin(LURE_TYPE_BY_INDEX)
    ].copy()
    feat["lure_type"] = feat["lure_index"].astype(int).map(LURE_TYPE_BY_INDEX)
    for col in CONTRAST_FEATURES:
        if col in feat.columns:
            feat[col] = pd.to_numeric(feat[col], errors="coerce")

    corr = correctness[correctness["regime"] == REGIME][
        ["model_id", "item_id", "cot_condition", "correct_bool"]
    ].copy()
    corr["correct_int"] = _to_binary(corr["correct_bool"])
    merged = feat.merge(
        corr[["model_id", "item_id", "cot_condition", "correct_int"]],
        on=["model_id", "item_id", "cot_condition"],
        how="inner",
    )
    return merged


def fit_correctness_contrast(frame: pd.DataFrame, cot: str) -> pd.DataFrame:
    """
    Per feature: ``density ~ correct_int + (1|item) + (1|model)`` on one trace
    slice, FDR-corrected across the feature family, with descriptive means.

    A positive ``coef`` means the marker is denser on **correct** answers.
    ``(1|item)`` is the mixedlm group; ``(1|model)`` is a variance component, so
    both crossed random effects are modelled. Cells with a single correctness
    level or too little data record a status and are skipped from FDR.
    """
    data = frame[frame["cot_condition"] == cot]
    rows: list[dict] = []
    pvals: list[float] = []
    p_positions: list[int] = []
    for feature in CONTRAST_FEATURES:
        cell = data.dropna(subset=[feature, "correct_int"]).copy()
        correct = cell[cell["correct_int"] == 1][feature]
        incorrect = cell[cell["correct_int"] == 0][feature]
        base = {
            "row_type": "correctness_feature_contrast",
            "cot_condition": cot,
            "feature": feature,
            "n_correct": int(len(correct)),
            "n_incorrect": int(len(incorrect)),
            "n_models": int(cell["model_id"].nunique()),
            "n_items": int(cell["item_id"].nunique()),
            "mean_correct": float(correct.mean()) if len(correct) else float("nan"),
            "mean_incorrect": float(incorrect.mean())
            if len(incorrect)
            else float("nan"),
            "caveat": CAVEAT,
        }
        if (
            cell["correct_int"].nunique() < 2
            or cell["model_id"].nunique() < 2
            or cell["item_id"].nunique() < 2
            or len(cell) < 20
            or cell[feature].std(skipna=True) == 0
        ):
            rows.append({**base, "status": "insufficient variation"})
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = smf.mixedlm(
                    f"{feature} ~ correct_int",
                    cell,
                    groups=cell["item_id"],
                    vc_formula={"model": "0 + C(model_id)"},
                )
                res = model.fit(reml=False, method="lbfgs")
            coef = float(res.params["correct_int"])
            se = float(res.bse["correct_int"])
            p = float(res.pvalues["correct_int"])
            p_positions.append(len(rows))
            pvals.append(p)
            rows.append(
                {
                    **base,
                    "coef_correct": coef,
                    "std_err": se,
                    "p_value": p,
                    "status": "ok",
                }
            )
        except Exception as exc:  # noqa: BLE001 — record, never silently drop
            rows.append({**base, "status": f"failed: {type(exc).__name__}"})

    if pvals:
        _, p_fdr, _, _ = multipletests(pvals, method="fdr_bh")
        for pos, q in zip(p_positions, p_fdr):
            rows[pos]["p_value_fdr"] = float(q)
    return pd.DataFrame(rows)


def scaling_by_lure_type(frame: pd.DataFrame) -> pd.DataFrame:
    """Descriptive mentions_scaling rate and accuracy by lure type x correctness
    (the O-b protection, stratified). Small n on the outside lure."""
    if "mentions_scaling" not in frame.columns:
        return pd.DataFrame()
    df = frame.copy()
    df["mentions_scaling"] = pd.to_numeric(df["mentions_scaling"], errors="coerce")
    rows: list[dict] = []
    for (lure_type, correct_int), cell in df.groupby(["lure_type", "correct_int"]):
        rows.append(
            {
                "row_type": "scaling_by_lure_type",
                "lure_type": lure_type,
                "response_correct": int(correct_int),
                "n_obs": int(len(cell)),
                "n_items": int(cell["item_id"].nunique()),
                "mentions_scaling_rate": float(cell["mentions_scaling"].mean()),
                "caveat": CAVEAT,
            }
        )
    return pd.DataFrame(rows)


def plot_contrast(contrast: pd.DataFrame, out_base: Path) -> None:
    """Per-feature correct-vs-incorrect mean density (cot slice), FDR-sig starred."""
    set_default_style()
    df = contrast[
        (contrast["row_type"] == "correctness_feature_contrast")
        & (contrast["cot_condition"] == "cot")
    ].copy()
    if df.empty:
        return
    df = df.dropna(subset=["mean_correct", "mean_incorrect"])
    if df.empty:
        return
    df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.5 * len(df))))
    for i, row in df.iterrows():
        ax.plot(
            [row["mean_incorrect"], row["mean_correct"]],
            [i, i],
            color="grey",
            alpha=0.5,
            lw=1.4,
            zorder=1,
        )
    ax.scatter(
        df["mean_incorrect"], y, color="#d62728", s=40, zorder=2, label="incorrect"
    )
    ax.scatter(df["mean_correct"], y, color="#2ca02c", s=40, zorder=3, label="correct")
    labels = []
    for _, row in df.iterrows():
        star = ""
        q = row.get("p_value_fdr")
        if pd.notna(q) and q < 0.05:
            star = " *"
        labels.append(row["feature"].replace("_per_1k", "") + star)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("mean marker density (per 1k words), cot slice")
    ax.set_title(
        "Locking-item reasoning: correct vs incorrect answers\n"
        "(* = FDR p < .05; associational, not causal)"
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", type=Path, default=DEFAULT_STIMULI)
    parser.add_argument("--table-out", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []

    # Layer 1: lure-type accuracy, tiers separate.
    responses_by_tier: dict[str, pd.DataFrame] = {}
    for tier, loader in [
        ("local", load_responses_table),
        ("frontier", _load_frontier_responses),
    ]:
        try:
            responses_by_tier[tier] = loader()
        except FileNotFoundError:
            print(f"WARNING: no responses table for tier {tier!r}; skipping.")
            continue
        frames.append(build_lure_accuracy(responses_by_tier[tier], tier))

    # Layers 2-3: reasoning contrast, reasoning-capable models pooled with model RE.
    feature_frames: list[pd.DataFrame] = []
    for path in (REASONING_FEATURES, REASONING_FEATURES_FRONTIER):
        if path.exists():
            feature_frames.append(pd.read_csv(path, keep_default_na=False))
    contrast_frame = pd.DataFrame()
    if feature_frames and responses_by_tier:
        features = pd.concat(feature_frames, ignore_index=True)
        correctness = pd.concat(responses_by_tier.values(), ignore_index=True)
        contrast_frame = build_contrast_frame(features, correctness)
        for cot in TRACE_COTS:
            contrast = fit_correctness_contrast(contrast_frame, cot)
            if not contrast.empty:
                frames.append(contrast)
        scaling = scaling_by_lure_type(contrast_frame)
        if not scaling.empty:
            frames.append(scaling)
    else:
        print("WARNING: reasoning features or responses missing; contrast skipped.")

    table = pd.concat(frames, ignore_index=True)
    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table_out, index=False, encoding="utf-8")
    if not contrast_frame.empty:
        plot_contrast(table, args.fig_out)

    try:
        disp = args.table_out.relative_to(ROOT)
    except ValueError:
        disp = args.table_out
    print(f"Wrote {len(table)} rows to {disp}")

    acc = table[table["row_type"] == "lure_type_accuracy"]
    if not acc.empty:
        print("\nlure-type accuracy (no_cot / cot, verbalized_fc):")
        show = acc[acc["cot_condition"].isin(["no_cot", "cot"])][
            [
                "tier",
                "cot_condition",
                "lure_type",
                "n_items",
                "accuracy",
                "lure_commitment_share",
                "nota_share",
            ]
        ]
        print(show.to_string(index=False, float_format="%.3f"))
    con = table[
        (table["row_type"] == "correctness_feature_contrast")
        & (table["cot_condition"] == "cot")
        & (table["status"] == "ok")
    ]
    if not con.empty:
        print(
            "\ncorrect-vs-incorrect feature contrast (cot slice; +coef = denser when correct):"
        )
        print(
            con[
                [
                    "feature",
                    "mean_correct",
                    "mean_incorrect",
                    "coef_correct",
                    "p_value",
                    "p_value_fdr",
                ]
            ].to_string(index=False, float_format="%.3f")
        )


if __name__ == "__main__":
    main()
