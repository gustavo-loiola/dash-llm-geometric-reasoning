"""
src/17_describe_reasoning.py

Descriptive companion to the reasoning-text analysis: per-model means (with
seeded bootstrap 95% CIs) of the deterministic reasoning features, plus two
figures that read the size/family structure off the means — a model×feature
"fingerprint" heatmap and per-feature size-scaling curves. The inferential
headline (formal size/family fixed effects) is ``src/18_fit_reasoning_models.py``.

Figures use the **CoT slice** only (``cot_condition="cot"``): no-CoT text-model
generations are typically the bare option, so reasoning structure is meaningful
under CoT (and for hosted models that reason spontaneously). The table carries
both conditions. Pre-registered in ``docs/methodology_decisions.md`` (2026-06-24
reasoning-text entry, decision 5).

Usage
-----
    python -m src.17_describe_reasoning

Inputs
------
    data/processed/reasoning_features.csv   (from src/16)

Outputs
-------
    results/tables/table16_reasoning_feature_descriptives.csv
        One row per (model_id, cot_condition, feature): n, mean, ci_lower,
        ci_upper (bootstrap percentile 95%, RANDOM_SEED), plus family / n_params_b.
    results/figures/fig17_reasoning_fingerprint.{png,pdf}
        Heatmap of z-scored per-model feature means (CoT slice), rows = models
        ordered by family then size, cols = features.
    results/figures/fig18_reasoning_size_scaling.{png,pdf}
        Each feature's per-model mean vs log parameter count (CoT slice), one
        marker series per family. Hosted models (NaN size) are omitted from this
        figure only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_PROCESSED, FIGURES, RANDOM_SEED, RESULTS, ROOT
from src.model_metadata import attach_model_metadata
from src.plotting import set_default_style

DEFAULT_INPUT = DATA_PROCESSED / "reasoning_features.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table16_reasoning_feature_descriptives.csv"
DEFAULT_FINGERPRINT = FIGURES / "fig17_reasoning_fingerprint"
DEFAULT_SCALING = FIGURES / "fig18_reasoning_size_scaling"

HEADLINE_COT = "cot"
N_BOOT = 2000

# Numeric features summarised. Booleans (truncated/committed/coordinate) are
# 0/1 so their mean is a rate; counts and lengths average directly.
FEATURE_COLS: list[str] = [
    "reasoning_word_len",
    "reasoning_token_len",
    "truncated",
    "committed",
    "option_enumeration_coverage",
    "counterexample_markers",
    "coordinate_instantiation",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    # 2026-07-02 amendment: thinking-format usage described, not filtered.
    "think_tag",
]

FEATURE_LABELS: dict[str, str] = {
    "reasoning_word_len": "word length",
    "reasoning_token_len": "token length",
    "truncated": "truncation rate",
    "committed": "commit rate",
    "option_enumeration_coverage": "option coverage",
    "counterexample_markers": "counterexample",
    "coordinate_instantiation": "coordinate use",
    "definitional_moves": "definitional",
    "logical_connectives": "connectives",
    "hedging": "hedging",
    "self_correction": "self-correction",
    "think_tag": "think-tag use",
}


def _bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> tuple[float, float, float]:
    """Return (mean, ci_lower, ci_upper) — percentile bootstrap 95% CI.

    ``NaN`` mean/CI when ``values`` is empty (e.g. ``reasoning_token_len`` for a
    hosted model that returns no token ids)."""
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if values.size == 1:
        return mean, mean, mean
    draws = rng.choice(values, size=(n_boot, values.size), replace=True)
    boot_means = draws.mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def compute_descriptives(features: pd.DataFrame) -> pd.DataFrame:
    """Per (model_id, cot_condition, feature): n, mean, bootstrap 95% CI.

    Booleans are coerced to float (0/1) so their mean is a rate. The bootstrap
    uses a single seeded generator (``RANDOM_SEED``) for reproducibility."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict] = []
    grouped = features.groupby(["model_id", "cot_condition"], sort=True)
    for (model_id, cot_condition), sub in grouped:
        for feature in FEATURE_COLS:
            values = pd.to_numeric(sub[feature], errors="coerce").to_numpy(dtype=float)
            mean, lo, hi = _bootstrap_ci(values, rng)
            rows.append(
                {
                    "model_id": model_id,
                    "cot_condition": cot_condition,
                    "feature": feature,
                    "n": int(np.sum(~np.isnan(values))),
                    "mean": mean,
                    "ci_lower": lo,
                    "ci_upper": hi,
                }
            )
    out = pd.DataFrame(rows)
    meta_cols = ["model_id", "family", "n_params_b", "is_instruct"]
    meta = attach_model_metadata(
        out[["model_id"]].drop_duplicates(), warn=False
    )[meta_cols]
    return out.merge(meta, on="model_id", how="left")


def _ordered_models(descriptives: pd.DataFrame) -> list[str]:
    """Models ordered by (family, n_params_b, model_id) for stable row order."""
    order = (
        descriptives[["model_id", "family", "n_params_b"]]
        .drop_duplicates()
        .sort_values(["family", "n_params_b", "model_id"], na_position="last")
    )
    return order["model_id"].tolist()


def _draw_fingerprint(descriptives: pd.DataFrame, output_base: Path) -> None:
    """Heatmap of z-scored per-model feature means on the CoT slice."""
    set_default_style()
    cot = descriptives[descriptives["cot_condition"] == HEADLINE_COT]
    matrix = cot.pivot(index="model_id", columns="feature", values="mean")
    matrix = matrix.reindex(index=_ordered_models(cot), columns=FEATURE_COLS)
    # z-score each feature column across models (std 0 → 0, not NaN).
    z = matrix.apply(
        lambda col: (col - col.mean()) / col.std(ddof=0)
        if col.std(ddof=0) > 0
        else col * 0.0
    )
    fig, ax = plt.subplots(figsize=(1.0 * len(FEATURE_COLS) + 2.5, 0.32 * len(matrix) + 2))
    sns.heatmap(
        z,
        ax=ax,
        cmap="vlag",
        center=0.0,
        cbar_kws={"label": "z-score across models"},
        xticklabels=[FEATURE_LABELS[c] for c in FEATURE_COLS],
        yticklabels=[m.split("/")[-1] for m in matrix.index],
        linewidths=0.3,
        linecolor="white",
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Reasoning-structure fingerprint (CoT slice; z-scored across models)\n"
        "rows ordered by family then size",
        fontsize=10,
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_size_scaling(descriptives: pd.DataFrame, output_base: Path) -> None:
    """Per-feature per-model mean vs log parameter count, coloured by family."""
    set_default_style()
    cot = descriptives[
        (descriptives["cot_condition"] == HEADLINE_COT)
        & descriptives["n_params_b"].notna()
    ].copy()
    if cot.empty:
        return
    cot["log_n_params"] = np.log(cot["n_params_b"].astype(float))
    families = sorted(cot["family"].dropna().unique())
    palette = dict(zip(families, sns.color_palette("tab10", len(families))))

    n_feat = len(FEATURE_COLS)
    n_cols = 3
    n_rows = int(np.ceil(n_feat / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 2.8 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, feature in zip(axes, FEATURE_COLS):
        sub = cot[cot["feature"] == feature]
        for family in families:
            fam = sub[sub["family"] == family]
            ax.scatter(
                fam["log_n_params"],
                fam["mean"],
                color=palette[family],
                s=28,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.3,
                label=family,
            )
        ax.set_title(FEATURE_LABELS[feature], fontsize=9)
        ax.set_xlabel("log params (B)")
    for ax in axes[n_feat:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(families), fontsize=8)
    fig.suptitle(
        "Reasoning features vs model size (CoT slice; hosted models omitted)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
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
    parser.add_argument("--fingerprint-base", type=Path, default=DEFAULT_FINGERPRINT)
    parser.add_argument("--scaling-base", type=Path, default=DEFAULT_SCALING)
    args = parser.parse_args()

    if not args.input.exists():
        print(
            f"No reasoning features at {args.input}. Run "
            "`python -m src.16_extract_reasoning_features` first."
        )
        return

    features = pd.read_csv(args.input)
    if features.empty:
        print(f"No rows in {args.input}; nothing to describe.")
        return

    descriptives = compute_descriptives(features)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    descriptives.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(descriptives)} descriptive rows to {_display(args.output_table)}")

    if (descriptives["cot_condition"] == HEADLINE_COT).any():
        _draw_fingerprint(descriptives, args.fingerprint_base)
        _draw_size_scaling(descriptives, args.scaling_base)
        print(f"Wrote {_display(args.fingerprint_base)}.png/.pdf")
        print(f"Wrote {_display(args.scaling_base)}.png/.pdf")
    else:
        print("No CoT-condition rows; figures skipped.")


if __name__ == "__main__":
    main()
