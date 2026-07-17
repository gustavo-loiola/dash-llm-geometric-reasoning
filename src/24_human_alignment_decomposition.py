"""
src/24_human_alignment_decomposition.py

Decompose "human-likeness" into three *separately reported* components, per the
2026-07-07 methodology entry (sub-decision a). The supervisors' question "which
models are more human-like (same directions and similar percentages)?" bundles
distinct things that this script keeps apart:

- **direction** — which items are hard: Spearman ρ (and Pearson r with a
  Fisher-z CI) between the LLM's per-item accuracy and the *paper-anchored*
  human per-item accuracy on the same items.
- **level** — "similar percentages": how close the LLM *rate* is to the human
  *rate*. On the locking set the human target is the ~25 % invalid accuracy
  (Hamami & Amalric 2024, Exp 2), so matching it means *sharing the bias*, not
  scoring high. Reported as the calibration line (LLM ~ human OLS slope /
  intercept), the RMSE to the identity line, and the mean signed gap.
- **signature** — does the specific locking bias appear at all: the locked-config
  commitment rate on circle-conclusion locking-invalid items.

A model can lead on one component and lag another (e.g. high direction, poor
level), which is exactly why they must not be collapsed to a single "alignment"
number. The human side is ``human_per_item_rates.csv``, validation-gated against
the published H&A numbers by ``src/09``.

**Family separation is enforced**: circle-conclusion (5-option) and
point-conclusion (4-option) items never share a correlation cell. This is
stricter than ``table05`` (``src/10``), which pools families within an
experiment; ``table25`` is the family-separated companion.

Usage
-----
    python -m src.24_human_alignment_decomposition

Inputs
------
    data/processed/phase1_responses_tok1024.csv   (or *_labeled.csv if present)
    data/processed/human_per_item_rates.csv       (from src/09)

Outputs
-------
    results/tables/table25_human_alignment.csv
        One row per (model_id, regime, cot_condition, experiment,
        inference_family): direction (spearman/pearson + CI), level
        (calibration slope/intercept, rmse_to_human, mean_signed_gap,
        llm/human means), the per-(model,regime,cot) locking-commitment
        signature, and model metadata (family, n_params_b, is_instruct).
    results/figures/fig24_alignment_components.{png,pdf}
        The three components vs log parameter count on the headline locking
        cell (verbalized_fc, no_cot, Exp 2, circle-conclusion), coloured by
        model family.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.model_metadata import attach_model_metadata
from src.plotting import set_default_style
from src.utils import responses_table_path

DEFAULT_RESPONSES = responses_table_path()  # human-labeled overlay if present
DEFAULT_HUMAN_RATES = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table25_human_alignment.csv"
DEFAULT_FIG = FIGURES / "fig24_alignment_components"
DEFAULT_DECONFOUND = DATA_PROCESSED / "table25b_locking_deconfound.csv"

MIN_ITEMS_FOR_CORRELATION = 4
Z_975 = 1.959963984540054

# Headline cell for the figure: the Exp 2 circle-conclusion set (all items, valid
# + invalid — the alignment metrics span the whole family, *not* only the locking
# subset) under the instruct-headline regime. table25 carries every cell; the
# figure shows one. The locking-*specific* level gap lives in the deconfounded
# output (compute_locking_deconfound → table25b).
HEADLINE_REGIME = "verbalized_fc"
HEADLINE_COT = "no_cot"
HEADLINE_EXP = 2
HEADLINE_FAMILY = "circle_conclusion"


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Map a ``correct_bool``/``is_locking`` column (bool or ``"True"``/``"False"``
    strings, blanks for missing) to nullable 0/1."""
    if series.dtype == object:
        return series.astype(str).str.lower().map({"true": 1, "false": 0})
    return pd.to_numeric(series, errors="coerce")


def llm_per_item_accuracy(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model_id, regime, cot_condition, inference_family, problem_number)
    binary accuracy. Mirrors ``src/10._llm_per_item_accuracy`` but keeps
    ``inference_family`` so cells can be family-separated."""
    df = responses.copy()
    df = df[df["predicted_index"].astype(str) != ""]
    df = df.dropna(subset=["predicted_index"])
    if "cot_condition" not in df.columns:
        df["cot_condition"] = "no_cot"
    accuracy = _coerce_bool_series(df["correct_bool"])
    df = df.assign(accuracy=accuracy).dropna(subset=["accuracy"])
    df["accuracy"] = df["accuracy"].astype(int)
    return df[
        [
            "model_id",
            "regime",
            "cot_condition",
            "inference_family",
            "problem_number",
            "accuracy",
        ]
    ].copy()


def _pearson_fisher_ci(r: float, n: int) -> tuple[float, float]:
    """95 % CI on Pearson r via the Fisher z-transform (mirrors src/10)."""
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return math.tanh(z - Z_975 * se), math.tanh(z + Z_975 * se)


def _cell_metrics(llm_vec: np.ndarray, human_vec: np.ndarray) -> dict:
    """Direction + level metrics for one aligned (llm, human) item vector pair."""
    n_items = len(llm_vec)
    llm_mean = float(llm_vec.mean())
    human_mean = float(human_vec.mean())
    rmse_to_human = float(np.sqrt(np.mean((llm_vec - human_vec) ** 2)))
    mean_signed_gap = float(np.mean(llm_vec - human_vec))  # +ve: LLM beats humans
    out = {
        "n_items": n_items,
        "llm_mean_accuracy": llm_mean,
        "human_mean_accuracy": human_mean,
        "rmse_to_human": rmse_to_human,
        "mean_signed_gap": mean_signed_gap,
    }
    degenerate = np.std(llm_vec) == 0 or np.std(human_vec) == 0
    if degenerate:
        out.update(
            spearman_rho=float("nan"),
            spearman_p=float("nan"),
            pearson_r=float("nan"),
            pearson_p=float("nan"),
            pearson_ci_lower=float("nan"),
            pearson_ci_upper=float("nan"),
            calib_slope=float("nan"),
            calib_intercept=float("nan"),
            note="constant accuracy on one side; direction/calibration undefined",
        )
        return out
    p_r = pearsonr(llm_vec, human_vec)
    s_r = spearmanr(llm_vec, human_vec)
    ci_lo, ci_hi = _pearson_fisher_ci(float(p_r.statistic), n_items)
    slope, intercept = np.polyfit(human_vec, llm_vec, 1)
    out.update(
        spearman_rho=float(s_r.statistic),
        spearman_p=float(s_r.pvalue),
        pearson_r=float(p_r.statistic),
        pearson_p=float(p_r.pvalue),
        pearson_ci_lower=float(ci_lo),
        pearson_ci_upper=float(ci_hi),
        calib_slope=float(slope),
        calib_intercept=float(intercept),
        note="",
    )
    return out


def locking_commitment_signature(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model_id, regime, cot_condition): the locked-config commitment rate on
    circle-conclusion locking-invalid items — the bias *signature*. Mirrors the
    outcome in ``src/18.build_bias_link_data`` / ``table02``."""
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
    df["commit"] = (
        df["predicted_index"].astype(int) == df["locked_config_index"].astype(int)
    ).astype(int)
    rate = (
        df.groupby(["model_id", "regime", "cot_condition"])["commit"]
        .mean()
        .reset_index(name="locking_commitment_rate")
    )
    return rate


def compute_alignment(
    responses: pd.DataFrame, human_rates: pd.DataFrame
) -> pd.DataFrame:
    """Family-separated direction + level per
    (model_id, regime, cot_condition, experiment, inference_family), with the
    per-(model,regime,cot) locking-commitment signature attached."""
    llm_per_item = llm_per_item_accuracy(responses)
    if llm_per_item.empty or human_rates.empty:
        return pd.DataFrame()

    human = human_rates[human_rates["problem_number"].astype(str) != ""].copy()
    experiments = sorted(human["experiment"].unique())
    families = sorted(human["inference_family"].dropna().unique())
    cells = (
        llm_per_item[["model_id", "regime", "cot_condition"]]
        .drop_duplicates()
        .sort_values(["model_id", "regime", "cot_condition"])
    )

    rows: list[dict] = []
    for _, (model_id, regime, cot_condition) in cells.iterrows():
        base = llm_per_item[
            (llm_per_item["model_id"] == model_id)
            & (llm_per_item["regime"] == regime)
            & (llm_per_item["cot_condition"] == cot_condition)
        ]
        for exp in experiments:
            for fam in families:
                human_sub = human[
                    (human["experiment"] == exp)
                    & (human["inference_family"] == fam)
                ].set_index("problem_number")["accuracy"]
                llm_sub = base[base["inference_family"] == fam].set_index(
                    "problem_number"
                )["accuracy"]
                common = llm_sub.index.intersection(human_sub.index)
                if len(common) < MIN_ITEMS_FOR_CORRELATION:
                    continue
                metrics = _cell_metrics(
                    llm_sub.loc[common].astype(float).to_numpy(),
                    human_sub.loc[common].astype(float).to_numpy(),
                )
                rows.append(
                    {
                        "model_id": model_id,
                        "regime": regime,
                        "cot_condition": cot_condition,
                        "experiment": int(exp),
                        "inference_family": fam,
                        **metrics,
                    }
                )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    signature = locking_commitment_signature(responses)
    table = table.merge(signature, on=["model_id", "regime", "cot_condition"], how="left")
    meta = attach_model_metadata(
        table[["model_id"]].drop_duplicates(), warn=False
    )[["model_id", "family", "n_params_b", "is_instruct"]]
    return table.merge(meta, on="model_id", how="left")


def _is_locking_truthy(series: pd.Series) -> pd.Series:
    """Robust truthy mask for a human-table ``is_locking`` column (bool ``True``,
    ``"True"``/``"true"`` strings, or ``1``/``1.0``); blanks/NaN → ``False``."""
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def compute_locking_deconfound(
    responses: pd.DataFrame, human_rates: pd.DataFrame
) -> pd.DataFrame:
    """Deconfounded-spine inputs (methodology 2026-07-08, sub-decision i).

    The raw competence↔level correlation (``src/25``) is partly mechanical:
    balanced accuracy and ``mean_signed_gap`` both contain invalid-item accuracy.
    Here we re-measure the two on **disjoint** circle-conclusion item sets, on the
    headline slice (no_cot, Exp 2), so their correlation cannot be a shared-variance
    artifact:

    - ``nonlocking_competence`` — balanced accuracy *outside* the lure:
      ``mean(acc on valid, acc on non-locking-invalid)``. Balanced (not a raw mean)
      to mirror the ``balanced_acc`` competence axis and resist constant-response
      inflation.
    - ``locking_signed_gap`` — ``mean(LLM − human)`` over the circle
      locking-invalid items (``+`` = the model beats the biased human on the lure,
      i.e. *worse* level alignment).

    Returns one row per ``(model_id, regime)``; models missing any of the three
    item groups (valid / non-locking-invalid / locking-invalid) are dropped.
    """
    llm = llm_per_item_accuracy(responses)
    if llm.empty or human_rates.empty:
        return pd.DataFrame()
    llm = llm[
        (llm["inference_family"] == HEADLINE_FAMILY)
        & (llm["cot_condition"] == HEADLINE_COT)
    ]
    human_circle = human_rates[
        (human_rates["experiment"] == HEADLINE_EXP)
        & (human_rates["inference_family"] == HEADLINE_FAMILY)
    ].copy()
    if llm.empty or human_circle.empty:
        return pd.DataFrame()

    human_circle["problem_number"] = human_circle["problem_number"].astype(str)
    is_invalid = human_circle["validity"].astype(str).str.lower() == "invalid"
    is_locking = _is_locking_truthy(human_circle["is_locking"])
    valid_pn = set(human_circle.loc[~is_invalid, "problem_number"])
    nonlocking_invalid_pn = set(
        human_circle.loc[is_invalid & ~is_locking, "problem_number"]
    )
    locking_pn = set(human_circle.loc[is_invalid & is_locking, "problem_number"])
    human_acc = human_circle.set_index("problem_number")["accuracy"].astype(float)

    rows: list[dict] = []
    llm = llm.assign(problem_number=llm["problem_number"].astype(str))
    for (model_id, regime), sub in llm.groupby(["model_id", "regime"]):
        acc = sub.set_index("problem_number")["accuracy"].astype(float)
        valid_acc = acc[acc.index.isin(valid_pn)]
        nli_acc = acc[acc.index.isin(nonlocking_invalid_pn)]
        lock_acc = acc[acc.index.isin(locking_pn)]
        lock_common = lock_acc.index.intersection(human_acc.index)
        if len(valid_acc) == 0 or len(nli_acc) == 0 or len(lock_common) == 0:
            continue
        rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "nonlocking_competence": float(
                    np.mean([valid_acc.mean(), nli_acc.mean()])
                ),
                "locking_signed_gap": float(
                    (lock_acc.loc[lock_common] - human_acc.loc[lock_common]).mean()
                ),
                "n_clean_items": int(len(valid_acc) + len(nli_acc)),
                "n_locking_items": int(len(lock_common)),
            }
        )
    return pd.DataFrame(rows)


def _draw_components(table: pd.DataFrame, output_base: Path) -> None:
    """The three alignment components vs log params on the headline locking cell."""
    set_default_style()
    cell = table[
        (table["regime"] == HEADLINE_REGIME)
        & (table["cot_condition"] == HEADLINE_COT)
        & (table["experiment"] == HEADLINE_EXP)
        & (table["inference_family"] == HEADLINE_FAMILY)
        & table["n_params_b"].notna()
    ].copy()
    if cell.empty:
        return
    cell["log_n_params"] = np.log(cell["n_params_b"].astype(float))
    families = sorted(cell["family"].dropna().unique())
    palette = dict(
        zip(families, plt.cm.tab10(np.linspace(0, 1, max(len(families), 1))))
    )
    panels = [
        ("spearman_rho", "Direction (Spearman ρ)"),
        ("rmse_to_human", "Level (RMSE to human rate)"),
        ("locking_commitment_rate", "Signature (locking commitment)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (col, title) in zip(axes, panels):
        for fam in families:
            sub = cell[cell["family"] == fam]
            ax.scatter(
                sub["log_n_params"],
                sub[col],
                color=palette[fam],
                s=32,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.3,
                label=fam,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("log params (B)")
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(families), fontsize=8)
    fig.suptitle(
        "Human-alignment components (verbalized_fc, Exp 2 circle-conclusion "
        "set)\ndirection ≠ level ≠ signature — reported separately",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument("--human-rates", type=Path, default=DEFAULT_HUMAN_RATES)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if not args.responses.exists():
        print(f"LLM responses not found at {args.responses}; nothing to do.")
        return
    if not args.human_rates.exists():
        print(
            f"Human rates not found at {args.human_rates}. Run "
            "`python -m src.09_compute_human_rates` first."
        )
        return

    responses = pd.read_csv(args.responses, keep_default_na=False)
    human_rates = pd.read_csv(args.human_rates)

    table = compute_alignment(responses, human_rates)
    if table.empty:
        print("No (model, regime, cot, experiment, family) cells with enough overlap.")
        return

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Wrote {len(table)} alignment rows to {_display(args.output_table)}")

    _draw_components(table, args.output_fig_base)
    print(f"Wrote {_display(args.output_fig_base)}.png/.pdf")

    deconfound = compute_locking_deconfound(responses, human_rates)
    DEFAULT_DECONFOUND.parent.mkdir(parents=True, exist_ok=True)
    deconfound.to_csv(DEFAULT_DECONFOUND, index=False, encoding="utf-8")
    print(
        f"Wrote {len(deconfound)} deconfounded-spine rows "
        f"(non-locking competence vs locking-only gap) to {_display(DEFAULT_DECONFOUND)}"
    )

    headline = table[
        (table["regime"] == HEADLINE_REGIME)
        & (table["cot_condition"] == HEADLINE_COT)
        & (table["experiment"] == HEADLINE_EXP)
        & (table["inference_family"] == HEADLINE_FAMILY)
    ]
    if not headline.empty:
        print("\nHeadline locking cell (verbalized_fc, Exp 2, circle-conclusion):")
        print(
            headline[
                [
                    "model_id",
                    "n_items",
                    "spearman_rho",
                    "rmse_to_human",
                    "mean_signed_gap",
                    "locking_commitment_rate",
                ]
            ].to_string(index=False, float_format="%.3f")
        )


if __name__ == "__main__":
    main()
