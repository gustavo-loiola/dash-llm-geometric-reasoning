"""
src/23_phase1_choice_behavior.py

Option-choice behavior per scoring regime: does a regime *discriminate*
geometric validity, or is its accuracy an artifact of a constant response?

Motivation
----------
``raw_logprob`` attains ~98 % accuracy on invalid items while scoring
~2 % on valid items. That is the signature of a constant "no valid
conclusion" (reject-option) strategy that only *looks* accurate because
the item pool is invalid-heavy (60 invalid / 18 valid per model). The
reject option is the last choice in each family (circle idx 4 of 5,
point idx 3 of 4 — the invalid-correct "no valid conclusion" answer);
picking it on every item yields perfect invalid accuracy, zero valid
accuracy, and **balanced accuracy = 0.50** regardless of reasoning. This
script quantifies that behavior for all three regimes so raw accuracy is
never read without the response-bias context.

Per ``(model_id, regime, cot_condition, inference_family)`` it reports:

- ``answer_rate`` (share of the family's items with a parsed prediction);
- ``acc_valid`` / ``acc_invalid`` / ``balanced_acc`` — accuracy among
  answered items on each validity, and their mean. Benchmarks:
  ``1 / n_options`` = random, ``0.50`` = constant-reject, ``> 0.50`` =
  genuine discrimination;
- ``reject_share`` (share of answered predictions on the family's reject
  option) and ``modal_share`` / ``norm_entropy`` (choice concentration —
  a degenerate predictor has entropy near 0);
- ``share_opt0`` .. ``share_opt4`` — the full per-option distribution
  among answered items (``share_opt4`` is NaN for the 4-option
  point-conclusion family);
- ``n_nonreject`` / ``nonreject_chi2`` / ``nonreject_chi2_p`` /
  ``nonreject_modal_position`` / ``nonreject_modal_share`` — the N7 residual
  position control (2026-07-07 methodology entry, sub-decision g): a chi-square
  goodness-of-fit of the **non-reject** predictions against a uniform
  distribution over the non-reject positions. A significant result means a
  residual early/late-option bias beyond the reject preference.

Family separation is enforced (circle_conclusion = 5 options and
point_conclusion = 4 options are never pooled; see
``docs/methodology_decisions.md`` family-separation rule).

Usage
-----
    python -m src.23_phase1_choice_behavior

Inputs
------
    data/processed/phase1_responses_tok1024.csv  (canonical; labeled
    overlay preferred when present, via src.utils.load_responses_table)

Outputs
-------
    results/tables/table24_choice_distribution.csv
    results/figures/fig23_choice_distribution.{png,pdf}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chisquare

from src.config import FIGURES, ROOT, TABLES
from src.plotting import REGIME_LABELS, set_default_style
from src.utils import load_responses_table

DEFAULT_TABLE = TABLES / "table24_choice_distribution.csv"
DEFAULT_FIG = FIGURES / "fig23_choice_distribution"

REGIME_ORDER = ("verbalized_fc", "raw_logprob", "dc_pmi")
VALIDITY_ORDER = ("invalid", "valid")
MAX_OPTIONS = 5  # circle-conclusion; point-conclusion has 4


def _prepare(responses: pd.DataFrame) -> pd.DataFrame:
    """Coerce the CSV round-trip types the diagnostic relies on."""
    df = responses.copy()
    if "cot_condition" not in df.columns:
        df["cot_condition"] = "no_cot"
    df["pred"] = pd.to_numeric(df["predicted_index"], errors="coerce")
    df["is_correct"] = (
        df["correct_bool"].astype(str).str.lower().map({"true": 1.0, "false": 0.0})
    )
    df["n_options"] = df["n_conclusions"].astype(int)
    return df


def reject_index_by_family(df: pd.DataFrame) -> dict[str, int]:
    """
    The reject / "no valid conclusion" option index for each family.

    Operationally this is the ``correct_answer_index`` of the family's
    invalid items, which must be a single value (the invalidity-detecting
    answer). The uniqueness is asserted so a stimulus-set change that
    breaks the assumption fails loudly rather than silently mislabeling
    the reject option.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared responses table.

    Returns
    -------
    dict[str, int]
        ``{inference_family: reject_option_index}``.
    """
    reject: dict[str, int] = {}
    invalid = df[df["validity"] == "invalid"]
    for family, sub in invalid.groupby("inference_family"):
        indices = sorted(sub["correct_answer_index"].astype(int).unique())
        assert len(indices) == 1, (
            f"{family}: invalid-correct index is not unique ({indices}); the "
            "reject option is ambiguous."
        )
        reject[str(family)] = int(indices[0])
    return reject


def _accuracy(answered: pd.DataFrame, validity: str) -> float:
    sub = answered[answered["validity"] == validity]
    return float(sub["is_correct"].mean()) if len(sub) else float("nan")


def _position_bias(answered: pd.DataFrame, reject_idx: int, n_options: int) -> dict:
    """N7 residual position control (docs/methodology_decisions.md 2026-07-07,
    sub-decision g). The reject option sits at a fixed index, so reject ≡ position
    by construction; this tests whether the **non-reject** options carry a
    residual early/late-option bias beyond the reject preference.

    To isolate *position* from correctness and from the locking lure, the pool is
    restricted to **invalid, non-locking** items: there the correct answer is the
    reject option and there is no locked-config temptation, so every non-reject
    prediction is a position-revealing error. A chi-square goodness-of-fit of
    those errors against a uniform distribution over the ``n_options − 1``
    non-reject positions; significance = genuine positional bias. NaN when too
    few such predictions to test."""
    positions = [k for k in range(n_options) if k != reject_idx]
    pool = answered[
        (answered["validity"] == "invalid")
        & (answered["is_locking"].astype(str).str.lower() != "true")
    ]
    nonreject = pool[pool["pred"] != reject_idx]
    n = len(nonreject)
    out = {
        "n_nonreject": n,
        "nonreject_chi2": float("nan"),
        "nonreject_chi2_p": float("nan"),
        "nonreject_modal_position": float("nan"),
        "nonreject_modal_share": float("nan"),
    }
    if n < 5 or len(positions) < 2:
        return out
    counts = np.array([(nonreject["pred"] == k).sum() for k in positions], dtype=float)
    result = chisquare(counts)  # f_exp=None → uniform expectation
    modal = int(np.argmax(counts))
    out.update(
        nonreject_chi2=float(result.statistic),
        nonreject_chi2_p=float(result.pvalue),
        nonreject_modal_position=int(positions[modal]),
        nonreject_modal_share=float(counts[modal] / n),
    )
    return out


def cell_metrics(cell: pd.DataFrame, reject_idx: int, n_options: int) -> dict:
    """
    Choice-behavior metrics for one (model, regime, cot, family) slice.

    Parameters
    ----------
    cell : pd.DataFrame
        Prepared rows for a single family within one model/regime/cot cell.
    reject_idx : int
        The family's reject-option index.
    n_options : int
        Number of answer options for the family (5 circle, 4 point).

    Returns
    -------
    dict
        Metrics plus ``share_opt0`` .. ``share_opt{MAX_OPTIONS-1}``.
    """
    answered = cell.dropna(subset=["pred"])
    n_items = len(cell)
    n_answered = len(answered)
    shares = {
        f"share_opt{k}": (
            float((answered["pred"] == k).mean()) if n_answered else float("nan")
        )
        for k in range(MAX_OPTIONS)
    }
    for k in range(n_options, MAX_OPTIONS):
        shares[f"share_opt{k}"] = float("nan")  # option absent for this family
    present = np.array([shares[f"share_opt{k}"] for k in range(n_options)])
    nonzero = present[present > 0]
    entropy = (
        float(-(nonzero * np.log(nonzero)).sum() / np.log(n_options))
        if n_options > 1 and len(nonzero) > 1
        else 0.0
    )
    acc_valid = _accuracy(answered, "valid")
    acc_invalid = _accuracy(answered, "invalid")
    finite_acc = [a for a in (acc_valid, acc_invalid) if np.isfinite(a)]
    balanced_acc = float(np.mean(finite_acc)) if finite_acc else float("nan")
    return {
        "n_options": n_options,
        "n_items": n_items,
        "n_valid": int((cell["validity"] == "valid").sum()),
        "n_invalid": int((cell["validity"] == "invalid").sum()),
        "reject_option_index": reject_idx,
        "answer_rate": n_answered / n_items if n_items else float("nan"),
        "acc_valid": acc_valid,
        "acc_invalid": acc_invalid,
        "balanced_acc": balanced_acc,
        "random_baseline": 1.0 / n_options,
        "reject_share": (
            float((answered["pred"] == reject_idx).mean())
            if n_answered
            else float("nan")
        ),
        "modal_share": float(present.max()) if n_answered else float("nan"),
        "norm_entropy": entropy,
        **shares,
        **_position_bias(answered, reject_idx, n_options),
    }


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (model_id, regime, cot_condition, inference_family).

    Parameters
    ----------
    df : pd.DataFrame
        Prepared responses table.

    Returns
    -------
    pd.DataFrame
        The choice-behavior table (family-separated).
    """
    reject_by_family = reject_index_by_family(df)
    keys = ["model_id", "regime", "cot_condition", "inference_family"]
    rows: list[dict] = []
    for (model_id, regime, cot, family), cell in df.groupby(keys):
        n_options = int(cell["n_options"].max())
        row = {
            "model_id": model_id,
            "regime": regime,
            "cot_condition": cot,
            "inference_family": family,
        }
        row.update(cell_metrics(cell, reject_by_family[str(family)], n_options))
        rows.append(row)
    return pd.DataFrame(rows)


def option_distribution(df: pd.DataFrame, cot_condition: str) -> pd.DataFrame:
    """
    Mean-over-models option distribution (of **all** items, so parse
    failures show as an ``unanswered`` remainder) per
    ``(inference_family, validity, regime)``, for one CoT condition.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared responses table.
    cot_condition : str
        ``"no_cot"`` or ``"cot"``.

    Returns
    -------
    pd.DataFrame
        Columns: inference_family, validity, regime, n_options,
        reject_option_index, share_opt0.., unanswered.
    """
    reject_by_family = reject_index_by_family(df)
    sub = df[df["cot_condition"] == cot_condition]
    keys = ["inference_family", "validity", "regime", "model_id"]
    per_model: list[dict] = []
    for (family, validity, regime, _model), cell in sub.groupby(keys):
        n_options = int(cell["n_options"].max())
        rec = {
            "inference_family": family,
            "validity": validity,
            "regime": regime,
            "n_options": n_options,
            "reject_option_index": reject_by_family[str(family)],
            "unanswered": float(cell["pred"].isna().mean()),
        }
        for k in range(MAX_OPTIONS):
            rec[f"share_opt{k}"] = (
                float((cell["pred"] == k).mean()) if k < n_options else float("nan")
            )
        per_model.append(rec)
    frame = pd.DataFrame(per_model)
    agg_cols = ["unanswered"] + [f"share_opt{k}" for k in range(MAX_OPTIONS)]
    grouped = frame.groupby(
        ["inference_family", "validity", "regime", "n_options", "reject_option_index"]
    )[agg_cols].mean()
    return grouped.reset_index()


def _stacked_bar(ax, x: float, rec: pd.Series, colors: list) -> None:
    """Draw one regime's stacked option distribution at position ``x``."""
    n_options = int(rec["n_options"])
    reject_idx = int(rec["reject_option_index"])
    bottom = 0.0
    for k in range(n_options):
        height = rec[f"share_opt{k}"]
        if not np.isfinite(height) or height <= 0:
            continue
        is_reject = k == reject_idx
        ax.bar(
            x,
            height,
            bottom=bottom,
            width=0.8,
            color=colors[k],
            edgecolor="black",
            linewidth=1.4 if is_reject else 0.4,
            hatch="//" if is_reject else None,
        )
        bottom += height


def draw_figure(dist: pd.DataFrame, output_base: Path, cot_condition: str) -> None:
    """Family-separated grid of per-regime stacked option distributions."""
    set_default_style()
    families = [
        f
        for f in ("circle_conclusion", "point_conclusion")
        if f in set(dist["inference_family"])
    ]
    regimes = [r for r in REGIME_ORDER if r in set(dist["regime"])]
    colors = list(plt.cm.viridis(np.linspace(0.15, 0.9, MAX_OPTIONS)))
    fig, axes = plt.subplots(
        len(VALIDITY_ORDER),
        len(families),
        figsize=(3.2 * len(families), 3.0 * len(VALIDITY_ORDER)),
        squeeze=False,
        sharey=True,
    )
    for ri, validity in enumerate(VALIDITY_ORDER):
        for ci, family in enumerate(families):
            ax = axes[ri][ci]
            for xi, regime in enumerate(regimes):
                rec = dist[
                    (dist["inference_family"] == family)
                    & (dist["validity"] == validity)
                    & (dist["regime"] == regime)
                ]
                if not rec.empty:
                    _stacked_bar(ax, xi, rec.iloc[0], colors)
            ax.set_xticks(range(len(regimes)))
            ax.set_xticklabels(
                [REGIME_LABELS[r] for r in regimes], rotation=20, ha="right", fontsize=8
            )
            ax.set_ylim(0, 1)
            if ci == 0:
                ax.set_ylabel(f"{validity} items\nprediction share", fontsize=9)
            if ri == 0:
                ax.set_title(family.replace("_", " "), fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in range(MAX_OPTIONS)]
    labels = [f"option {k}" for k in range(MAX_OPTIONS)]
    reject_handle = plt.Rectangle(
        (0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="//", linewidth=1.4
    )
    fig.legend(
        handles + [reject_handle],
        labels + ["reject option (hatched)"],
        loc="lower center",
        ncol=MAX_OPTIONS + 1,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle(
        f"Option-choice distribution by regime ({cot_condition}); "
        "reject = 'no valid conclusion'",
        y=1.00,
        fontsize=11,
    )
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"))
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)


def _print_panel_summary(table: pd.DataFrame) -> None:
    """Console digest: mean over models per regime (no-CoT, both families)."""
    nc = table[table["cot_condition"] == "no_cot"]
    cols = [
        "answer_rate",
        "acc_valid",
        "acc_invalid",
        "balanced_acc",
        "reject_share",
        "modal_share",
        "norm_entropy",
    ]
    summary = nc.groupby("regime")[cols].mean().round(3)
    print("\nChoice behavior per regime (mean over models x families, no_cot):")
    print(summary.to_string())
    print(
        "\nBenchmarks for balanced_acc: ~0.20-0.25 random, 0.50 constant-reject, "
        ">0.50 genuine discrimination."
    )
    # N7 residual position control: share of cells with a significant non-reject
    # position bias (p < 0.05), per regime — should be low if reject preference
    # is the only response bias.
    testable = nc[nc["nonreject_chi2_p"].notna()]
    if not testable.empty:
        sig = (
            testable.assign(sig=testable["nonreject_chi2_p"] < 0.05)
            .groupby("regime")["sig"]
            .mean()
            .round(3)
        )
        print("\nN7 residual non-reject position bias — share of cells with p<0.05:")
        print(sig.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-table",
        type=Path,
        default=DEFAULT_TABLE,
        help="Where to write table24_choice_distribution.csv.",
    )
    parser.add_argument(
        "--output-fig-base",
        type=Path,
        default=DEFAULT_FIG,
        help="Output stem for the figure (no extension).",
    )
    parser.add_argument(
        "--cot-condition",
        type=str,
        default="no_cot",
        choices=["no_cot", "cot"],
        help="CoT condition to draw in the figure (table covers both).",
    )
    args = parser.parse_args()

    responses = load_responses_table()
    df = _prepare(responses)

    table = build_table(df)
    if table.empty:
        print("No responses to summarize; nothing to do.")
        return
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8")
    try:
        out_disp = args.output_table.relative_to(ROOT)
    except ValueError:
        out_disp = args.output_table
    print(f"Wrote {len(table)} rows to {out_disp}")

    dist = option_distribution(df, args.cot_condition)
    draw_figure(dist, args.output_fig_base, args.cot_condition)
    print(
        f"Wrote {args.output_fig_base.with_suffix('.png')} and .pdf "
        f"({args.cot_condition})"
    )
    _print_panel_summary(table)


if __name__ == "__main__":
    main()
