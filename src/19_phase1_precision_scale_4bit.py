"""
src/19_phase1_precision_scale_4bit.py

Phase 1 — 70B-class SCALE point via 4-bit, with PRECISION controls.

Pre-registered in ``docs/methodology_decisions.md`` (2026-06-24 entry
"70B-class scale point via 4-bit quantization + precision controls").

A 70B-class model only fits 2×L40S in NF4 4-bit, which perturbs logprobs, so a
lone 70B-4bit point confounds *scale* with *precision*. This script breaks that
confound by comparing two contrasts on the locking-property signal (the
Hamami & Amalric Exp 2-D analog: accuracy gap between the 10 locking and the 8
non-locking circle-conclusion invalid items, ``locking_diff = acc_locking −
acc_nonlocking``; plus overall accuracy on that subset):

1. **Precision** — bf16 vs 4-bit at an anchor size we hold in both
   (Qwen2.5-32B; Llama-3.1-8B). Isolates the quantization effect.
2. **Scale at constant precision** — anchor-4bit vs 70B-class-4bit within
   family (Qwen 32B→72B; Llama 8B→70B). The interpretable scale step.

Per the pre-registration's interpretation guardrail: a 70B result is read only
against its 4-bit anchor (contrast 2), never directly against the bf16 panel
headline; the precision delta (contrast 1) is reported beside it.

Inputs
------
    data/processed/phase1_responses.csv        (bf16 panel, from src/03)
    data/processed/phase1_responses_4bit.csv   (4-bit bucket, from
        `src/03 --results-raw results/raw-4bit`)

Outputs
-------
    results/tables/table20_phase1_precision_scale.csv
    results/figures/fig21_phase1_precision_scale.{png,pdf}

Usage
-----
    python -m src.19_phase1_precision_scale_4bit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES, RESULTS, ROOT
from src.plotting import REGIME_COLORS, REGIME_LABELS, set_default_style

CIRCLE_FAMILY = "circle_conclusion"
REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
PRIMARY_METRIC = "locking_diff"

DEFAULT_BF16 = DATA_PROCESSED / "phase1_responses.csv"
DEFAULT_4BIT = DATA_PROCESSED / "phase1_responses_4bit.csv"
DEFAULT_TABLE = RESULTS / "tables" / "table20_phase1_precision_scale.csv"
DEFAULT_FIG = FIGURES / "fig21_phase1_precision_scale"

# Anchors held in bf16 under results/raw/ (the precision-control sizes).
PRECISION_ANCHORS = (
    "Qwen/Qwen2.5-32B",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
)

# Within-family (anchor_4bit -> 70B-class_4bit) scale pairs.
# (anchor_model_id, scaled_model_id, family, is_instruct)
SCALE_PAIRS = (
    ("Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-72B-Instruct", "qwen", True),
    ("Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-72B", "qwen", False),
    ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-70B-Instruct", "llama", True),
    ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-70B", "llama", False),
)

_METRIC_COLS = ["accuracy", "acc_locking", "acc_nonlocking", "locking_diff"]


def per_model_metrics(responses: pd.DataFrame, precision: str) -> pd.DataFrame:
    """
    Per ``(model_id, regime)`` locking metrics on circle-conclusion invalid
    items, tagged with a ``precision`` label.

    Parameters
    ----------
    responses : pd.DataFrame
        A Phase-1 responses table (bf16 or 4-bit) from ``src/03``. Must carry
        ``model_id, regime, inference_family, validity, is_locking,
        predicted_index, correct_answer_index``.
    precision : str
        ``"bf16"`` or ``"4bit"`` — recorded in the output so the same
        ``model_id`` from the two buckets stays distinguishable.

    Returns
    -------
    pd.DataFrame
        Columns ``model_id, regime, precision, n_items, accuracy,
        acc_locking, acc_nonlocking, locking_diff``. ``locking_diff`` is NaN
        when a model lacks a parsed prediction in either item group.
    """
    cols = ["model_id", "regime", "precision", "n_items", *_METRIC_COLS]
    required = {
        "model_id",
        "regime",
        "inference_family",
        "validity",
        "is_locking",
        "predicted_index",
        "correct_answer_index",
    }
    if responses.empty or not required.issubset(responses.columns):
        return pd.DataFrame(columns=cols)

    df = responses.copy()
    df["predicted_index"] = pd.to_numeric(df["predicted_index"], errors="coerce")
    df = df[
        (df["inference_family"] == CIRCLE_FAMILY)
        & (df["validity"] == "invalid")
        & df["predicted_index"].notna()
    ].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["correct"] = (
        df["predicted_index"].astype(int)
        == pd.to_numeric(df["correct_answer_index"], errors="coerce").astype("Int64")
    ).astype(float)
    df["locking"] = (df["is_locking"].astype(str) == "True").astype(int)

    rows: list[dict] = []
    for (model_id, regime), sub in df.groupby(["model_id", "regime"], sort=True):
        lock = sub.loc[sub["locking"] == 1, "correct"]
        nonlock = sub.loc[sub["locking"] == 0, "correct"]
        acc_lock = float(lock.mean()) if not lock.empty else float("nan")
        acc_nonlock = float(nonlock.mean()) if not nonlock.empty else float("nan")
        rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "precision": precision,
                "n_items": int(len(sub)),
                "accuracy": float(sub["correct"].mean()),
                "acc_locking": acc_lock,
                "acc_nonlocking": acc_nonlock,
                "locking_diff": acc_lock - acc_nonlock,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _lookup(metrics: pd.DataFrame, model_id: str, regime: str, precision: str) -> dict | None:
    """The single metric row for a (model, regime, precision), or None."""
    hit = metrics[
        (metrics["model_id"] == model_id)
        & (metrics["regime"] == regime)
        & (metrics["precision"] == precision)
    ]
    return hit.iloc[0].to_dict() if not hit.empty else None


def build_precision_contrasts(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    bf16 → 4-bit deltas at each anchor model × regime (the quantization effect).
    Skips an anchor/regime cell when either precision is missing.
    """
    rows: list[dict] = []
    for model_id in PRECISION_ANCHORS:
        for regime in REGIME_ORDER:
            a = _lookup(metrics, model_id, regime, "bf16")
            b = _lookup(metrics, model_id, regime, "4bit")
            if a is None or b is None:
                continue
            row = {
                "contrast": "precision_bf16_to_4bit",
                "family": "qwen" if "Qwen" in model_id else "llama",
                "is_instruct": model_id.endswith(("Instruct", "instruct", "-it")),
                "regime": regime,
                "model_reference": model_id + " (bf16)",
                "model_target": model_id + " (4bit)",
            }
            for m in _METRIC_COLS:
                row[f"{m}_reference"] = a[m]
                row[f"{m}_target"] = b[m]
                row[f"{m}_delta"] = b[m] - a[m]
            rows.append(row)
    return pd.DataFrame(rows)


def build_scale_contrasts(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    anchor-4bit → 70B-class-4bit deltas within family × regime (the scale
    effect at constant precision). Skips a pair/regime cell when either model
    is missing from the 4-bit bucket.
    """
    rows: list[dict] = []
    for anchor, scaled, family, is_instruct in SCALE_PAIRS:
        for regime in REGIME_ORDER:
            a = _lookup(metrics, anchor, regime, "4bit")
            b = _lookup(metrics, scaled, regime, "4bit")
            if a is None or b is None:
                continue
            row = {
                "contrast": "scale_4bit_anchor_to_70b",
                "family": family,
                "is_instruct": is_instruct,
                "regime": regime,
                "model_reference": anchor + " (4bit)",
                "model_target": scaled + " (4bit)",
            }
            for m in _METRIC_COLS:
                row[f"{m}_reference"] = a[m]
                row[f"{m}_target"] = b[m]
                row[f"{m}_delta"] = b[m] - a[m]
            rows.append(row)
    return pd.DataFrame(rows)


def build_trajectory(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Long ``(family, is_instruct, regime, stage, value)`` frame for the figure:
    the primary metric at three stages — anchor bf16, anchor 4bit, scaled 4bit —
    so the precision step and the scale step are visible in sequence.
    """
    stages = []
    for anchor, scaled, family, is_instruct in SCALE_PAIRS:
        plan = [
            ("anchor_bf16", anchor, "bf16"),
            ("anchor_4bit", anchor, "4bit"),
            ("scaled_4bit", scaled, "4bit"),
        ]
        for regime in REGIME_ORDER:
            for stage, model_id, precision in plan:
                hit = _lookup(metrics, model_id, regime, precision)
                if hit is None:
                    continue
                stages.append(
                    {
                        "family": family,
                        "is_instruct": is_instruct,
                        "regime": regime,
                        "stage": stage,
                        "model_id": model_id,
                        "value": hit[PRIMARY_METRIC],
                    }
                )
    return pd.DataFrame(stages)


_STAGE_ORDER = ["anchor_bf16", "anchor_4bit", "scaled_4bit"]
_STAGE_LABELS = {
    "anchor_bf16": "anchor\nbf16",
    "anchor_4bit": "anchor\n4bit",
    "scaled_4bit": "70B-class\n4bit",
}


def _draw_figure(trajectory: pd.DataFrame, output_base: Path) -> None:
    """
    One subplot per (family, base/instruct): the primary metric across the
    three stages, one line per regime. The precision step is anchor_bf16 →
    anchor_4bit; the scale step is anchor_4bit → scaled_4bit. No-ops on empty.
    """
    traj = trajectory.dropna(subset=["value"])
    if traj.empty:
        return
    set_default_style()
    groups = (
        traj[["family", "is_instruct"]]
        .drop_duplicates()
        .sort_values(["family", "is_instruct"])
        .itertuples(index=False)
    )
    groups = list(groups)
    fig, axes = plt.subplots(
        1, len(groups), figsize=(3.2 * len(groups) + 1.0, 4.2), squeeze=False, sharey=True
    )
    x_pos = {s: i for i, s in enumerate(_STAGE_ORDER)}
    for ax, grp in zip(axes[0], groups):
        sub = traj[(traj["family"] == grp.family) & (traj["is_instruct"] == grp.is_instruct)]
        for regime in REGIME_ORDER:
            rsub = sub[sub["regime"] == regime].copy()
            if rsub.empty:
                continue
            rsub["x"] = rsub["stage"].map(x_pos)
            rsub = rsub.sort_values("x")
            ax.plot(
                rsub["x"],
                rsub["value"],
                "o-",
                color=REGIME_COLORS.get(regime, "#333333"),
                label=REGIME_LABELS.get(regime, regime),
            )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.axvline(0.5, color="#cccccc", linewidth=0.8)  # precision | scale divider
        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels([_STAGE_LABELS[s] for s in _STAGE_ORDER], fontsize=8)
        suffix = "instruct" if grp.is_instruct else "base"
        ax.set_title(f"{grp.family} ({suffix})", fontsize=10)
    axes[0][0].set_ylabel(
        "locking accuracy gap\n(acc_locking − acc_nonlocking)"
    )
    axes[0][-1].legend(title="Regime", fontsize=8)
    fig.suptitle(
        "Phase 1: precision step (bf16→4bit) then scale step (anchor→70B), 4-bit",
        fontsize=11,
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
    parser.add_argument("--bf16", type=Path, default=DEFAULT_BF16)
    parser.add_argument("--four-bit", type=Path, default=DEFAULT_4BIT)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if not args.four_bit.exists():
        print(
            f"No 4-bit responses table at {_display(args.four_bit)}. Run the "
            "4-bit sbatch, then `python -m src.03_compute_phase1_responses "
            "--results-raw results/raw-4bit --output "
            "data/processed/phase1_responses_4bit.csv`."
        )
        return
    if not args.bf16.exists():
        print(f"No bf16 responses table at {_display(args.bf16)}.")
        return

    bf16 = pd.read_csv(args.bf16, encoding="utf-8")
    four = pd.read_csv(args.four_bit, encoding="utf-8")
    metrics = pd.concat(
        [per_model_metrics(bf16, "bf16"), per_model_metrics(four, "4bit")],
        ignore_index=True,
    )
    if metrics.empty:
        print("No circle-conclusion invalid predictions in either table.")
        return

    precision = build_precision_contrasts(metrics)
    scale = build_scale_contrasts(metrics)
    table = pd.concat([precision, scale], ignore_index=True)

    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8")
    print(
        f"Wrote {len(table)} contrast row(s) "
        f"({len(precision)} precision, {len(scale)} scale) to "
        f"{_display(args.output_table)}"
    )

    trajectory = build_trajectory(metrics)
    _draw_figure(trajectory, args.output_fig_base)
    if not trajectory.dropna(subset=["value"]).empty:
        print(
            f"Wrote {_display(args.output_fig_base)}.png and "
            f"{_display(args.output_fig_base)}.pdf"
        )

    if not table.empty:
        print(f"\nContrasts on the primary metric ({PRIMARY_METRIC}):")
        cols = [
            "contrast",
            "family",
            "is_instruct",
            "regime",
            f"{PRIMARY_METRIC}_reference",
            f"{PRIMARY_METRIC}_target",
            f"{PRIMARY_METRIC}_delta",
        ]
        print(table[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
