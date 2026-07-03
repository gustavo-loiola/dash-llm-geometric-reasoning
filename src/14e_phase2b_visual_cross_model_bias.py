"""
src/14e_phase2b_visual_cross_model_bias.py

Phase 2b cross-model bias trend (vision analog of
``15_cross_family_comparison.py``): does the locking diagram bias grow or
shrink as the vision model scales up? For each model we take the
``locked_config_commitment`` rate under each image condition and the
within-model difference ``rate_diff = rate_nonlocked − rate_locked``, then
plot it against model size. Pre-registered in docs/methodology_decisions.md
(2026-06-22 vision-supplementary-analyses entry, analysis 3).

The H&A 2024 prediction is that a non-locked diagram *reduces* the bias, so
a negative ``rate_diff`` is the expected direction; the question here is
whether |rate_diff| trends with scale. The headline regime is ``dc_pmi``
(figure); the table carries all three regimes.

Model size on the x-axis is parsed heuristically from the model id (the
``<n>B`` parameter tag, e.g. ``Qwen2.5-VL-32B`` → 32.0); models whose size
cannot be parsed are placed last, ordered by name. This is a presentation
ordering only — no statistic depends on it.

Inputs
------
    data/processed/exp4_visual_responses.csv      (or *_labeled.csv if present)

Outputs
-------
    results/tables/table12_exp4_visual_cross_model_bias.csv
    results/figures/fig14_exp4_visual_cross_model_bias.{png,pdf}

Usage
-----
    python -m src.14e_phase2b_visual_cross_model_bias
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_COLORS, REGIME_LABELS, set_default_style
from src.utils import load_visual_responses_table, visual_responses_table_path

DEFAULT_TABLE = RESULTS / "tables" / "table12_exp4_visual_cross_model_bias.csv"
DEFAULT_FIG = FIGURES / "fig14_exp4_visual_cross_model_bias"

REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
HEADLINE_REGIME = "dc_pmi"
IMAGE_LOCKED = "locked"
IMAGE_NONLOCKED = "nonlocked"

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b", re.IGNORECASE)


def model_size_b(model_id: str) -> float:
    """Parameter count in billions parsed from the model id, or +inf if
    unparseable (so such models sort last). Presentation ordering only."""
    match = _SIZE_RE.search(model_id.split("/")[-1])
    return float(match.group(1)) if match else float("inf")


def _locked_config_flag(row: pd.Series) -> int | None:
    """1/0 locked-config commitment, or None when inapplicable (mirrors the
    ``14`` paired metric of the same name)."""
    predicted = row["predicted_index"]
    if pd.isna(predicted):
        return None
    if row["validity"] != "invalid" or str(row["is_locking"]) != "True":
        return None
    if pd.isna(row["locked_config_index"]):
        return None
    return int(int(predicted) == int(row["locked_config_index"]))


def compute_cross_model(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model, regime): locked-config commitment rate under each image
    condition and their difference, plus the parsed model size."""
    df = responses.copy()
    for col in ("predicted_index", "locked_config_index"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    rows: list[dict] = []
    for (model_id, regime), sub in df.groupby(["model_id", "regime"], sort=False):
        rates: dict[str, float] = {}
        counts: dict[str, int] = {}
        for cond in (IMAGE_LOCKED, IMAGE_NONLOCKED):
            cond_sub = sub[sub["image_condition"] == cond]
            flags = [
                f for f in (_locked_config_flag(r) for _, r in cond_sub.iterrows())
                if f is not None
            ]
            if flags:
                rates[cond] = sum(flags) / len(flags)
                counts[cond] = len(flags)
        if IMAGE_LOCKED not in rates or IMAGE_NONLOCKED not in rates:
            continue
        rows.append(
            {
                "model_id": model_id,
                "model_size_b": model_size_b(model_id),
                "regime": regime,
                "n_locked": counts[IMAGE_LOCKED],
                "n_nonlocked": counts[IMAGE_NONLOCKED],
                "rate_locked": rates[IMAGE_LOCKED],
                "rate_nonlocked": rates[IMAGE_NONLOCKED],
                "rate_diff": rates[IMAGE_NONLOCKED] - rates[IMAGE_LOCKED],
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["regime", "model_size_b", "model_id"]).reset_index(
            drop=True
        )
    return out


def _draw_figure(trend: pd.DataFrame, output_base: Path) -> None:
    """x = model (ordered by size), y = rate_diff (nonlocked − locked) on
    locked_config_commitment; one line per regime. Dashed line at 0."""
    if trend.empty:
        return
    set_default_style()
    order = (
        trend[["model_id", "model_size_b"]]
        .drop_duplicates()
        .sort_values(["model_size_b", "model_id"])["model_id"]
        .tolist()
    )
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 3, 4.4))
    for regime in REGIME_ORDER:
        sub = trend[trend["regime"] == regime].set_index("model_id")
        if sub.empty:
            continue
        y = [sub.loc[m, "rate_diff"] if m in sub.index else float("nan") for m in order]
        ax.plot(
            x, y, marker="o",
            color=REGIME_COLORS.get(regime, None),
            label=REGIME_LABELS.get(regime, regime),
            linewidth=1.6 if regime == HEADLINE_REGIME else 1.0,
            alpha=1.0 if regime == HEADLINE_REGIME else 0.7,
        )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in order], rotation=30, ha="right")
    ax.set_ylabel("rate_nonlocked − rate_locked\n(locked_config_commitment)")
    ax.set_xlabel("model (ordered by size)")
    ax.legend(title="regime", fontsize=8)
    fig.suptitle("Phase 2b: locking-bias difference vs model scale", y=1.0)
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
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    if args.input is not None:
        responses = pd.read_csv(args.input, encoding="utf-8")
        src_path = args.input
    else:
        responses = load_visual_responses_table()
        src_path = visual_responses_table_path()
    if responses.empty:
        print(f"No vision responses in {_display(src_path)}; nothing to compute.")
        return

    trend = compute_cross_model(responses)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    trend.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"Read {_display(src_path)}")
    print(f"Wrote {len(trend)} rows to {_display(args.output_table)}")

    _draw_figure(trend, args.output_fig_base)
    print(
        f"Wrote {_display(args.output_fig_base)}.png and "
        f"{_display(args.output_fig_base)}.pdf"
    )

    if not trend.empty:
        print("\nlocked_config_commitment rate_diff (nonlocked − locked) by model:")
        print(trend.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
