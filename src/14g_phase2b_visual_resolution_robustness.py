"""
src/14g_phase2b_visual_resolution_robustness.py

Phase 2b RESOLUTION-ROBUSTNESS check: does the panel locked→non-locked
``locked_config_commitment`` effect survive re-rendering the diagrams at
512 px and 1024 px, not just the canonical 768 px?

Pre-registered in ``docs/methodology_decisions.md`` (2026-06-24 entry
"Phase 2b vision re-render robustness"). The headline (DC-PMI) is declared
robust to rendering resolution iff, at BOTH 512 px and 1024 px, the panel
``image_condition`` (nonlocked − locked) mixed-effects coefficient keeps the
**same sign** as at 768 px AND its ~95 % credible interval still **excludes 0**.
All three resolutions are reported regardless of outcome.

This script does not re-fit anything: it reads the per-resolution panel tables
already produced by ``src/14b_phase2b_visual_panel.py`` (same ``table09``
schema), stacks them, applies the decision rule, and writes a summary table +
a coefficient-vs-resolution figure.

Inputs
------
    results/tables/table09_exp4_visual_panel.csv          (768 px, canonical)
    results/tables/table09_exp4_visual_panel_w512.csv     (512 px)
    results/tables/table09_exp4_visual_panel_w1024.csv    (1024 px)

Outputs
-------
    results/tables/table19_visual_resolution_robustness.csv
    results/figures/fig20_visual_resolution_robustness.{png,pdf}

Usage
-----
    python -m src.14g_phase2b_visual_resolution_robustness
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES, RESULTS, ROOT
from src.plotting import REGIME_COLORS, REGIME_LABELS, set_default_style

CANONICAL_WIDTH = 768
HEADLINE_REGIME = "dc_pmi"
REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]

DEFAULT_TABLE = RESULTS / "tables" / "table19_visual_resolution_robustness.csv"
DEFAULT_FIG = FIGURES / "fig20_visual_resolution_robustness"

# (resolution_px, panel_table_path). 768 is the canonical panel from 14b.
DEFAULT_PANELS: dict[int, Path] = {
    768: RESULTS / "tables" / "table09_exp4_visual_panel.csv",
    512: RESULTS / "tables" / "table09_exp4_visual_panel_w512.csv",
    1024: RESULTS / "tables" / "table09_exp4_visual_panel_w1024.csv",
}

# Columns carried from the 14b panel table into the stacked summary.
_PANEL_COLS = [
    "regime",
    "n_pairs",
    "rate_locked",
    "rate_nonlocked",
    "rate_diff",
    "coef_mean",
    "coef_sd",
    "coef_ci_lower",
    "coef_ci_upper",
    "odds_ratio",
    "mcnemar_pooled_b",
    "mcnemar_pooled_c",
    "mcnemar_pooled_p",
    "estimator",
]


def load_panels(panel_paths: dict[int, Path]) -> dict[int, pd.DataFrame]:
    """
    Read each per-resolution panel CSV that exists. Missing files are skipped
    with a note (a resolution may not have been run yet); the canonical
    768 px table must be present or the robustness check is undefined.

    Parameters
    ----------
    panel_paths : dict[int, Path]
        Mapping resolution-in-px -> ``table09``-schema CSV path.

    Returns
    -------
    dict[int, pd.DataFrame]
        Only the resolutions whose file exists and is non-empty.
    """
    panels: dict[int, pd.DataFrame] = {}
    for width, path in panel_paths.items():
        if not path.exists():
            print(f"  [skip] {width}px: no panel table at {_display(path)}")
            continue
        df = pd.read_csv(path)
        if df.empty:
            print(f"  [skip] {width}px: panel table is empty ({_display(path)})")
            continue
        panels[width] = df
    return panels


def _sign(x: float) -> int:
    """Sign of a coefficient: -1, 0, or +1. NaN -> 0."""
    if pd.isna(x) or x == 0:
        return 0
    return 1 if x > 0 else -1


def _ci_excludes_zero(lower: float, upper: float) -> bool:
    """True when the credible interval lies entirely on one side of 0."""
    if pd.isna(lower) or pd.isna(upper):
        return False
    return (lower > 0 and upper > 0) or (lower < 0 and upper < 0)


def assess_robustness(
    panels: dict[int, pd.DataFrame],
    *,
    canonical_width: int = CANONICAL_WIDTH,
    headline_regime: str = HEADLINE_REGIME,
) -> tuple[pd.DataFrame, dict]:
    """
    Stack the per-resolution panels into one long table and apply the
    pre-registered decision rule.

    For every ``(regime, resolution)`` cell the output records the coefficient,
    its CI, the pooled-McNemar counts, and three booleans:

    - ``ci_excludes_zero`` — the credible interval excludes 0;
    - ``matches_canonical_sign`` — same coefficient sign as the canonical
      (768 px) row of the same regime;
    - ``robust_cell`` — ``ci_excludes_zero`` AND ``matches_canonical_sign``
      AND the canonical row itself excluded 0 (the rule's precondition).

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Output of :func:`load_panels`. Must include ``canonical_width``.
    canonical_width : int
        The reference resolution (768 px).
    headline_regime : str
        The regime the overall verdict is computed on (``dc_pmi``).

    Returns
    -------
    summary : pd.DataFrame
        One row per (regime, resolution), sorted by regime order then width.
    verdict : dict
        ``{"headline_regime", "canonical_width", "non_canonical_widths",
        "canonical_significant", "robust"}`` where ``robust`` is True iff every
        non-canonical resolution is a ``robust_cell`` for the headline regime.
    """
    if canonical_width not in panels:
        raise ValueError(
            f"Canonical {canonical_width}px panel is required but absent; "
            f"got resolutions {sorted(panels)}."
        )

    canonical = panels[canonical_width].set_index("regime")
    rows: list[dict] = []
    for width in sorted(panels):
        df = panels[width]
        present = [c for c in _PANEL_COLS if c in df.columns]
        for _, r in df[present].iterrows():
            regime = r["regime"]
            canon_coef = (
                canonical.loc[regime, "coef_mean"]
                if regime in canonical.index
                else float("nan")
            )
            ci_ok = _ci_excludes_zero(r.get("coef_ci_lower"), r.get("coef_ci_upper"))
            same_sign = _sign(r.get("coef_mean")) == _sign(canon_coef) != 0
            canon_ci_ok = _ci_excludes_zero(
                canonical.loc[regime, "coef_ci_lower"]
                if regime in canonical.index
                else float("nan"),
                canonical.loc[regime, "coef_ci_upper"]
                if regime in canonical.index
                else float("nan"),
            )
            row = {"resolution_px": width, **{c: r.get(c) for c in present}}
            row["is_canonical"] = width == canonical_width
            row["ci_excludes_zero"] = ci_ok
            row["matches_canonical_sign"] = bool(same_sign)
            row["robust_cell"] = bool(ci_ok and same_sign and canon_ci_ok)
            rows.append(row)

    summary = pd.DataFrame(rows)
    # Sort by regime (project order) then resolution.
    order = {r: i for i, r in enumerate(REGIME_ORDER)}
    summary["_ro"] = summary["regime"].map(lambda r: order.get(r, len(order)))
    summary = (
        summary.sort_values(["_ro", "resolution_px"])
        .drop(columns="_ro")
        .reset_index(drop=True)
    )

    headline = summary[summary["regime"] == headline_regime]
    non_canon = headline[~headline["is_canonical"]]
    canon_row = headline[headline["is_canonical"]]
    canonical_significant = bool(
        not canon_row.empty and canon_row["ci_excludes_zero"].iloc[0]
    )
    robust = bool(
        canonical_significant
        and not non_canon.empty
        and non_canon["robust_cell"].all()
    )
    verdict = {
        "headline_regime": headline_regime,
        "canonical_width": canonical_width,
        "non_canonical_widths": sorted(
            w for w in panels if w != canonical_width
        ),
        "canonical_significant": canonical_significant,
        "robust": robust,
    }
    return summary, verdict


def _draw_figure(summary: pd.DataFrame, output_base: Path) -> None:
    """
    Coefficient ± CI vs resolution, one marker series per regime, with the
    zero reference line. No-ops on an all-NaN coefficient column.
    """
    plotted = summary.dropna(subset=["coef_mean"])
    if plotted.empty:
        return
    set_default_style()
    regimes = [r for r in REGIME_ORDER if r in set(plotted["regime"])]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    # Small horizontal offset per regime so overlapping resolutions are legible.
    offsets = {r: (i - (len(regimes) - 1) / 2) * 18.0 for i, r in enumerate(regimes)}
    for regime in regimes:
        sub = plotted[plotted["regime"] == regime].sort_values("resolution_px")
        x = sub["resolution_px"].to_numpy(dtype=float) + offsets[regime]
        y = sub["coef_mean"].to_numpy(dtype=float)
        lo = y - sub["coef_ci_lower"].to_numpy(dtype=float)
        hi = sub["coef_ci_upper"].to_numpy(dtype=float) - y
        ax.errorbar(
            x,
            y,
            yerr=[lo, hi],
            fmt="o-",
            capsize=3,
            color=REGIME_COLORS.get(regime, "#333333"),
            label=REGIME_LABELS.get(regime, regime),
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(sorted(plotted["resolution_px"].unique()))
    ax.set_xlabel("Rasterization width (px)")
    ax.set_ylabel("image_condition coefficient\n(log-odds, nonlocked − locked)")
    ax.set_title(
        "Phase 2b resolution robustness: locked-config commitment effect\n"
        "negative + CI excluding 0 = bias reduced (H&A direction); 768px is canonical",
        fontsize=10,
    )
    ax.legend(title="Regime", fontsize=8)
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
    parser.add_argument(
        "--panel-768", type=Path, default=DEFAULT_PANELS[768],
        help="Canonical 768px panel table (from src/14b).",
    )
    parser.add_argument(
        "--panel-512", type=Path, default=DEFAULT_PANELS[512],
        help="512px panel table (from src/14b on the w512 responses).",
    )
    parser.add_argument(
        "--panel-1024", type=Path, default=DEFAULT_PANELS[1024],
        help="1024px panel table (from src/14b on the w1024 responses).",
    )
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-fig-base", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    panel_paths = {768: args.panel_768, 512: args.panel_512, 1024: args.panel_1024}
    print("Loading per-resolution panel tables:")
    panels = load_panels(panel_paths)
    if CANONICAL_WIDTH not in panels:
        print(
            f"\nCanonical {CANONICAL_WIDTH}px panel ({_display(args.panel_768)}) "
            "is missing; run src/14b first. Nothing to compare."
        )
        return
    if len(panels) < 2:
        print(
            "\nOnly the canonical resolution is present; run the 512/1024 "
            "re-renders + src/13 + src/14b before this comparison."
        )
        return

    summary, verdict = assess_robustness(panels)
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_table, index=False, encoding="utf-8")
    print(f"\nWrote {len(summary)} (regime × resolution) row(s) to {_display(args.output_table)}")

    _draw_figure(summary, args.output_fig_base)
    if not summary["coef_mean"].dropna().empty:
        print(
            f"Wrote {_display(args.output_fig_base)}.png and "
            f"{_display(args.output_fig_base)}.pdf"
        )

    verdict_txt = "ROBUST" if verdict["robust"] else "NOT robust"
    print(
        f"\nHeadline ({verdict['headline_regime']}): {verdict_txt} to rendering "
        f"resolution across widths {verdict['non_canonical_widths']} "
        f"(canonical {verdict['canonical_width']}px "
        f"{'significant' if verdict['canonical_significant'] else 'NOT significant'})."
    )
    cols = [
        "regime", "resolution_px", "rate_locked", "rate_nonlocked",
        "coef_mean", "coef_ci_lower", "coef_ci_upper", "odds_ratio",
        "ci_excludes_zero", "matches_canonical_sign", "robust_cell",
        "mcnemar_pooled_b", "mcnemar_pooled_c", "mcnemar_pooled_p",
    ]
    present = [c for c in cols if c in summary.columns]
    print(summary[present].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
