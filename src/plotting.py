"""
src/plotting.py

Project-wide plotting style and helpers. Every figure script in this
project should call ``set_default_style()`` before drawing, and use the
``REGIME_COLORS`` / ``REGIME_LABELS`` constants so colors and labels stay
consistent across figures (and across the eventual paper).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

REGIME_COLORS: dict[str, str] = {
    "verbalized_fc": "#7f7f7f",
    "raw_logprob": "#1f77b4",
    "dc_pmi": "#d62728",
}

REGIME_LABELS: dict[str, str] = {
    "verbalized_fc": "Verbalized FC",
    "raw_logprob": "Raw logprob",
    "dc_pmi": "DC-PMI",
}

VALIDITY_COLORS: dict[str, str] = {
    "invalid": "#999999",
    "valid": "#2ca02c",
}


def set_default_style() -> None:
    """
    Apply the project's default matplotlib + seaborn style.

    Idempotent — safe to call from every figure script.
    """
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
