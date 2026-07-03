"""
scripts/dashboard.py

Local research dashboard for visualising Phase-1 LLM evaluation results.

Read-only with ONE exception: the manual parse-labelling feature appends to
``results/parse_audit/parse_audit_labels.csv`` (created on first save). Nothing
under ``data/`` is ever written.

Usage
-----
    .venv/Scripts/streamlit run scripts/dashboard.py

    # Supervisor-facing view (Overview, Model Overview, Statistical Results,
    # Raw Inspector, Vision — pinned to the canonical sources, no folder
    # choice, no labelling write path). Set via the DASHBOARD_PUBLIC env var,
    # which scripts/dashboard_public.py does for you — point a host at that file.
    .venv/Scripts/streamlit run scripts/dashboard_public.py

Inputs
------
    data/processed/phase1_responses.csv          (source: raw)
    data/processed/phase1_responses_cpu.csv      (source: raw-cpu, optional)
    data/processed/stimuli_phase1.csv
    data/processed/human_aggregates.csv
    results/raw-tok1024/<model_slug>/{generations,scores}.jsonl (source: raw-tok1024)
    results/raw/<model_slug>/{generations,scores}.jsonl        (source: raw)
    results/raw-cpu/<model_slug>/{generations,scores}.jsonl    (source: raw-cpu)
    results/tables/table01_phase1_glm_coefficients.csv
    results/figures/*.png

Every row is tagged with ``source`` ("raw-tok1024" = canonical 1024-token runs,
"raw" = demoted 256-token robustness runs, "raw-cpu" = earlier CPU runs) and a
sidebar Source filter selects between them (default: canonical only). To
populate the raw-cpu table:
    python -m src.03_compute_phase1_responses \
        --results-raw results/raw-cpu --output data/processed/phase1_responses_cpu.csv

Outputs (parse-audit labelling only)
------------------------------------
    results/parse_audit/parse_audit_labels.csv
"""

from __future__ import annotations

import html
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Our own multi-panel result figures (e.g. the 36-model per-family grids, the
# 48-panel vision↔human scatter) are legitimately large PNGs; disable Pillow's
# "decompression bomb" guard, which is meant for untrusted images, not our
# trusted results/figures/ output.
Image.MAX_IMAGE_PIXELS = None

# Add project root to sys.path so src.* imports work when launched via
# `streamlit run scripts/dashboard.py` from the project root.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED,
    PARSE_AUDIT_WORKLIST,
    RESPONSES,
    RESPONSES_LABELED,
    RESPONSES_TOK256,
    RESPONSES_TOK256_LABELED,
    RESULTS,
    RESULTS_RAW_CANONICAL,
    VISUAL_PARSE_AUDIT_LABELS,
    VISUAL_PARSE_AUDIT_WORKLIST,
    VISUAL_RESPONSES,
    VISUAL_RESPONSES_LABELED,
)
from src.llm.parse import (  # noqa: E402
    PARSE_STATUS_LABELS,
    ParseTrace,
    explain_letter_choice,
)
from src.llm.prompts import get_option_letters  # noqa: E402
from src.utils import text_fingerprint  # noqa: E402


def _load_exp2_overview_module():
    """
    Import ``src/20_exp2_model_overview.py`` despite its numeric-prefixed name.

    The pipeline-script naming convention (``NN_*.py``) yields module names that
    are not valid Python identifiers, so a plain ``import`` fails. We load it by
    file path, mirroring how the test suite imports the numbered modules.
    """
    import importlib.util

    path = _ROOT / "src" / "20_exp2_model_overview.py"
    spec = importlib.util.spec_from_file_location("exp2_model_overview", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EXP2_OVERVIEW = _load_exp2_overview_module()
compute_exp2_overview = _EXP2_OVERVIEW.compute_exp2_overview

try:
    from src.plotting import REGIME_LABELS
except Exception:
    REGIME_LABELS: dict[str, str] = {
        "verbalized_fc": "Verbalized FC",
        "raw_logprob": "Raw logprob",
        "dc_pmi": "DC-PMI",
    }

COT_LABELS: dict[str, str] = {"no_cot": "No CoT", "cot": "CoT"}
FAMILY_LABELS: dict[str, str] = {
    "circle_conclusion": "Circle conclusion",
    "point_conclusion": "Point conclusion",
}
METRIC_LABELS: dict[str, str] = {
    "containment_commitment": "Containment commitment",
    "topological_commitment": "Topological commitment",
    "locked_config_commitment": "Locked-config commitment",
}
_OPTION_LETTERS = "abcde"


def _public_mode() -> bool:
    """
    Whether to render the lightweight, supervisor-facing view.

    Read live from the ``DASHBOARD_PUBLIC`` environment variable (truthy values:
    ``1`` / ``true`` / ``yes``) rather than cached at import time, so the gate is
    robust to module-import order and unit-testable via ``monkeypatch.setenv``.
    The dedicated entry point ``scripts/dashboard_public.py`` sets the variable.

    In public mode ``main()`` renders five tabs — Overview, Model Overview
    (Exp 2), Statistical Results, Raw Inspector and Vision (Exp 4) — with every
    result-folder choice pinned to the canonical sources (``DEFAULT_SOURCE`` for
    Phase 1, ``VISION_CANONICAL_SOURCE`` for Exp 4) and the parse-labelling
    write paths removed (Parse Audit tab and the vision labelling sub-tab).
    """
    return os.environ.get("DASHBOARD_PUBLIC", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


# ─── visual system (Apple-inspired light theme) ──────────────────────────────
#
# A restrained, professional palette: neutral ink/greys for structure, a single
# blue accent, and Apple "system" greens/reds/ambers reserved for *meaning*
# (correctness, parse status). No decorative colour, no emoji.

INK = "#1d1d1f"        # primary text — near-black
MUTED = "#6e6e73"      # secondary text
HAIRLINE = "#d2d2d7"   # 1px borders
SURFACE = "#f5f5f7"    # light grey panels
ACCENT = "#0071e3"     # the one accent (Apple blue)
SYS_GREEN = "#34c759"
SYS_RED = "#ff3b30"
SYS_AMBER = "#ff9f0a"
SYS_PURPLE = "#5e5ce6"
SYS_GRAY = "#8e8e93"

# Calm categorical sequence for grouped charts.
APPLE_SEQUENCE = [ACCENT, SYS_GREEN, SYS_AMBER, SYS_PURPLE, "#30b0c7", SYS_RED, SYS_GRAY]

_FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'SF Pro Display', "
    "'Helvetica Neue', Helvetica, Arial, sans-serif"
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert ``#rrggbb`` to an ``rgba(...)`` string with the given alpha."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _pill(label: str, color: str) -> str:
    """Return an Apple-style tinted pill badge as an HTML string."""
    return (
        f"<span style='display:inline-block;background:{_hex_to_rgba(color, 0.12)};"
        f"color:{color};border-radius:980px;padding:2px 11px;font-size:0.80rem;"
        f"font-weight:590;line-height:1.7;white-space:nowrap'>{label}</span>"
    )


def _correctness_pill(
    parsed_letter: object, parsed_index: object, correct_index: int | None
) -> str:
    """
    Pill for a parsed answer, coloured by correctness against the expected
    index: green = correct, red = wrong, amber = unparsed.
    """
    if parsed_index is None or pd.isna(parsed_index):
        return _pill("unparsed", SYS_AMBER)
    is_correct = correct_index is not None and int(parsed_index) == int(correct_index)
    color = SYS_GREEN if is_correct else SYS_RED
    verdict = "correct" if is_correct else "incorrect"
    letter = parsed_letter if (parsed_letter and pd.notna(parsed_letter)) else "?"
    return _pill(f"({letter}) — {verdict}", color)


def _inject_theme_css() -> None:
    """
    Light typographic polish on top of the pinned light theme.

    The base colours (background, text, sidebar, primary) come from
    ``.streamlit/config.toml`` so every component renders consistently and
    Streamlit computes correct contrast. This only adjusts typography and the
    accent button shape — it deliberately does NOT force backgrounds or text
    colours, which is what caused the dark-mode readability clash.
    """
    st.markdown(
        """
        <style>
        h1, h2, h3, h4 { font-weight: 600; letter-spacing: -0.015em; }
        h1 { letter-spacing: -0.026em; }
        .stButton > button {
            border-radius: 980px; padding: 0.36rem 1.15rem; font-weight: 500;
        }
        .stDownloadButton > button { border-radius: 980px; font-weight: 500; }
        [data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; }
        .stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #d2d2d7; }
        .stTabs [data-baseweb="tab"] {
            font-weight: 500; padding: 0.5rem 1.35rem;
            border-right: 1px solid #e3e3e8;
        }
        .stTabs [data-baseweb="tab"]:last-child { border-right: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_fig(
    fig: go.Figure, *, ygrid: bool = True, xgrid: bool = False
) -> go.Figure:
    """Apply the clean chart template in place and return ``fig``."""
    fig.update_layout(
        font=dict(family=_FONT_STACK, color=INK, size=13),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=12, r=12, t=40, b=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=12)),
        colorway=APPLE_SEQUENCE,
    )
    grid = "#ececf0"
    fig.update_xaxes(
        showgrid=xgrid, gridcolor=grid, zeroline=False,
        linecolor=HAIRLINE, tickcolor=HAIRLINE, tickfont=dict(color=MUTED),
    )
    fig.update_yaxes(
        showgrid=ygrid, gridcolor=grid, zeroline=False,
        linecolor="rgba(0,0,0,0)", tickfont=dict(color=MUTED),
    )
    return fig


# ─── pure helpers ─────────────────────────────────────────────────────────────


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "--")


def _short_model(model_id: str) -> str:
    return model_id.split("/")[-1]


def _sig_stars(p: float | None) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _wilson_ci(n_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """
    Wilson 95% confidence interval for a proportion.

    Parameters
    ----------
    n_correct : int
        Number of correct responses.
    n_total : int
        Total number of responses.
    z : float
        Z-score for the desired confidence level (default 1.96 → 95%).

    Returns
    -------
    tuple[float, float]
        (lower bound, upper bound) both clipped to [0, 1].
    """
    if n_total == 0:
        return 0.0, 0.0
    p = n_correct / n_total
    denom = 1.0 + z * z / n_total
    center = (p + z * z / (2 * n_total)) / denom
    margin = z * np.sqrt(p * (1 - p) / n_total + z * z / (4 * n_total * n_total)) / denom
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def _accuracy_table(df: pd.DataFrame, groupby: list[str]) -> pd.DataFrame:
    """
    Compute accuracy and Wilson 95% CI per group.

    Only rows where ``correct_bool`` is non-null are counted.
    """
    valid = df.dropna(subset=["correct_bool"])
    grp = (
        valid.groupby(groupby)
        .agg(n_correct=("correct_bool", "sum"), n_total=("correct_bool", "count"))
        .reset_index()
    )
    grp["accuracy"] = grp["n_correct"] / grp["n_total"]
    ci = grp.apply(
        lambda r: pd.Series(
            _wilson_ci(int(r["n_correct"]), int(r["n_total"])),
            index=["ci_lo", "ci_hi"],
        ),
        axis=1,
    )
    return pd.concat([grp, ci], axis=1)


def _render_problem(
    stim_row: pd.Series,
    predicted_idx: int | None,
    correct_idx: int,
) -> None:
    """
    Render the geometric inference problem with colour-coded conclusions.

    Green  = correct answer.
    Red    = model's prediction when it was wrong.
    Green  = model's prediction when it matched the correct answer.
    """
    premises = [
        str(stim_row.get(f"premise_{i}", "") or "")
        for i in range(1, 5)
        if pd.notna(stim_row.get(f"premise_{i}")) and stim_row.get(f"premise_{i}")
    ]
    if premises:
        st.markdown("**Situation — given that:**")
        for p in premises:
            st.markdown(f"&nbsp;&nbsp;&nbsp;‣ {p}")
        st.markdown("")

    n_conc_raw = stim_row.get("n_conclusions", 5)
    n_conc = int(n_conc_raw) if pd.notna(n_conc_raw) else 5

    st.markdown("**Is one of the following necessarily the case?**")
    for i in range(min(n_conc, 5)):
        conc = stim_row.get(f"conclusion_{i + 1}", "")
        if pd.isna(conc) or not conc:
            continue
        letter = _OPTION_LETTERS[i]
        is_correct = i == correct_idx
        is_predicted = predicted_idx is not None and i == int(predicted_idx)

        if is_correct and is_predicted:
            st.markdown(f":green[**({letter})** {conc}]  ·  :green[correct — model agreed]")
        elif is_correct:
            st.markdown(f":green[**({letter})** {conc}]  ·  :gray[correct answer]")
        elif is_predicted:
            st.markdown(f":red[**({letter})** {conc}]  ·  :red[model's choice]")
        else:
            st.markdown(f"**({letter})** {conc}")


# ─── data loading (cached for the session) ────────────────────────────────────

# Result sources. ``results/raw-tok1024`` is the CANONICAL Phase-1 bucket
# (docs/methodology_decisions.md, 2026-07-02); ``results/raw`` is the demoted
# 256-token robustness bucket (still canonical for vision Exp 4 at 768 px);
# ``results/raw-cpu`` holds the earlier CPU runs. Each has its own
# pre-aggregated responses CSV (parser baseline + optional human-labeled
# overlay). The dashboard combines them and tags every row with ``source`` so
# every view can filter by it. To populate the raw-cpu table, run:
#   python -m src.03_compute_phase1_responses \
#       --results-raw results/raw-cpu --output data/processed/phase1_responses_cpu.csv
SOURCES: dict[str, dict[str, Path]] = {
    "raw-tok1024": {
        "dir": RESULTS_RAW_CANONICAL,
        "baseline": RESPONSES,
        "labeled": RESPONSES_LABELED,
    },
    "raw": {
        "dir": RESULTS / "raw",
        "baseline": RESPONSES_TOK256,
        "labeled": RESPONSES_TOK256_LABELED,
    },
    "raw-cpu": {
        "dir": RESULTS / "raw-cpu",
        "baseline": DATA_PROCESSED / "phase1_responses_cpu.csv",
        "labeled": DATA_PROCESSED / "phase1_responses_cpu_labeled.csv",
    },
}
DEFAULT_SOURCE = "raw-tok1024"
# Exp 4 vision runs live under ``results/raw`` (768 px, the canonical vision
# bucket per docs/methodology_decisions.md) — NOT under raw-tok1024, which
# holds Phase-1 text runs only. Public mode pins vision views to this source.
VISION_CANONICAL_SOURCE = "raw"


def _source_dir(source: str) -> Path:
    """Raw-output directory for a source label (falls back to the default)."""
    return SOURCES.get(source, SOURCES[DEFAULT_SOURCE])["dir"]


def _preferred_responses_path(cfg: dict[str, Path]) -> Path:
    """
    Pick a source's responses CSV: the human-labeled overlay when present *and*
    at least as new as the baseline, else the parser-only baseline.

    The freshness guard matters after a re-aggregation: if ``03`` rebuilt the
    baseline (e.g. new models) but ``03c`` hasn't re-applied the labels yet, the
    overlay is stale and would otherwise hide the new rows.
    """
    base, lab = cfg["baseline"], cfg["labeled"]
    if lab.exists() and (
        not base.exists() or lab.stat().st_mtime >= base.stat().st_mtime
    ):
        return lab
    return base


@st.cache_data
def _load_responses() -> pd.DataFrame:
    """
    Load the per-source responses tables and concatenate with a ``source`` tag.

    For each source the human-adjudicated overlay (``*_labeled.csv``) is
    preferred when present and fresh (see :func:`_preferred_responses_path`),
    else the parser-only baseline. Missing tables are skipped, so the dashboard
    works with one or both sources.
    """
    frames: list[pd.DataFrame] = []
    for source, cfg in SOURCES.items():
        path = _preferred_responses_path(cfg)
        if not path.exists():
            continue
        d = pd.read_csv(path, encoding="utf-8")
        d["source"] = source
        if "answer_source" not in d.columns:
            d["answer_source"] = "parser"
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # CSV may store booleans as strings or native bool; normalise both.
    for col in ("correct_bool", "is_locking"):
        if col in df.columns:
            df[col] = df[col].map({True: True, False: False, "True": True, "False": False})
    return df


_VARIANT_TO_COT = {"full": "no_cot", "full_cot": "cot"}


@st.cache_data
def _responses_parse_lookup(source: str) -> dict[tuple[str, str, str], tuple]:
    """
    ``{(model_id, item_id, cot_condition): (predicted_index, gen_text_sha256)}``
    for the verbalized-FC regime, read from a source's *parser-only baseline*
    ``phase1_responses.csv``.

    This is what the parser-drift check compares the live parser against: the
    canonical analysis table, not the runner's frozen generation-time
    ``parsed_index``. ``src/03_compute_phase1_responses.py`` re-parses
    ``generated_text`` with the current parser, so a rebuilt baseline equals the
    live parser and any reported drift clears. The baseline is used rather than
    the human-labeled overlay on purpose: drift must reflect parser staleness,
    not reviewer corrections (which legitimately override the parser).

    The ``gen_text_sha256`` fingerprint records *which* generation backs each
    table row (the aggregator keeps one per item via ``_dedupe_generations``).
    The audit uses it to compare only that generation, so superseded duplicates
    — e.g. a truncated ``max_new_tokens`` twin that the aggregator dropped — do
    not register as phantom drift.
    """
    path = SOURCES.get(source, SOURCES[DEFAULT_SOURCE])["baseline"]
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="utf-8")
    df = df[df["regime"] == "verbalized_fc"]
    sha = df["gen_text_sha256"] if "gen_text_sha256" in df.columns else None
    return {
        (str(model_id), str(item_id), str(cot)): (
            None if pd.isna(idx) else int(idx),
            None if sha is None or pd.isna(s) else str(s),
        )
        for model_id, item_id, cot, idx, s in zip(
            df["model_id"],
            df["item_id"],
            df["cot_condition"],
            df["predicted_index"],
            sha if sha is not None else [None] * len(df),
        )
    }


@st.cache_data
def _load_worklist() -> pd.DataFrame:
    if PARSE_AUDIT_WORKLIST.exists():
        return pd.read_csv(PARSE_AUDIT_WORKLIST, encoding="utf-8")
    return pd.DataFrame()


@st.cache_data
def _load_stimuli() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "stimuli_phase1.csv", encoding="utf-8")


@st.cache_data
def _load_human_aggregates() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "human_aggregates.csv", encoding="utf-8")


@st.cache_data
def _load_human_per_item() -> pd.DataFrame:
    path = DATA_PROCESSED / "human_per_item_rates.csv"
    return pd.read_csv(path, encoding="utf-8") if path.exists() else pd.DataFrame()


@st.cache_data
def _load_table(filename: str) -> pd.DataFrame:
    """Load a results table by filename; empty frame if it does not exist."""
    path = RESULTS / "tables" / filename
    return pd.read_csv(path, encoding="utf-8") if path.exists() else pd.DataFrame()


@st.cache_data
def _load_glm_table() -> pd.DataFrame:
    return _load_table("table01_phase1_glm_coefficients.csv")


def _jsonl_to_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _dedupe_generations(gens: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per (item_id, variant): the largest ``max_new_tokens``,
    tie-broken by latest ``timestamp_utc``.

    This mirrors ``_dedupe_generations`` in
    ``src/03_compute_phase1_responses.py`` exactly, so every dashboard view
    reads the *same* generation the responses CSV was built from. The
    append-only cache stores one row per generation budget on purpose; without
    this, duplicate (item, variant) rows would double-count in the audit and
    collide on Streamlit element keys.
    """
    if gens.empty or "item_id" not in gens.columns:
        return gens

    gens = gens.copy()
    # Legacy rows pre-date the ``variant`` column; treat them as "full",
    # exactly as the responses pipeline does before deduping.
    if "variant" not in gens.columns:
        gens["variant"] = "full"
    else:
        gens["variant"] = gens["variant"].fillna("full")

    def _mnt(row: pd.Series) -> int:
        sp = row.get("sampling_params")
        return int(sp.get("max_new_tokens", 0) or 0) if isinstance(sp, dict) else 0

    gens["_mnt"] = gens.apply(_mnt, axis=1)
    sort_cols = ["item_id", "variant", "_mnt"]
    ascending = [True, True, False]
    if "timestamp_utc" in gens.columns:
        sort_cols.append("timestamp_utc")
        ascending.append(False)
    gens = gens.sort_values(sort_cols, ascending=ascending)
    gens = gens.drop_duplicates(["item_id", "variant"], keep="first")
    return gens.drop(columns=["_mnt"]).reset_index(drop=True)


@st.cache_data
def _load_generations(model_id: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    raw = _jsonl_to_df(_source_dir(source) / _model_slug(model_id) / "generations.jsonl")
    return _dedupe_generations(raw)


@st.cache_data
def _load_scores(model_id: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    return _jsonl_to_df(_source_dir(source) / _model_slug(model_id) / "scores.jsonl")


# ─── parse-coherence: glass-box re-parse, labelling, cross-regime ─────────────
#
# These helpers turn the stored ``parsed_letter`` into something a reviewer can
# audit: they re-run the *real* parser (``explain_letter_choice``) on the stored
# text and show which marker fired and where. The re-parse reproduces the runner
# exactly — ``allowed = get_option_letters(n_conclusions)`` and
# ``allow_fallback = finish_reason != "max_new_tokens"`` (see src/runners/phase1.py).

PARSE_AUDIT_DIR = RESULTS / "parse_audit"
LABELS_PATH = PARSE_AUDIT_DIR / "parse_audit_labels.csv"
LABEL_KEY = ["model_id", "item_id", "variant"]

# Statuses that warrant a human glance: everything except a clean Tier-1 commit.
REVIEW_STATUSES: tuple[str, ...] = (
    "tier1_ambiguous",
    "tier2_commit",
    "tier2_ambiguous",
    "fallback_suppressed",
    "no_match",
)

# Semantic colour per parse status, for pill badges and the status bar chart.
_STATUS_COLOR: dict[str, str] = {
    "tier1_commit": SYS_GREEN,
    "answer_first_commit": SYS_GREEN,
    "tier2_commit": ACCENT,
    "tier1_ambiguous": SYS_AMBER,
    "tier2_ambiguous": SYS_AMBER,
    "fallback_suppressed": SYS_PURPLE,
    "no_match": SYS_RED,
}


def _reparse(text: str, n_conclusions: int, finish_reason: object) -> ParseTrace:
    """
    Re-run the real parser on ``text`` exactly as the runner did.

    Parameters
    ----------
    text : str
        The stored ``generated_text``.
    n_conclusions : int
        4 or 5 — selects the allowed-letter set via ``get_option_letters``.
    finish_reason : object
        The generation's ``finish_reason``. ``"max_new_tokens"`` disables the
        Tier-2 fallback, matching ``src/runners/phase1.py``.
    """
    allowed = get_option_letters(int(n_conclusions))
    allow_fallback = str(finish_reason) != "max_new_tokens"
    return explain_letter_choice(text or "", allowed, allow_fallback=allow_fallback)


def _parse_status_badge(trace: ParseTrace) -> str:
    """Return an Apple-style pill badge (HTML) summarising a parse status."""
    color = _STATUS_COLOR.get(trace.status, SYS_GRAY)
    label = PARSE_STATUS_LABELS.get(trace.status, trace.status)
    decided = f"  ({trace.decision_letter})" if trace.decision_letter else ""
    pill = _pill(label + decided, color)
    if not trace.allow_fallback:
        pill += (
            f"<span style='color:{MUTED};font-size:0.80rem'>"
            "&nbsp;&nbsp;·&nbsp;&nbsp;fallback off (truncated)</span>"
        )
    return pill


def _highlight_parse_html(text: str, trace: ParseTrace) -> str:
    """
    Render ``text`` with the parser's allowed-letter hits highlighted.

    Decisive hit → green; competing allowed hits (the ones that make a
    response ambiguous) → amber. Colours are tuned for the default (light)
    Streamlit theme. Overlapping spans are de-duplicated, keeping the first.
    """
    spans = sorted(
        (m for m in trace.matches if m.in_allowed), key=lambda m: (m.start, m.end)
    )
    pieces: list[str] = []
    cursor = 0
    for m in spans:
        if m.start < cursor:  # already inside a previously emitted highlight
            continue
        pieces.append(html.escape(text[cursor : m.start]))
        seg = html.escape(text[m.start : m.end])
        if m.decisive:
            css = (
                f"background:{_hex_to_rgba(SYS_GREEN, 0.16)};"
                f"border:1px solid {SYS_GREEN};color:#1a7a37"
            )
            tip = f"decisive · Tier {m.tier}"
        else:
            css = (
                f"background:{_hex_to_rgba(SYS_AMBER, 0.18)};"
                f"border:1px solid {SYS_AMBER};color:#8a5a00"
            )
            tip = f"competing · Tier {m.tier}"
        pieces.append(
            f"<mark style='{css};font-weight:600;border-radius:4px;padding:0 3px' "
            f"title='{tip}'>{seg}</mark>"
        )
        cursor = m.end
    pieces.append(html.escape(text[cursor:]))
    body = "".join(pieces).replace("\n", "<br>")
    # ``overflow-y:scroll`` + an explicitly styled ``::-webkit-scrollbar`` forces
    # a permanently visible (non-overlay) scrollbar, so the reviewer can always
    # see their position in a long generation. ``scrollbar-*`` covers Firefox.
    return (
        "<style>"
        ".glassbox-scroll{scrollbar-width:thin;scrollbar-color:#9a9aa0 transparent}"
        ".glassbox-scroll::-webkit-scrollbar{width:12px}"
        ".glassbox-scroll::-webkit-scrollbar-thumb{"
        "background:#9a9aa0;border-radius:8px;"
        "border:3px solid transparent;background-clip:content-box}"
        ".glassbox-scroll::-webkit-scrollbar-track{background:transparent}"
        "</style>"
        "<div class='glassbox-scroll' style='max-height:340px;overflow-y:scroll;"
        "padding:14px 16px;"
        f"border:1px solid {HAIRLINE};border-radius:12px;background:{SURFACE};"
        "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        f"font-size:0.82rem;line-height:1.6;white-space:pre-wrap;color:{INK}'>"
        f"{body or '(empty)'}</div>"
    )


def _render_glassbox(text: str, trace: ParseTrace) -> None:
    """Render the status badge, the marker list, and the highlighted text."""
    st.markdown(_parse_status_badge(trace), unsafe_allow_html=True)
    # Two patterns can match the same span (e.g. "answer is" and "final answer"
    # both hit the same letter); collapse those to one marker for display.
    seen: set[tuple[int, int, str]] = set()
    hits: list[str] = []
    for m in trace.matches:
        span_key = (m.start, m.end, m.letter)
        if span_key in seen:
            continue
        seen.add(span_key)
        hits.append(
            f"`({m.letter})` Tier {m.tier}"
            + ("" if m.in_allowed else " _(not an option)_")
            + (" — chosen" if m.decisive else "")
        )
    st.caption("Markers found: " + ("  ·  ".join(hits) if hits else "none."))
    st.markdown(_highlight_parse_html(text, trace), unsafe_allow_html=True)


# ── manual gold-labelling (the only write path in this dashboard) ────────────


def _load_labels() -> pd.DataFrame:
    """Read the manual parse-label CSV (empty frame if it does not exist yet)."""
    if not LABELS_PATH.exists():
        return pd.DataFrame(
            columns=[
                *LABEL_KEY, "parsed_letter", "status", "label",
                "human_answer", "note", "gen_text_sha256", "timestamp_utc",
            ]
        )
    return pd.read_csv(LABELS_PATH, encoding="utf-8")


def _save_label(record: dict) -> None:
    """
    Upsert one manual label keyed by (model_id, item_id, variant).

    This is the dashboard's sole write. It targets ``results/parse_audit/``
    only — never ``data/``.
    """
    labels = _load_labels()
    key_mask = (
        (labels.get("model_id") == record["model_id"])
        & (labels.get("item_id") == record["item_id"])
        & (labels.get("variant") == record["variant"])
        if not labels.empty
        else pd.Series([], dtype=bool)
    )
    labels = labels[~key_mask] if not labels.empty else labels
    labels = pd.concat([labels, pd.DataFrame([record])], ignore_index=True)
    PARSE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(LABELS_PATH, index=False, encoding="utf-8")


def _clean_letter(value: object) -> str:
    """Normalise a stored answer letter; '' for missing / NaN / 'none'."""
    s = "" if value is None else str(value).strip()
    return "" if s.lower() in ("", "nan", "none") else s


def _attach_review_state(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``review_label`` (saved verdict, '' if none), ``review_answer`` (the
    reviewer's true-answer letter, '' if none) and ``reviewed`` (bool) to
    ``df``, joined on (model_id, item_id, variant).

    When both sides carry a ``gen_text_sha256`` fingerprint, a saved verdict
    only counts for the generation it was recorded against: a label whose
    fingerprint does not match the row's is treated as absent, so rows whose
    generation changed (e.g. after the tok1024 re-run) come back as
    unreviewed instead of silently inheriting a stale verdict. This mirrors
    the ``03c_apply_human_labels`` skip rule.
    """
    df = df.copy()
    if labels.empty or df.empty:
        df["review_label"] = ""
        df["review_answer"] = ""
        df["reviewed"] = False
        return df
    lookup = {
        (r["model_id"], r["item_id"], r["variant"]): (
            str(r["label"]),
            _clean_letter(r.get("human_answer")),
            str(r["gen_text_sha256"]) if pd.notna(r.get("gen_text_sha256")) else "",
        )
        for _, r in labels.iterrows()
        if pd.notna(r.get("label"))
    }
    row_shas = (
        df["gen_text_sha256"].fillna("").astype(str)
        if "gen_text_sha256" in df.columns
        else pd.Series("", index=df.index)
    )

    def _entry(model: str, item: str, variant: str, row_sha: str) -> tuple[str, str]:
        label, answer, label_sha = lookup.get((model, item, variant), ("", "", ""))
        if label and label_sha and row_sha and label_sha != row_sha:
            return "", ""
        return label, answer

    resolved = [
        _entry(m, i, v, s)
        for m, i, v, s in zip(df["model_id"], df["item_id"], df["variant"], row_shas)
    ]
    df["review_label"] = [label for label, _ in resolved]
    df["review_answer"] = [answer for _, answer in resolved]
    df["reviewed"] = df["review_label"].str.len() > 0
    return df


def _render_label_widget(
    model_id: str,
    item_id: str,
    variant: str,
    trace: ParseTrace,
    allowed_letters: list[str],
    gen_text: str,
) -> None:
    """
    Record a human verdict on a parse, and persist it.

    ``gen_text`` is the exact generated text the reviewer is judging; its
    fingerprint is stored with the verdict so ``03c_apply_human_labels``
    can refuse to apply the verdict to a *different* generation after a
    model re-run (see ``docs/methodology_decisions.md``, 2026-06-12
    fingerprint amendment).

    The radio offers two verdicts (no 'unsure'). When the verdict is that the
    parser was wrong — it missed an answer, or extracted the wrong letter — a
    letter picker appears so the reviewer records the answer the model actually
    gave. Stored ``label`` is canonical (``correct`` / ``wrong``); the recorded
    letter is stored in ``human_answer`` (``none`` for a confirmed non-answer).
    """
    labels = _load_labels()
    prior = labels[
        (labels.get("model_id") == model_id)
        & (labels.get("item_id") == item_id)
        & (labels.get("variant") == variant)
    ]
    prior_label = str(prior.iloc[0]["label"]) if not prior.empty else ""
    prior_answer = (
        _clean_letter(prior.iloc[0].get("human_answer")) if not prior.empty else ""
    )
    prior_note = str(prior.iloc[0].get("note", "")) if not prior.empty else ""

    # Radio keys are case-specific; ``correct_keys`` are the verdicts that mean
    # "the parser was wrong" and therefore need a true-answer letter.
    if trace.decision_letter is None:
        question = "Did the model commit to a final answer?"
        opt_keys = ["—", "no_answer", "missed"]
        display = {
            "—": "—",
            "no_answer": "No final answer",
            "missed": "Yes — the parser missed it",
        }
        correct_keys = {"missed"}
        canonical_of = {"no_answer": "correct", "missed": "wrong"}
        prior_key = {"correct": "no_answer", "wrong": "missed"}.get(prior_label, "—")
    else:
        letter = trace.decision_letter
        question = f"Is ({letter}) the model's actual final answer?"
        opt_keys = ["—", "right", "wrong"]
        display = {
            "—": "—",
            "right": f"Yes — ({letter}) is correct",
            "wrong": "No — it chose a different letter",
        }
        correct_keys = {"wrong"}
        canonical_of = {"right": "correct", "wrong": "wrong"}
        prior_key = {"correct": "right", "wrong": "wrong"}.get(prior_label, "—")

    st.markdown("**Your verdict on this parse**")
    if not prior.empty:
        saved = display.get(prior_key, prior_label)
        if prior_answer:
            saved += f" → ({prior_answer})"
        st.caption(f"Saved: **{saved}**")

    choice = st.radio(
        question,
        opt_keys,
        index=opt_keys.index(prior_key) if prior_key in opt_keys else 0,
        format_func=lambda o: display[o],
        key=f"lbl_{model_id}_{item_id}_{variant}",
    )

    corrected = ""
    if choice in correct_keys:
        letters = list(allowed_letters)
        idx = letters.index(prior_answer) if prior_answer in letters else 0
        corrected = st.selectbox(
            "Which letter did the model actually choose?",
            letters,
            index=idx,
            format_func=lambda c: f"({c})",
            key=f"corr_{model_id}_{item_id}_{variant}",
        )

    note = st.text_input(
        "Note (optional)",
        value=prior_note if prior_note and prior_note != "nan" else "",
        key=f"note_{model_id}_{item_id}_{variant}",
    )

    if st.button("Save verdict", key=f"save_{model_id}_{item_id}_{variant}"):
        if choice == "—":
            st.warning("Pick a verdict before saving.")
            return
        if choice == "no_answer":
            human_answer = "none"
        elif choice in correct_keys:
            human_answer = corrected
        else:  # "right"
            human_answer = trace.decision_letter or ""
        _save_label(
            {
                "model_id": model_id,
                "item_id": item_id,
                "variant": variant,
                "parsed_letter": trace.decision_letter or "",
                "status": trace.status,
                "label": canonical_of[choice],
                "human_answer": human_answer,
                "note": note,
                "gen_text_sha256": text_fingerprint(gen_text),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        shown = f"({human_answer})" if human_answer != "none" else "no final answer"
        st.success(f"Saved: {shown} for {item_id}.")


# ── cross-regime coherence ───────────────────────────────────────────────────


def _cross_regime_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (item, model, CoT) with each regime's predicted index and
    whether the verbalized choice agrees with the logprob-argmax choices.
    """
    keys = ["item_id", "model_id", "cot_condition"]
    if "source" in df.columns:
        keys = ["source", *keys]
    piv = (
        df.pivot_table(
            index=keys, columns="regime", values="predicted_index", aggfunc="first"
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    for regime in ("verbalized_fc", "raw_logprob", "dc_pmi"):
        if regime not in piv.columns:
            piv[regime] = np.nan

    meta_cols = [c for c in ["inference_family", "validity"] if c in df.columns]
    meta = df.drop_duplicates(subset=keys)[keys + meta_cols]
    out = piv.merge(meta, on=keys, how="left")

    def _agree(a: object, b: object) -> float:
        if pd.isna(a) or pd.isna(b):
            return float("nan")
        return float(int(a) == int(b))

    out["verb_vs_raw"] = out.apply(
        lambda r: _agree(r["verbalized_fc"], r["raw_logprob"]), axis=1
    )
    out["verb_vs_dcpmi"] = out.apply(
        lambda r: _agree(r["verbalized_fc"], r["dc_pmi"]), axis=1
    )
    return out


def _render_cross_regime_note(
    item_id: str, model_id: str, cot_condition: object, source: str = DEFAULT_SOURCE
) -> None:
    """
    Show, for one (source, item, model, CoT), the choice each regime made and
    whether the verbalized parse agrees with the logprob-argmax choices.

    Reads the full (unfiltered) responses so the note is independent of the
    Item Browser's sidebar/quick filters.
    """
    responses = _load_responses()
    same = responses[
        (responses["item_id"] == item_id)
        & (responses["model_id"] == model_id)
        & (responses["cot_condition"] == cot_condition)
    ]
    if "source" in same.columns:
        same = same[same["source"] == source]
    if same.empty:
        return

    def _letter(regime: str) -> str | None:
        sub = same[same["regime"] == regime]
        if sub.empty:
            return None
        idx = sub.iloc[0].get("predicted_index")
        return _OPTION_LETTERS[int(idx)] if pd.notna(idx) else None

    verb, raw, dcpmi = _letter("verbalized_fc"), _letter("raw_logprob"), _letter("dc_pmi")
    if raw is None and dcpmi is None:
        return

    def _fmt(letter: str | None) -> str:
        return f"({letter})" if letter else "—"

    st.markdown("**Cross-regime choice**")
    st.markdown(f"- Verbalized FC: `{_fmt(verb)}`")
    st.markdown(f"- Raw logprob: `{_fmt(raw)}`")
    st.markdown(f"- DC-PMI: `{_fmt(dcpmi)}`")
    if verb is not None and (raw is not None or dcpmi is not None):
        agree = (raw is None or verb == raw) and (dcpmi is None or verb == dcpmi)
        if agree:
            st.markdown(
                _pill("Agrees with logprob scoring", SYS_GREEN),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                _pill("Disagrees with logprob scoring", SYS_AMBER),
                unsafe_allow_html=True,
            )
            st.caption("Possible parse error or a genuine regime divergence.")


# ── parse-audit frame (re-parse every generation for a triage sweep) ─────────


@st.cache_data
def _build_audit_frame(
    model_sources: tuple[tuple[str, str], ...], variants: tuple[str, ...]
) -> pd.DataFrame:
    """
    Re-parse every stored generation for the given (source, model) pairs and
    return a tidy audit frame. One row per (source, model, item, variant), with
    the live parse status, correctness, and a flag for any drift from the stored
    ``parsed_index``.

    Cached on (model_sources, variants) so the sweep is computed once per
    selection.
    """
    stimuli = _load_stimuli()
    n_conc = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))
    correct = dict(zip(stimuli["item_id"], stimuli["correct_answer_index"]))

    rows: list[dict] = []
    for source, model_id in model_sources:
        gens = _load_generations(model_id, source)
        if gens.empty or "item_id" not in gens.columns:
            continue
        table_lookup = _responses_parse_lookup(source)
        for _, g in gens.iterrows():
            variant = str(g.get("variant", "full"))
            if variant not in variants:
                continue
            item_id = str(g["item_id"])
            n = int(n_conc.get(item_id, 5))
            text = g.get("generated_text", "") or ""
            trace = _reparse(text, n, g.get("finish_reason"))
            correct_idx = correct.get(item_id)
            # Drift = the parser-only baseline (phase1_responses.csv) disagrees
            # with the live parser, so rebuilding that CSV clears it. We compare
            # against the analysis table, not the runner's generation-time
            # ``parsed_index`` (which freezes an old parser and can never be
            # reconciled by a rebuild). The comparison is gated on the table
            # row's ``gen_text_sha256``: only the generation that actually backs
            # the row counts, so a superseded duplicate (e.g. a truncated twin
            # the aggregator dropped) is not flagged as phantom drift.
            cot_condition = _VARIANT_TO_COT.get(variant)
            table_index, table_sha = table_lookup.get(
                (model_id, item_id, str(cot_condition)), (None, None)
            )
            decision = trace.decision_index
            gen_sha = text_fingerprint(text)
            is_table_generation = table_sha is None or gen_sha == table_sha
            stored_val = table_index if is_table_generation else decision
            drift = is_table_generation and stored_val != decision
            rows.append(
                {
                    "source": source,
                    "model_id": model_id,
                    "item_id": item_id,
                    "variant": variant,
                    "inference_family": g.get("inference_family"),
                    "validity": g.get("validity"),
                    "finish_reason": g.get("finish_reason"),
                    "status": trace.status,
                    "parsed_letter": trace.decision_letter,
                    "decision_index": decision,
                    "correct_answer_index": correct_idx,
                    "correct": (
                        None
                        if decision is None or correct_idx is None
                        else int(decision) == int(correct_idx)
                    ),
                    "table_index": stored_val,
                    "drift": drift,
                    "gen_text_sha256": gen_sha,
                    "text_tail": " ".join(str(text).split())[-160:],
                }
            )
    return pd.DataFrame(rows)


# ─── sidebar ──────────────────────────────────────────────────────────────────


def _sidebar_filters(responses: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filters and return the filtered response DataFrame."""
    st.sidebar.title("Filters")

    has_source = "source" in responses.columns
    all_sources = (
        sorted(responses["source"].dropna().unique()) if has_source else []
    )
    if _public_mode():
        # Supervisors get the canonical bucket only — no folder choice. Falls
        # back to whatever exists so a deployment that ships a single source
        # (the intended setup) and a local preview both behave.
        sel_sources = (
            [DEFAULT_SOURCE] if DEFAULT_SOURCE in all_sources else all_sources
        )
    elif len(all_sources) > 1:
        st.sidebar.markdown("##### Result source")
        # Default to the canonical bucket only: mixing buckets duplicates every
        # (model, item) pair and would let the parse-audit queue serve the
        # 256-token twin of a generation for labelling.
        default_sources = (
            [DEFAULT_SOURCE] if DEFAULT_SOURCE in all_sources else all_sources
        )
        sel_sources = st.sidebar.multiselect(
            "Source (folder)",
            all_sources,
            default=default_sources,
            help="raw-tok1024 (canonical 1024-token runs) vs raw (256-token "
            "robustness runs) vs raw-cpu (earlier CPU runs).",
        )
    else:
        sel_sources = all_sources

    st.sidebar.markdown("##### Model & regime")
    all_models = sorted(responses["model_id"].dropna().unique())
    sel_models = st.sidebar.multiselect(
        "Model", all_models, default=all_models, format_func=_short_model
    )
    all_regimes = sorted(responses["regime"].dropna().unique())
    sel_regimes = st.sidebar.multiselect(
        "Regime",
        all_regimes,
        default=all_regimes,
        format_func=lambda r: REGIME_LABELS.get(r, r),
    )
    all_cot = sorted(responses["cot_condition"].dropna().unique())
    sel_cot = st.sidebar.multiselect(
        "CoT condition",
        all_cot,
        default=all_cot,
        format_func=lambda c: COT_LABELS.get(c, c),
    )

    st.sidebar.markdown("##### Item properties")
    all_families = sorted(responses["inference_family"].dropna().unique())
    sel_families = st.sidebar.multiselect(
        "Inference family",
        all_families,
        default=all_families,
        format_func=lambda f: FAMILY_LABELS.get(f, f),
    )
    all_validity = sorted(responses["validity"].dropna().unique())
    sel_validity = st.sidebar.multiselect("Validity", all_validity, default=all_validity)
    locking = st.sidebar.radio(
        "Locking config", ["All", "Locking only", "Non-locking only"]
    )

    mask = (
        responses["model_id"].isin(sel_models)
        & responses["regime"].isin(sel_regimes)
        & responses["cot_condition"].isin(sel_cot)
        & responses["inference_family"].isin(sel_families)
        & responses["validity"].isin(sel_validity)
    )
    if has_source:
        mask &= responses["source"].isin(sel_sources)
    if locking == "Locking only":
        mask &= responses["is_locking"].fillna(False).astype(bool)
    elif locking == "Non-locking only":
        mask &= ~responses["is_locking"].fillna(False).astype(bool)

    return responses[mask].copy()


# ─── Tab 1: Overview ──────────────────────────────────────────────────────────


# Friendly display names for the Exp-2 overview columns (the six the
# supervisor asked for, plus coverage). Keep keys in sync with
# ``src/20_exp2_model_overview.py``.
_EXP2_OVERVIEW_DISPLAY: dict[str, str] = {
    "model_short": "Model",
    "regime_label": "Regime",
    "pct_correct_all": "% all (36)",
    "pct_correct_valid": "% valid (18)",
    "pct_correct_invalid": "% invalid (18)",
    "pct_correct_invalid_locking": "% invalid · locking (10)",
    "pct_correct_invalid_nonlocking": "% invalid · non-locking (8)",
    "locking_accuracy_gap": "Locking gap (lock − non-lock)",
    "answer_rate_all": "Answer rate",
}
_EXP2_PCT_COLS = [
    "pct_correct_all",
    "pct_correct_valid",
    "pct_correct_invalid",
    "pct_correct_invalid_locking",
    "pct_correct_invalid_nonlocking",
    "answer_rate_all",
]


def _tab_model_overview(df: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    """
    Per-model Experiment-2 overview: the supervisor's triage table (% correct
    overall / valid / invalid / locking / non-locking, plus the locking gap),
    one row per LLM, with a regime toggle and two grouping plots.

    Backed by ``compute_exp2_overview`` in ``src/20_exp2_model_overview.py`` so
    the dashboard and the CSV table (``table19_exp2_model_overview.csv``) are
    guaranteed to agree.
    """
    if df.empty:
        st.info("No data matches the current filters.")
        return

    st.subheader("Experiment 2 — per-model overview")
    st.caption(
        "18 invalid + 18 valid inferences. Percentages use a fixed denominator "
        "(parse failures count as incorrect); see the *Answer rate* column for "
        "coverage. A **negative locking gap** is the human-like bias direction "
        "(worse on locking-property items)."
    )

    work = df.copy()
    # One source at a time, else (model, regime) rows collide across runs.
    if "source" in work.columns and work["source"].nunique() > 1:
        sources = sorted(work["source"].unique())
        chosen = st.radio(
            "Source", sources, horizontal=True, key="exp2_overview_source"
        )
        work = work[work["source"] == chosen]

    cot_present = sorted(work.get("cot_condition", pd.Series(["no_cot"])).dropna().unique())
    cot_choice = "no_cot"
    if "cot" in cot_present and "no_cot" in cot_present:
        cot_label = st.radio(
            "CoT condition",
            ["No CoT", "CoT"],
            horizontal=True,
            key="exp2_overview_cot",
        )
        cot_choice = "cot" if cot_label == "CoT" else "no_cot"

    overview = compute_exp2_overview(work, stimuli, cot_condition=cot_choice)
    if overview.empty:
        st.info("No Experiment-2 responses for the current selection.")
        return

    regime_mode = st.radio(
        "Scoring regime",
        ["Native (per model type)", "Verbalized FC", "Raw logprob", "DC-PMI"],
        horizontal=True,
        key="exp2_overview_regime",
        help=(
            "Native = verbalized free-choice for instruct/chat models, raw "
            "log-prob for base models (the project's headline read-out). The "
            "other options force a single regime across all models."
        ),
    )
    regime_map = {
        "Verbalized FC": "verbalized_fc",
        "Raw logprob": "raw_logprob",
        "DC-PMI": "dc_pmi",
    }
    if regime_mode == "Native (per model type)":
        view = overview[overview["is_native_regime"]].copy()
    else:
        view = overview[overview["regime"] == regime_map[regime_mode]].copy()
    if view.empty:
        st.info(f"No rows for regime selection “{regime_mode}”.")
        return

    view["model_short"] = view["model_id"].map(_short_model)
    view["regime_label"] = view["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    view = view.sort_values("locking_accuracy_gap", na_position="last")

    # ── Formatted table (Styler: percentages + diverging colour on the gap) ──
    disp = view[list(_EXP2_OVERVIEW_DISPLAY)].rename(columns=_EXP2_OVERVIEW_DISPLAY)
    pct_labels = [_EXP2_OVERVIEW_DISPLAY[c] for c in _EXP2_PCT_COLS]
    gap_label = _EXP2_OVERVIEW_DISPLAY["locking_accuracy_gap"]
    styler = (
        disp.style.format({c: "{:.0%}" for c in pct_labels} | {gap_label: "{:+.0%}"})
        .background_gradient(
            cmap="RdYlGn_r", subset=[gap_label], vmin=-1.0, vmax=1.0
        )
    )
    st.dataframe(styler, hide_index=True, use_container_width=True)

    st.download_button(
        "Download overview CSV (all regimes, this source/CoT)",
        data=overview.to_csv(index=False).encode("utf-8"),
        file_name=f"exp2_model_overview_{cot_choice}.csv",
        mime="text/csv",
        key="exp2_overview_download",
    )

    # ── Plot 1: diverging locking-gap bars (the H1 headline per model) ──
    st.markdown("##### Locking-property bias per model")
    bars = view.dropna(subset=["locking_accuracy_gap"]).copy()
    bars["bias_dir"] = np.where(
        bars["locking_accuracy_gap"] < 0, "Human-like (worse on locking)", "No bias / reverse"
    )
    fig_gap = px.bar(
        bars,
        x="locking_accuracy_gap",
        y="model_short",
        orientation="h",
        color="bias_dir",
        color_discrete_map={
            "Human-like (worse on locking)": SYS_RED,
            "No bias / reverse": SYS_GRAY,
        },
        labels={
            "locking_accuracy_gap": "Accuracy gap (locking − non-locking)",
            "model_short": "",
            "bias_dir": "",
        },
        height=max(360, 20 * len(bars)),
    )
    fig_gap.add_vline(x=0, line_color=INK, line_width=1)
    fig_gap.update_layout(xaxis_tickformat="+.0%")
    _style_fig(fig_gap)
    st.plotly_chart(fig_gap, use_container_width=True)

    # ── Plot 2: valid vs invalid accuracy (the grouping scatter) ──
    st.markdown("##### Grouping view — accuracy on valid vs invalid")
    st.caption(
        "Each point is one model. The bottom-right-style cluster the supervisor "
        "noted — high invalid accuracy, ~0 valid accuracy — sits at the top-left "
        "here (x≈0, y≈1): models that effectively always answer “nothing follows”."
    )
    fig_sc = px.scatter(
        view,
        x="pct_correct_valid",
        y="pct_correct_invalid",
        hover_name="model_short",
        text="model_short",
        labels={
            "pct_correct_valid": "% correct on valid (18)",
            "pct_correct_invalid": "% correct on invalid (18)",
        },
        height=560,
    )
    fig_sc.update_traces(textposition="top center", textfont_size=8, marker_size=10)
    fig_sc.update_layout(
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        xaxis_range=[-0.05, 1.05],
        yaxis_range=[-0.05, 1.05],
    )
    _style_fig(fig_sc)
    st.plotly_chart(fig_sc, use_container_width=True)


def _tab_overview(df: pd.DataFrame, human_agg: pd.DataFrame) -> None:
    if df.empty:
        st.info("No data matches the current filters.")
        return

    valid_rows = df.dropna(subset=["correct_bool"])
    mean_acc = valid_rows["correct_bool"].mean() if not valid_rows.empty else float("nan")
    fc_rows = df[df["regime"] == "verbalized_fc"]
    parse_rate = (
        fc_rows["predicted_index"].notna().mean() if not fc_rows.empty else float("nan")
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows shown", f"{len(df):,}")
    c2.metric("Models", df["model_id"].nunique())
    c3.metric("Mean accuracy", f"{mean_acc:.1%}" if not np.isnan(mean_acc) else "—")
    c4.metric(
        "Parse rate (Verb. FC)",
        f"{parse_rate:.1%}" if not np.isnan(parse_rate) else "—",
    )

    st.markdown("---")

    # Accuracy by model × regime × CoT
    st.subheader("Accuracy by model, regime and CoT condition")
    acc = _accuracy_table(df, ["model_id", "regime", "cot_condition"])
    acc["model_short"] = acc["model_id"].map(_short_model)
    acc["regime_label"] = acc["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    acc["cot_label"] = acc["cot_condition"].map(lambda c: COT_LABELS.get(c, c))
    acc["group"] = acc["regime_label"] + " · " + acc["cot_label"]
    acc["err_lo"] = acc["accuracy"] - acc["ci_lo"]
    acc["err_hi"] = acc["ci_hi"] - acc["accuracy"]

    fig = px.bar(
        acc,
        x="model_short",
        y="accuracy",
        color="group",
        barmode="group",
        error_y="err_hi",
        error_y_minus="err_lo",
        text=acc["accuracy"].map(lambda v: f"{v:.0%}"),
        labels={"model_short": "Model", "accuracy": "Accuracy", "group": "Regime · CoT"},
        height=440,
        color_discrete_sequence=APPLE_SEQUENCE,
    )
    fig.update_traces(textposition="outside", textfont_size=9)
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.12])
    _style_fig(fig)

    exp1 = (
        human_agg[human_agg["experiment"] == 1]
        if "experiment" in human_agg.columns
        else human_agg
    )
    for _, hr in exp1.iterrows():
        cell = str(hr.get("cell", ""))
        is_valid_cell = "valid" in cell and "invalid" not in cell
        line_color = SYS_GREEN if is_valid_cell else SYS_RED
        fig.add_hline(
            y=hr["mean_accuracy"],
            line_dash="dash",
            line_color=line_color,
            line_width=1.5,
            annotation_text=f"Human — {cell}",
            annotation_position="right",
            annotation_font_size=10,
        )

    st.plotly_chart(fig, use_container_width=True)

    # Accuracy by validity × family, faceted by model
    st.subheader("Accuracy by validity and inference family")
    acc2 = _accuracy_table(df, ["model_id", "validity", "inference_family"])
    acc2["model_short"] = acc2["model_id"].map(_short_model)
    acc2["family_label"] = acc2["inference_family"].map(lambda f: FAMILY_LABELS.get(f, f))
    acc2["err_lo"] = acc2["accuracy"] - acc2["ci_lo"]
    acc2["err_hi"] = acc2["ci_hi"] - acc2["accuracy"]

    fig2 = px.bar(
        acc2,
        x="validity",
        y="accuracy",
        color="family_label",
        facet_col="model_short",
        barmode="group",
        error_y="err_hi",
        error_y_minus="err_lo",
        labels={"validity": "Validity", "accuracy": "Accuracy", "family_label": "Family"},
        height=380,
        color_discrete_map={
            "Circle conclusion": ACCENT,
            "Point conclusion": SYS_AMBER,
        },
    )
    fig2.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.12])
    fig2.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    _style_fig(fig2)
    st.plotly_chart(fig2, use_container_width=True)

    # Parse-failure detail (verbalized FC only)
    if not fc_rows.empty:
        st.subheader("Parse-failure breakdown — verbalized FC")
        fail = fc_rows.copy()
        fail["parsed"] = fail["predicted_index"].notna()
        fail_by_model = (
            fail.groupby("model_id")["parsed"]
            .agg(n_parsed="sum", n_total="count")
            .reset_index()
        )
        fail_by_model["n_failed"] = fail_by_model["n_total"] - fail_by_model["n_parsed"]
        fail_by_model["parse_rate"] = fail_by_model["n_parsed"] / fail_by_model["n_total"]
        fail_by_model["Model"] = fail_by_model["model_id"].map(_short_model)
        fail_by_model["Parse rate"] = fail_by_model["parse_rate"].map(lambda v: f"{v:.1%}")
        st.dataframe(
            fail_by_model[["Model", "n_total", "n_parsed", "n_failed", "Parse rate"]],
            hide_index=True,
            use_container_width=False,
        )


# ─── Tab 2: Item Browser ──────────────────────────────────────────────────────


def _tab_item_browser(df: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    if df.empty:
        st.info("No data matches the current filters.")
        return

    triage = st.radio(
        "Quick filter",
        ["All", "Unparsed (verb. FC)", "Incorrect only"],
        horizontal=True,
        key="ib_triage",
        help="Narrow the table to rows worth auditing, on top of the sidebar filters.",
    )
    if triage == "Unparsed (verb. FC)":
        df = df[(df["regime"] == "verbalized_fc") & df["predicted_index"].isna()]
    elif triage == "Incorrect only":
        df = df[df["correct_bool"].eq(False)]
    df = df.reset_index(drop=True)
    if df.empty:
        st.info("No rows match the quick filter.")
        return

    display_cols = [
        c
        for c in [
            "source",
            "item_id",
            "model_id",
            "regime",
            "cot_condition",
            "inference_family",
            "validity",
            "is_locking",
            "predicted_letter",
            "correct_bool",
            "finish_reason",
            "dcpmi",
        ]
        if c in df.columns
    ]
    display_df = df[display_cols].copy().reset_index(drop=True)
    display_df["model_id"] = display_df["model_id"].map(_short_model)

    st.markdown(
        f"**{len(display_df):,} rows** match current filters. "
        "Click a row to inspect the full item output."
    )

    col_config: dict = {}
    if "correct_bool" in display_df.columns:
        col_config["correct_bool"] = st.column_config.CheckboxColumn("Correct")
    if "is_locking" in display_df.columns:
        col_config["is_locking"] = st.column_config.CheckboxColumn("Locking")
    if "dcpmi" in display_df.columns:
        col_config["dcpmi"] = st.column_config.NumberColumn("DC-PMI", format="%.3f")

    event = st.dataframe(
        display_df,
        on_select="rerun",
        selection_mode="single-row",
        use_container_width=True,
        column_config=col_config,
        height=300,
    )

    if not event.selection.rows:
        return

    row_idx = event.selection.rows[0]
    row = df.iloc[row_idx]  # original df — full model_id, all columns
    model_id = str(row["model_id"])
    item_id = str(row["item_id"])
    source = str(row["source"]) if "source" in row.index and pd.notna(
        row.get("source")
    ) else DEFAULT_SOURCE

    st.markdown("---")

    # ── item header ──────────────────────────────────────────────────────────
    item_stim = stimuli[stimuli["item_id"] == item_id]
    correct_idx = (
        int(item_stim.iloc[0]["correct_answer_index"]) if not item_stim.empty else -1
    )
    correct_letter = (
        _OPTION_LETTERS[correct_idx]
        if 0 <= correct_idx < len(_OPTION_LETTERS)
        else "?"
    )
    pred_raw = row.get("predicted_letter", None)
    pred_letter = str(pred_raw) if pd.notna(pred_raw) else None
    pred_idx_raw = row.get("predicted_index", None)
    pred_idx = int(pred_idx_raw) if pd.notna(pred_idx_raw) else None

    cb = row.get("correct_bool", None)
    if pd.isna(cb) or cb is None:
        verdict, verdict_color = "Unparsed", SYS_AMBER
    elif cb:
        verdict, verdict_color = "Correct", SYS_GREEN
    else:
        verdict, verdict_color = "Incorrect", SYS_RED

    h_col, v_col = st.columns([3, 1])
    with h_col:
        st.subheader(
            f"{item_id}  ·  {_short_model(model_id)}  ·  "
            f"{REGIME_LABELS.get(str(row['regime']), str(row['regime']))} "
            f"({COT_LABELS.get(str(row.get('cot_condition', '')), str(row.get('cot_condition', '')))})"
        )
    with v_col:
        st.markdown(
            f"<div style='text-align:right;margin-top:0.55rem'>"
            f"{_pill(verdict, verdict_color)}</div>",
            unsafe_allow_html=True,
        )

    # ── two-column layout: problem | response metadata ────────────────────────
    prob_col, meta_col = st.columns([3, 2])

    with prob_col:
        with st.container(border=True):
            fam = FAMILY_LABELS.get(str(row["inference_family"]), str(row["inference_family"]))
            valid_tag = str(row["validity"]).capitalize()
            lock_tag = " · locking" if row.get("is_locking") else ""
            st.caption(f"{fam} · {valid_tag}{lock_tag}")
            if not item_stim.empty:
                _render_problem(item_stim.iloc[0], pred_idx, correct_idx)
            else:
                st.info("Stimulus text not found in stimuli CSV.")

    with meta_col:
        with st.container(border=True):
            st.markdown("**Response metadata**")
            st.markdown(f"- Problem: `{row.get('problem_number', '—')}`")
            st.markdown(
                f"- Predicted: `({pred_letter})` " if pred_letter else "- Predicted: `(not parsed)`"
            )
            st.markdown(
                f"- Correct: `({correct_letter})` "
                f"{item_stim.iloc[0].get('correct_answer_text', '') if not item_stim.empty else ''}"
            )
            st.markdown(f"- Finish reason: `{row.get('finish_reason', '—')}`")
            dcpmi = row.get("dcpmi", None)
            if pd.notna(dcpmi):
                st.markdown(f"- DC-PMI: `{dcpmi:.4f}`")
            lp_full = row.get("logprob_full", None)
            if pd.notna(lp_full):
                st.markdown(f"- log P (full): `{lp_full:.4f}`")
            lp_base = row.get("logprob_baseline", None)
            if pd.notna(lp_base):
                st.markdown(f"- log P (baseline): `{lp_base:.4f}`")

            _render_cross_regime_note(
                item_id, model_id, row.get("cot_condition"), source
            )

    # ── model output + glass-box parse audit (verbalized_fc only) ─────────────
    if str(row["regime"]) == "verbalized_fc":
        cot_cond = str(row.get("cot_condition", "no_cot"))
        variant = "full_cot" if cot_cond == "cot" else "full"
        gens = _load_generations(model_id, source)

        if gens.empty:
            st.info("No generations file available for this model.")
        else:
            if "variant" in gens.columns:
                gen_match = gens[
                    (gens["item_id"] == item_id) & (gens["variant"] == variant)
                ]
            else:
                gen_match = gens[gens["item_id"] == item_id]

            if gen_match.empty:
                st.info(f"No generation record for item `{item_id}` / variant `{variant}`.")
            else:
                gr = gen_match.iloc[0]
                text = gr.get("generated_text", "") or ""
                n_conc_raw = row.get("n_conclusions", 5)
                n_conc = int(n_conc_raw) if pd.notna(n_conc_raw) else 5
                trace = _reparse(text, n_conc, gr.get("finish_reason"))

                gb_col, lbl_col = st.columns([3, 2])
                with gb_col:
                    st.markdown("**Model output — parse audit**")
                    st.caption(
                        "Highlight: green = the marker the parser committed to; "
                        "amber = competing allowed markers (the source of ambiguity)."
                    )
                    _render_glassbox(text, trace)

                    stored_raw = gr.get("parsed_letter")
                    stored_letter = str(stored_raw) if pd.notna(stored_raw) else None
                    if trace.decision_letter != stored_letter:
                        st.warning(
                            f"Drift: live re-parse gives "
                            f"`({trace.decision_letter})` but the stored "
                            f"`parsed_letter` is `({stored_letter})`. The parser "
                            "changed since this run — rebuild "
                            "`phase1_responses.csv` to refresh."
                        )

                    with st.expander("Raw text · prompt · sampling", expanded=False):
                        st.text_area(
                            "raw",
                            value=text if text else "(empty — no output generated)",
                            height=200,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"raw_{source}_{model_id}_{item_id}_{variant}",
                        )
                        st.markdown("**Prompt**")
                        st.text(gr.get("prompt", "(not stored)"))
                        params = gr.get("sampling_params")
                        if isinstance(params, dict) and params:
                            st.markdown("**Sampling parameters**")
                            st.dataframe(
                                pd.DataFrame(
                                    params.items(), columns=["Parameter", "Value"]
                                ),
                                hide_index=True,
                                use_container_width=False,
                            )
                with lbl_col:
                    with st.container(border=True):
                        _render_label_widget(
                            model_id, item_id, variant, trace,
                            get_option_letters(n_conc), text,
                        )
    else:
        st.caption(
            f"Regime `{row['regime']}` uses logprob scoring — "
            "no free-form generation text. Candidate scores shown below."
        )

    # ── candidate logprob chart ───────────────────────────────────────────────
    scores_df = _load_scores(model_id, source)
    if not scores_df.empty and "item_id" in scores_df.columns:
        if "variant" in scores_df.columns:
            item_sc = scores_df[
                (scores_df["item_id"] == item_id) & (scores_df["variant"] == "full")
            ]
        else:
            item_sc = scores_df[scores_df["item_id"] == item_id]

        if not item_sc.empty and "sequence_logprob" in item_sc.columns:
            item_sc = item_sc.copy().sort_values("candidate_index")
            item_sc["option"] = item_sc["candidate_index"].apply(
                lambda i: f"({_OPTION_LETTERS[int(i)]})"
                if pd.notna(i) and int(i) < len(_OPTION_LETTERS)
                else "?"
            )
            item_sc["is_correct"] = item_sc["candidate_index"].apply(
                lambda i: int(i) == correct_idx if pd.notna(i) else False
            )
            if "candidate_text" in item_sc.columns:
                item_sc["bar_label"] = (
                    item_sc["option"] + "  " + item_sc["candidate_text"].str[:60]
                )
            else:
                item_sc["bar_label"] = item_sc["option"]

            st.markdown("**Candidate log-probabilities** (green = correct answer)")
            fig_lp = px.bar(
                item_sc,
                x="sequence_logprob",
                y="bar_label",
                orientation="h",
                color="is_correct",
                color_discrete_map={True: SYS_GREEN, False: "#c7c7cc"},
                labels={"sequence_logprob": "log P(candidate)", "bar_label": ""},
                height=max(220, 55 * len(item_sc)),
            )
            fig_lp.update_layout(showlegend=False, yaxis_autorange="reversed")
            _style_fig(fig_lp, ygrid=False, xgrid=True)
            st.plotly_chart(fig_lp, use_container_width=True)
    elif str(row["regime"]) != "verbalized_fc":
        st.info("No scores file available for this model.")


# ─── Tab: Parse Audit ─────────────────────────────────────────────────────────


def _cot_variants(df: pd.DataFrame) -> tuple[str, ...]:
    """Map the CoT conditions present in ``df`` to generation variant names."""
    mapping = {"no_cot": "full", "cot": "full_cot"}
    return tuple(
        mapping[c] for c in df["cot_condition"].dropna().unique() if c in mapping
    )


def _model_source_pairs(df: pd.DataFrame) -> tuple[tuple[str, str], ...]:
    """Distinct (source, model_id) pairs in ``df`` — the unit the audit builds on."""
    if "source" in df.columns:
        pairs = {
            (str(s), str(m))
            for s, m in zip(df["source"], df["model_id"])
            if pd.notna(m) and pd.notna(s)
        }
    else:
        pairs = {(DEFAULT_SOURCE, str(m)) for m in df["model_id"].dropna()}
    return tuple(sorted(pairs))


def _resolve_source(model_id: str) -> str:
    """Source whose raw dir actually contains this model (else the default)."""
    slug = _model_slug(model_id)
    for source, cfg in SOURCES.items():
        if (cfg["dir"] / slug).exists():
            return source
    return DEFAULT_SOURCE


def _audit_outcome(status: str) -> str:
    """Collapse a parse status into committed / ambiguous / unparsed."""
    if status in ("tier1_commit", "answer_first_commit", "tier2_commit"):
        return "committed"
    if status in ("tier1_ambiguous", "tier2_ambiguous"):
        return "ambiguous"
    return "unparsed"


def _render_audit_summary(audit: pd.DataFrame) -> None:
    n = len(audit)
    committed = int(audit["decision_index"].notna().sum())
    review = int(audit["status"].isin(REVIEW_STATUSES).sum())
    drift = int(audit["drift"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Generations", f"{n:,}")
    c2.metric("Committed", f"{committed / n:.1%}" if n else "—")
    c3.metric("Need review", f"{review:,}")
    c4.metric("Parser drift", f"{drift:,}")
    if drift:
        st.warning(
            f"{drift} row(s) in `phase1_responses.csv` disagree with the current "
            "parser. Rebuild it (`python -m src.03_compute_phase1_responses`), then "
            "re-apply labels (`python -m src.03c_apply_human_labels`)."
        )


def _render_status_chart(audit: pd.DataFrame) -> None:
    tmp = audit.assign(model_short=audit["model_id"].map(_short_model))
    # Disambiguate the same model run on both sources.
    if "source" in tmp.columns and tmp["source"].nunique() > 1:
        tmp["model_short"] = tmp["model_short"] + " · " + tmp["source"].astype(str)
    counts = (
        tmp.groupby(["model_short", "status"]).size().reset_index(name="n")
    )
    counts["Status"] = counts["status"].map(lambda s: PARSE_STATUS_LABELS.get(s, s))
    # Key by the same fallback as the Status column above, so a status present
    # in _STATUS_COLOR but (transiently) missing from PARSE_STATUS_LABELS — e.g.
    # a hot-reload that refreshed this module but not src.llm.parse — degrades to
    # the raw status string instead of raising KeyError.
    color_map = {PARSE_STATUS_LABELS.get(s, s): c for s, c in _STATUS_COLOR.items()}
    fig = px.bar(
        counts,
        x="model_short",
        y="n",
        color="Status",
        color_discrete_map=color_map,
        labels={"model_short": "Model", "n": "Generations"},
        height=380,
    )
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)


def _render_finish_matrix(audit: pd.DataFrame) -> None:
    tmp = audit.copy()
    tmp["Outcome"] = tmp["status"].map(_audit_outcome)
    tmp["finish_reason"] = tmp["finish_reason"].fillna("(none)").astype(str)
    matrix = pd.crosstab(tmp["finish_reason"], tmp["Outcome"])
    st.dataframe(matrix, use_container_width=True)
    st.caption(
        "Truncated generations (`max_new_tokens`) that still 'committed' are the "
        "false-positive danger zone; the runner disables the Tier-2 fallback there."
    )


def _render_audit_detail(audit_row: pd.Series, stimuli: pd.DataFrame) -> None:
    model_id = str(audit_row["model_id"])
    item_id = str(audit_row["item_id"])
    variant = str(audit_row["variant"])
    source = (
        str(audit_row["source"])
        if "source" in audit_row.index and pd.notna(audit_row.get("source"))
        else DEFAULT_SOURCE
    )
    gens = _load_generations(model_id, source)
    if gens.empty:
        st.info("No generations file for this model.")
        return
    match = gens[(gens["item_id"] == item_id) & (gens.get("variant") == variant)]
    if match.empty:
        st.info("Generation record not found.")
        return
    gr = match.iloc[0]
    text = gr.get("generated_text", "") or ""
    stim = stimuli[stimuli["item_id"] == item_id]
    n_conc = int(stim.iloc[0]["n_conclusions"]) if not stim.empty else 5
    trace = _reparse(text, n_conc, gr.get("finish_reason"))

    st.markdown(f"#### {item_id}  ·  {_short_model(model_id)}  ·  `{variant}`")
    gb_col, lbl_col = st.columns([3, 2])
    with gb_col:
        _render_glassbox(text, trace)
    with lbl_col:
        with st.container(border=True):
            _render_label_widget(
                model_id, item_id, variant, trace, get_option_letters(n_conc), text
            )


def _review_display(label: str, answer: str) -> str:
    """Compact 'Reviewed' cell: '' if unreviewed, else the verdict (+ letter)."""
    if not label:
        return ""
    if label == "correct":
        return "verified"
    answer = _clean_letter(answer)
    return f"corrected → ({answer})" if answer else "corrected"


def _worklist_join(audit: pd.DataFrame, worklist: pd.DataFrame) -> pd.DataFrame:
    """Restrict the audit frame to rows present in the sampling worklist."""
    keys = worklist[["model_id", "item_id", "variant"]].drop_duplicates()
    merged = audit.merge(keys, on=["model_id", "item_id", "variant"], how="inner")
    return merged.reset_index(drop=True)


def _render_worklist_coverage(worklist: pd.DataFrame) -> None:
    """Per-model labeling progress against the statistically-sampled worklist."""
    wl = _attach_review_state(worklist, _load_labels())
    total = len(wl)
    done = int(wl["reviewed"].sum())
    st.progress(
        done / total if total else 0.0,
        text=f"Worklist labeled: {done}/{total}"
        + (f"  ({done / total:.0%})" if total else ""),
    )
    wl["Model"] = wl["model_id"].map(_short_model)
    rows = []
    for model, sub in wl.groupby("Model"):
        succ = sub[sub["worklist_reason"] == "precision_sample"]
        fail = sub[sub["worklist_reason"] == "failure_census"]
        rows.append(
            {
                "Model": model,
                "Successes labeled": f"{int(succ['reviewed'].sum())}/{len(succ)}",
                "Failures labeled": f"{int(fail['reviewed'].sum())}/{len(fail)}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_triage(audit: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    audit = _attach_review_state(audit, _load_labels())
    worklist = _load_worklist()

    scope = st.radio(
        "Scope",
        ["Worklist (sampled)", "All generations"],
        index=0 if not worklist.empty else 1,
        horizontal=True,
        key="audit_scope",
        help="Worklist = the statistically-sampled set to label (failures "
        "censused + per-model success sample). Label this set to keep the "
        "precision guarantee.",
    )
    if scope == "Worklist (sampled)" and worklist.empty:
        st.info(
            "No worklist found — run `python -m src.03b_sample_parse_audit` to "
            "generate one. Showing all generations instead."
        )
        scope = "All generations"

    if scope == "Worklist (sampled)":
        _render_worklist_coverage(worklist)
        audit = _worklist_join(audit, worklist)

    review_filter = st.radio(
        "Review state",
        ["All", "Unreviewed only", "Reviewed only"],
        horizontal=True,
        key="audit_review_filter",
        help="Hide rows you have already judged so you don't re-verify them.",
    )

    if scope == "All generations":
        statuses = st.multiselect(
            "Statuses to review",
            list(PARSE_STATUS_LABELS),
            default=list(REVIEW_STATUSES),
            format_func=lambda s: PARSE_STATUS_LABELS.get(s, s),
            key="audit_status",
        )
        matched = audit[audit["status"].isin(statuses)]
    else:
        matched = audit

    n_reviewed = int(matched["reviewed"].sum())
    sub = matched
    if review_filter == "Unreviewed only":
        sub = matched[~matched["reviewed"]]
    elif review_filter == "Reviewed only":
        sub = matched[matched["reviewed"]]
    sub = sub.reset_index(drop=True)

    st.markdown(
        f"**{len(sub):,}** shown  ·  {n_reviewed:,} of {len(matched):,} "
        "already reviewed."
    )
    if sub.empty:
        st.caption("Nothing to review here — try a different filter.")
        return

    disp = sub.copy()
    disp["Model"] = disp["model_id"].map(_short_model)
    disp["Status"] = disp["status"].map(lambda s: PARSE_STATUS_LABELS.get(s, s))
    disp["Reviewed"] = [
        _review_display(lab, ans)
        for lab, ans in zip(disp["review_label"], disp["review_answer"])
    ]
    if "source" in disp.columns:
        disp["Source"] = disp["source"]
    cols = [
        "Reviewed", "Source", "Model", "item_id", "variant", "Status",
        "parsed_letter", "finish_reason", "correct", "drift", "text_tail",
    ]
    event = st.dataframe(
        disp[[c for c in cols if c in disp.columns]],
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        use_container_width=True,
        height=300,
        column_config={
            "Reviewed": st.column_config.TextColumn(
                "Reviewed", width="small", help="Your saved verdict for this row."
            ),
            "correct": st.column_config.CheckboxColumn("Correct"),
            "drift": st.column_config.CheckboxColumn("Drift"),
            "text_tail": st.column_config.TextColumn("Text tail (last 160 chars)", width="large"),
        },
    )
    if not event.selection.rows:
        st.caption("Select a row to open the glass-box parse view and record a verdict.")
        return
    sel = event.selection.rows[0]
    if sel >= len(sub):
        # The previously selected row dropped out (e.g. just reviewed and the
        # "Unreviewed only" filter is active). Ask for a fresh pick.
        st.caption("Selection cleared after the table updated — pick a row again.")
        return
    st.markdown("---")
    _render_audit_detail(sub.iloc[sel], stimuli)


def _render_audit_cross_regime(df: pd.DataFrame) -> None:
    xr = _cross_regime_table(df)
    comparable = xr[xr["verb_vs_raw"].notna()]
    if comparable.empty:
        st.info(
            "No items have both a parsed verbalized response and a raw-logprob "
            "score under the current filters."
        )
        return

    agree_rate = float(comparable["verb_vs_raw"].astype(float).mean())
    c1, c2 = st.columns(2)
    c1.metric(
        "Verbalized vs raw-logprob agreement",
        f"{agree_rate:.1%}",
        help="Among items where the verbalized response parsed and a logprob score exists.",
    )
    c2.metric("Comparable items", f"{len(comparable):,}")

    disagree = comparable[comparable["verb_vs_raw"].astype(float) == 0.0].copy()
    if disagree.empty:
        st.caption("No verbalized/logprob disagreements under the current filters.")
        return

    def _letter(idx: object) -> str:
        return f"({_OPTION_LETTERS[int(idx)]})" if pd.notna(idx) else "—"

    disagree["Model"] = disagree["model_id"].map(_short_model)
    disagree["Verbalized"] = disagree["verbalized_fc"].map(_letter)
    disagree["Raw logprob"] = disagree["raw_logprob"].map(_letter)
    disagree["DC-PMI"] = disagree["dc_pmi"].map(_letter)
    st.markdown(f"**{len(disagree):,}** item(s) where the verbalized parse and "
                "logprob choice disagree:")
    show = [
        c for c in ["Model", "item_id", "cot_condition", "inference_family",
                    "validity", "Verbalized", "Raw logprob", "DC-PMI"]
        if c in disagree.columns
    ]
    st.dataframe(disagree[show], hide_index=True, use_container_width=True)


def _render_labels_panel() -> None:
    labels = _load_labels()
    st.metric("Saved parse labels", len(labels))
    if labels.empty:
        st.caption(
            "No labels yet. Open an item (Item Browser or the triage table above) "
            "and save a verdict — labels are written to "
            "`results/parse_audit/parse_audit_labels.csv`."
        )
        return
    st.download_button(
        "Download labels CSV",
        labels.to_csv(index=False).encode("utf-8"),
        file_name="parse_audit_labels.csv",
        mime="text/csv",
        key="dl_labels",
    )
    st.dataframe(labels, hide_index=True, use_container_width=True)


# ── Rapid Review: fast one-by-one parse auditing (st.fragment-isolated) ───────


def _rr_record(label: str, human_answer: str) -> None:
    """Save a verdict for the current rapid-review item and advance the cursor."""
    cur = st.session_state.get("rr_current")
    if cur is None:
        return
    model_id, item_id, variant, status, decision_letter, gen_sha = cur
    _save_label(
        {
            "model_id": model_id,
            "item_id": item_id,
            "variant": variant,
            "parsed_letter": decision_letter or "",
            "status": status,
            "label": label,
            "human_answer": human_answer,
            "note": "",
            "gen_text_sha256": gen_sha,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    st.session_state.setdefault("rr_done", {})[(model_id, item_id, variant)] = (
        label,
        human_answer,
    )
    st.session_state["rr_cursor"] = int(st.session_state.get("rr_cursor", 0)) + 1


def _rr_nav(delta: int) -> None:
    """Move the rapid-review cursor without saving (Back / Skip)."""
    n = len(st.session_state.get("rr_queue", []))
    cur = int(st.session_state.get("rr_cursor", 0))
    st.session_state["rr_cursor"] = max(0, min(cur + delta, n))


def _rr_build_queue(
    scope: str,
    model_sources: tuple[tuple[str, str], ...],
    variants: tuple[str, ...],
    outcome: str,
) -> list[tuple]:
    """Build the ordered list of (source, model_id, item_id, variant) to review."""
    wanted_models = {m for _, m in model_sources}
    if scope == "Worklist (sampled)":
        frame = _load_worklist()
        if frame.empty:
            return []
        frame = frame[frame["model_id"].isin(wanted_models)].copy()
        if outcome == "Failures only":
            frame = frame[frame["parse_outcome"] == "failure"]
        elif outcome == "Successes only":
            frame = frame[frame["parse_outcome"] == "success"]
        if "source" not in frame.columns:
            # The worklist predates the source split; resolve each model's folder.
            frame["source"] = frame["model_id"].map(_resolve_source)
    else:
        frame = _build_audit_frame(tuple(model_sources), tuple(variants))
        if frame.empty:
            return []
        frame = frame[frame["status"].isin(REVIEW_STATUSES)]
        if outcome == "Failures only":
            frame = frame[frame["decision_index"].isna()]
        elif outcome == "Successes only":
            frame = frame[frame["decision_index"].notna()]

    frame = _attach_review_state(frame, _load_labels())
    frame = frame[~frame["reviewed"]].sort_values(
        ["source", "model_id", "item_id", "variant"]
    )
    return list(
        frame[["source", "model_id", "item_id", "variant"]].itertuples(
            index=False, name=None
        )
    )


@st.fragment
def _rapid_fragment(stimuli: pd.DataFrame) -> None:
    """The hot loop: render one item + a one-click verdict bar. Reruns in isolation."""
    queue = st.session_state.get("rr_queue", [])
    cursor = int(st.session_state.get("rr_cursor", 0))
    n = len(queue)
    done = len(st.session_state.get("rr_done", {}))
    st.progress(
        min(cursor, n) / n if n else 0.0,
        text=f"Position {min(cursor, n)}/{n}  ·  {done} saved this session",
    )

    if cursor >= n:
        st.success(
            "Queue complete. Use **Rebuild queue** above to pick up any skipped items."
        )
        st.button("Back", on_click=_rr_nav, args=(-1,), key="rr_back_end")
        return

    source, model_id, item_id, variant = queue[cursor]
    gens = _load_generations(model_id, source)
    gmatch = (
        gens[(gens["item_id"] == item_id) & (gens.get("variant") == variant)]
        if not gens.empty
        else pd.DataFrame()
    )
    if gmatch.empty:
        st.warning(f"No generation record for {item_id} / {variant} — skip it.")
        st.button("Skip", on_click=_rr_nav, args=(1,), key=f"rr_skipmissing_{cursor}")
        return

    gr = gmatch.iloc[0]
    text = gr.get("generated_text", "") or ""
    stim = stimuli[stimuli["item_id"] == item_id]
    n_conc = int(stim.iloc[0]["n_conclusions"]) if not stim.empty else 5
    allowed = get_option_letters(n_conc)
    trace = _reparse(text, n_conc, gr.get("finish_reason"))
    st.session_state["rr_current"] = (
        model_id, item_id, variant, trace.status, trace.decision_letter,
        text_fingerprint(text),
    )

    correct_index = (
        int(stim.iloc[0]["correct_answer_index"])
        if not stim.empty and pd.notna(stim.iloc[0].get("correct_answer_index"))
        else None
    )
    correct_letter = (
        _OPTION_LETTERS[correct_index]
        if correct_index is not None and 0 <= correct_index < len(_OPTION_LETTERS)
        else "?"
    )
    correct_text = (
        str(stim.iloc[0].get("correct_answer_text", "") or "") if not stim.empty else ""
    )

    st.markdown(
        f"#### {item_id}  ·  {_short_model(model_id)}  ·  `{variant}`  ·  _{source}_"
    )
    st.markdown(f"**Expected answer:**  `({correct_letter})`  {correct_text}")
    _render_glassbox(text, trace)

    prior = st.session_state.get("rr_done", {}).get((model_id, item_id, variant))
    if prior:
        extra = f" → ({prior[1]})" if prior[1] not in ("", "none") else ""
        st.caption(f"Saved this session: {prior[0]}{extra}")

    st.markdown("**Record verdict** — one click saves and advances:")
    cols = st.columns([2] + [1] * len(allowed))
    if trace.decision_letter is None:
        st.caption("Parser found no answer — pick the model's actual answer, or none.")
        cols[0].button(
            "No final answer", on_click=_rr_record, args=("correct", "none"),
            key=f"rr_na_{cursor}", use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})", on_click=_rr_record, args=("wrong", letter),
                key=f"rr_miss_{letter}_{cursor}", use_container_width=True,
            )
    else:
        d = trace.decision_letter
        st.caption(f"Parser committed to ({d}) — confirm, or pick the actual answer.")
        cols[0].button(
            f"Correct ({d})", on_click=_rr_record, args=("correct", d),
            key=f"rr_ok_{cursor}", type="primary", use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})", on_click=_rr_record, args=("wrong", letter),
                key=f"rr_wrong_{letter}_{cursor}", use_container_width=True,
            )

    nav1, nav2, _sp = st.columns([1, 1, 6])
    nav1.button(
        "Back", on_click=_rr_nav, args=(-1,), key=f"rr_back_{cursor}",
        disabled=cursor == 0, use_container_width=True,
    )
    nav2.button(
        "Skip", on_click=_rr_nav, args=(1,), key=f"rr_skip_{cursor}",
        use_container_width=True,
    )


def _render_rapid_review(df: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    st.caption(
        "Set up the queue once, then judge each item with a single click. Only the "
        "current item repaints between verdicts (no table reload)."
    )
    fc = df[df["regime"] == "verbalized_fc"]
    models_all = sorted(fc["model_id"].dropna().unique())
    variants = _cot_variants(fc)
    worklist = _load_worklist()

    c1, c2, c3 = st.columns([2, 2, 1])
    scope = c1.selectbox(
        "Scope",
        ["Worklist (sampled)", "All review-needed"],
        index=0 if not worklist.empty else 1,
        key="rr_scope",
    )
    outcome = c2.selectbox(
        "Items", ["All", "Failures only", "Successes only"], key="rr_outcome"
    )
    rebuild = c3.button("Rebuild queue", key="rr_rebuild")
    models = st.multiselect(
        "Models", models_all, default=models_all, format_func=_short_model,
        key="rr_models",
    )
    model_sources = _model_source_pairs(fc[fc["model_id"].isin(models)])

    sig = (scope, outcome, model_sources)
    if (
        rebuild
        or st.session_state.get("rr_sig") != sig
        or "rr_queue" not in st.session_state
    ):
        st.session_state["rr_queue"] = _rr_build_queue(
            scope, model_sources, variants, outcome
        )
        st.session_state["rr_cursor"] = 0
        st.session_state["rr_sig"] = sig
        st.session_state["rr_done"] = {}

    if not st.session_state["rr_queue"]:
        st.info(
            "No unreviewed items in this queue. Adjust the setup above, or label "
            "more in Triage mode."
        )
        return

    st.markdown("---")
    _rapid_fragment(stimuli)


def _tab_parse_audit(df: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    mode = st.radio(
        "Mode",
        ["Triage table", "Rapid review"],
        horizontal=True,
        key="audit_mode",
        help="Rapid review = fast one-by-one labeling, a single click per item.",
    )
    if mode == "Rapid review":
        _render_rapid_review(df, stimuli)
        return

    st.markdown(
        "Re-runs the **real parser** (`src.llm.parse.explain_letter_choice`) on "
        "every stored generation under the current sidebar filters, reproducing "
        "the runner's `allow_fallback`/letter-set logic. Use it to verify the "
        "parsed letters are coherent with what the models actually wrote."
    )
    fc = df[df["regime"] == "verbalized_fc"]
    if fc.empty:
        st.info("No verbalized-FC rows under the current filters.")
        return
    model_sources = _model_source_pairs(fc)
    variants = _cot_variants(fc)
    if not variants:
        st.info("No CoT conditions selected.")
        return
    audit = _build_audit_frame(model_sources, variants)
    if audit.empty:
        st.info("No `generations.jsonl` available for the selected models.")
        return

    _render_audit_summary(audit)
    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.subheader("Parse status by model")
        _render_status_chart(audit)
    with right:
        st.subheader("finish_reason × parse outcome")
        _render_finish_matrix(audit)
    st.markdown("---")
    st.subheader("Triage — generations needing review")
    _render_triage(audit, stimuli)
    st.markdown("---")
    st.subheader("Cross-regime coherence")
    _render_audit_cross_regime(df)
    st.markdown("---")
    st.subheader("Manual labels")
    _render_labels_panel()


# ─── Tab 3: Statistical Results ───────────────────────────────────────────────


def _stats_glm_forest() -> None:
    """GLM coefficient table + odds-ratio forest plot, with a reading guide."""
    glm = _load_glm_table()
    if glm.empty:
        st.info(
            "GLM results table not found "
            "(`results/tables/table01_phase1_glm_coefficients.csv`)."
        )
        return

    st.subheader("GLM coefficient table — Phase 1")

    c1, c2, c3 = st.columns(3)
    sel_models = c1.multiselect(
        "Model",
        list(glm["model_id"].unique()),
        default=list(glm["model_id"].unique()),
        format_func=_short_model,
        key="glm_m",
    )
    sel_regimes = c2.multiselect(
        "Regime",
        list(glm["regime"].unique()),
        default=list(glm["regime"].unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="glm_r",
    )
    sel_terms = c3.multiselect(
        "Term",
        list(glm["term"].unique()),
        default=list(glm["term"].unique()),
        key="glm_t",
    )

    sub = glm[
        glm["model_id"].isin(sel_models)
        & glm["regime"].isin(sel_regimes)
        & glm["term"].isin(sel_terms)
    ].copy()

    if sub.empty:
        st.info("No rows match the current selection.")
        return

    sub["Model"] = sub["model_id"].map(_short_model)
    sub["Regime"] = sub["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    sub["sig"] = sub["p_value"].map(_sig_stars)
    sub["OR [95% CI]"] = sub.apply(
        lambda r: (
            f"{r['odds_ratio']:.2f}"
            f" [{r['odds_ratio_ci_lower']:.2f}, {r['odds_ratio_ci_upper']:.2f}]"
            if pd.notna(r.get("odds_ratio"))
            else "—"
        ),
        axis=1,
    )
    sub["p (sig)"] = sub.apply(
        lambda r: f"{r['p_value']:.4f} {r['sig']}"
        if pd.notna(r.get("p_value"))
        else "—",
        axis=1,
    )

    show_cols = [
        c
        for c in [
            "Model", "Regime", "term", "coef", "std_err", "z",
            "p (sig)", "OR [95% CI]", "fit_status",
        ]
        if c in sub.columns
    ]
    st.dataframe(
        sub[show_cols].rename(
            columns={"term": "Term", "coef": "β", "std_err": "SE", "fit_status": "Fit"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Forest plot
    st.subheader("Forest plot — odds ratios across models")
    with st.expander("How to read this forest plot", expanded=True):
        st.markdown(
            "Each row is one **model × regime** logistic-regression fit "
            "(`response_correct ~ validity * content + (1 | item)`). The dot is "
            "the **odds ratio** — `exp(β)` — for the selected term; the bar is its "
            "**95% CI**.\n"
            "- **OR = 1** (dashed line): the term has no effect on the odds of a "
            "correct response.\n"
            "- **OR > 1**: the term *raises* the odds of being correct; "
            "**OR < 1** lowers them.\n"
            "- If the CI does **not** cross 1, the effect is significant at "
            "α = .05.\n"
            "- Direction is relative to the reference category (e.g. a "
            "`validity[valid]` term compares *valid* against the *invalid* "
            "baseline).\n\n"
            "**Caveat:** very wide CIs or extreme ORs usually signal **GLM "
            "separation** on small or ceiling/floor cells — numerical artifacts, "
            "not effects."
        )
    terms_with_or = [
        t for t in sub["term"].unique()
        if sub[sub["term"] == t]["odds_ratio"].notna().any()
    ]
    if not terms_with_or:
        st.info("No odds ratios available for the current selection.")
        return

    term_pick = (
        st.selectbox("Term to plot", terms_with_or, key="forest_t")
        if len(terms_with_or) > 1
        else terms_with_or[0]
    )
    fd = sub[(sub["term"] == term_pick) & sub["odds_ratio"].notna()].copy()
    fd["group"] = fd["Model"] + " / " + fd["Regime"]

    fig_f = go.Figure()
    for _, fr in fd.iterrows():
        fig_f.add_trace(
            go.Scatter(
                x=[fr["odds_ratio"]],
                y=[fr["group"]],
                mode="markers",
                marker=dict(size=11, color=ACCENT),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[fr["odds_ratio_ci_upper"] - fr["odds_ratio"]],
                    arrayminus=[fr["odds_ratio"] - fr["odds_ratio_ci_lower"]],
                    color=ACCENT,
                    thickness=2,
                ),
                showlegend=False,
            )
        )
    fig_f.add_vline(
        x=1.0,
        line_dash="dash",
        line_color=MUTED,
        annotation_text="OR = 1 (no effect)",
        annotation_font_size=10,
    )
    fig_f.update_layout(
        xaxis_title="Odds ratio",
        yaxis_title="",
        height=max(300, 52 * len(fd)),
        margin=dict(l=230),
        title=f"Term: {term_pick}",
    )
    _style_fig(fig_f, ygrid=False, xgrid=True)
    st.plotly_chart(fig_f, use_container_width=True)


# ── item-level accuracy: models vs. humans ───────────────────────────────────


def _validation_caveat(detail: str) -> None:
    """Render a consistent 'validation phase' caveat card."""
    with st.container(border=True):
        st.markdown(
            _pill("Validation phase — interpret with care", SYS_AMBER),
            unsafe_allow_html=True,
        )
        st.caption(detail)


def _item_accuracy_frame(
    responses: pd.DataFrame,
    stimuli: pd.DataFrame,
    human_item: pd.DataFrame,
    experiment: int,
    regime: str,
    cot: str,
    models: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a per-item table joining model accuracy to human accuracy.

    ``model_accuracy`` is the mean ``correct_bool`` across ``models`` for the
    chosen regime/CoT (a fraction of models correct; 0/1 if a single model).
    Human accuracy is taken from the chosen ``experiment`` only — item_ids recur
    across experiments, so the experiment filter is required for a clean join.
    Returns (per-item dataframe sorted by human accuracy, filtered responses).
    """
    sub = responses[
        (responses["regime"] == regime)
        & (responses["cot_condition"] == cot)
        & (responses["model_id"].isin(models))
    ].copy()
    model_acc = (
        sub.dropna(subset=["correct_bool"]).groupby("item_id")["correct_bool"].mean()
    )
    hum = (
        human_item[human_item["experiment"] == experiment]
        .drop_duplicates("item_id")
        .set_index("item_id")
    )
    meta = stimuli.drop_duplicates("item_id").set_index("item_id")
    rows = []
    for item in model_acc.index:
        if item not in hum.index:
            continue
        rows.append(
            {
                "item_id": item,
                "human_accuracy": float(hum.loc[item, "accuracy"]),
                "model_accuracy": float(model_acc.loc[item]),
                "inference_family": meta.loc[item, "inference_family"]
                if item in meta.index
                else None,
                "validity": meta.loc[item, "validity"] if item in meta.index else None,
                "human_n": int(hum.loc[item, "n_subjects"])
                if "n_subjects" in hum.columns and pd.notna(hum.loc[item, "n_subjects"])
                else None,
            }
        )
    df = (
        pd.DataFrame(rows)
        .sort_values("human_accuracy", ascending=False)
        .reset_index(drop=True)
    )
    return df, sub


def _no_answer_cells(cot: str) -> set[tuple[str, str]]:
    """
    ``{(model_id, item_id)}`` for model outputs a human labelled "no final
    answer" (``human_answer == "none"``) in the parse-audit labels, restricted
    to the variant matching ``cot``.

    Read live from the parse-label CSV (not the derived responses table) so the
    view reflects the user's manual labelling immediately, before
    ``src/03c_apply_human_labels.py`` is re-run.
    """
    cot_to_variant = {v: k for k, v in _VARIANT_TO_COT.items()}
    variant = cot_to_variant.get(cot)
    labels = _load_labels()
    if labels.empty or "human_answer" not in labels.columns or variant is None:
        return set()
    is_none = labels["human_answer"].astype(str).str.strip().str.lower() == "none"
    matched = labels[is_none & (labels["variant"] == variant)]
    return set(zip(matched["model_id"], matched["item_id"]))


def _no_answer_marker_cells(
    pv: pd.DataFrame,
    models: list[str],
    no_answer_cells: set[tuple[str, str]] | None,
) -> tuple[list[str], list[str]]:
    """
    Select the ``(item_id, short_model)`` coordinates to overlay with a "no
    final answer" marker.

    A cell is marked only when it is both (a) human-labelled "no final answer"
    and (b) actually **blank** in the displayed grid ``pv`` (NaN accuracy). The
    blank guard keeps the invariant "marker ⟹ blank cell": a stale label that
    contradicts a scored cell is dropped rather than drawn on a coloured cell.

    Parameters
    ----------
    pv : pd.DataFrame
        The heatmap pivot, index = model_id, columns = item_id, values =
        accuracy (NaN where the cell is blank / unscored).
    models : list[str]
        Model ids in row order.
    no_answer_cells : set[tuple[str, str]] | None
        ``{(model_id, item_id)}`` human-labelled "no final answer".

    Returns
    -------
    tuple[list[str], list[str]]
        Parallel ``(x_items, y_short_models)`` lists for the marker trace.
    """
    xs: list[str] = []
    ys: list[str] = []
    if not no_answer_cells:
        return xs, ys
    for model_id in models:
        short = _short_model(model_id)
        for item_id in pv.columns:
            if (model_id, item_id) not in no_answer_cells:
                continue
            cell = pv.loc[model_id, item_id] if model_id in pv.index else np.nan
            if pd.isna(cell):
                xs.append(item_id)
                ys.append(short)
    return xs, ys


def _render_item_heatmap(
    sub: pd.DataFrame,
    df: pd.DataFrame,
    models: list[str],
    no_answer_cells: set[tuple[str, str]] | None = None,
) -> None:
    ordered = df["item_id"].tolist()
    human_by_item = dict(zip(df["item_id"], df["human_accuracy"]))
    pv = sub.pivot_table(
        index="model_id", columns="item_id", values="correct_bool", aggfunc="mean"
    ).reindex(index=models, columns=ordered)

    z = [[human_by_item.get(i) for i in ordered]] + pv.values.tolist()
    y = ["Humans"] + [_short_model(m) for m in models]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=ordered,
            y=y,
            colorscale=[[0.0, SYS_RED], [0.5, SYS_AMBER], [1.0, SYS_GREEN]],
            zmin=0,
            zmax=1,
            xgap=1,
            ygap=3,
            colorbar=dict(title="Accuracy", tickformat=".0%"),
            hovertemplate="%{y}<br>item %{x}<br>accuracy %{z:.0%}<extra></extra>",
        )
    )

    # Overlay: model outputs a human labelled "no final answer". These are
    # blank (unscored) heatmap cells, so a marker distinguishes a reviewed
    # "no-answer" verdict from a not-yet-reviewed parse failure. Only cells that
    # are actually blank in the displayed grid are marked (see the helper).
    marker_x, marker_y = _no_answer_marker_cells(pv, models, no_answer_cells)
    if marker_x:
        fig.add_trace(
            go.Scatter(
                x=marker_x,
                y=marker_y,
                mode="markers",
                marker=dict(
                    symbol="x-thin",
                    size=9,
                    color=SYS_PURPLE,
                    line=dict(color=SYS_PURPLE, width=2),
                ),
                name="No final answer (human-labelled)",
                hovertemplate=(
                    "%{y}<br>item %{x}<br>no final answer (human-labelled)"
                    "<extra></extra>"
                ),
                showlegend=True,
            )
        )

    fig.update_layout(
        height=max(280, 44 * len(y)),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(
        showticklabels=False,
        title="Items — ordered by human accuracy (high → low)",
    )
    _style_fig(fig)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    caption = (
        "Each cell is accuracy on that item: green = correct / high, "
        "red = incorrect / low. Model cells are 0 or 1 (one deterministic "
        "response); blank cells mean the response was unparsed."
    )
    if marker_x:
        caption += (
            f"  A purple ✕ marks a model output you labelled **“no final "
            f"answer”** ({len(marker_x)} here) — a blank cell that was "
            "reviewed, not merely unparsed."
        )
    st.caption(caption)


def _render_item_scatter(df: pd.DataFrame) -> None:
    fam_label = df["inference_family"].map(lambda f: FAMILY_LABELS.get(f, f))
    fig = px.scatter(
        df,
        x="human_accuracy",
        y="model_accuracy",
        color=fam_label,
        hover_data=["item_id", "validity", "human_n"],
        labels={
            "human_accuracy": "Human accuracy",
            "model_accuracy": "Model accuracy",
            "color": "Family",
        },
        height=440,
        color_discrete_map={
            "Circle conclusion": ACCENT,
            "Point conclusion": SYS_AMBER,
        },
    )
    fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=MUTED, dash="dash")
    )
    fig.update_xaxes(range=[-0.05, 1.05], tickformat=".0%")
    fig.update_yaxes(range=[-0.05, 1.05], tickformat=".0%")
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    if (
        len(df) >= 3
        and df["human_accuracy"].nunique() > 1
        and df["model_accuracy"].nunique() > 1
    ):
        from scipy.stats import pearsonr

        r, p = pearsonr(df["human_accuracy"], df["model_accuracy"])
        st.caption(
            f"Pearson r = {r:.2f}, p = {p:.3g}  ·  n = {len(df)} items. "
            "The dashed line is human = model; points above it = the model "
            "outperforms humans on that item."
        )


def _stats_item_accuracy(
    responses: pd.DataFrame, stimuli: pd.DataFrame, human_item: pd.DataFrame
) -> None:
    st.markdown(
        "**Item-level accuracy — models vs. humans.** For each geometric "
        "inference, this compares how often the models answered correctly with "
        "the human per-item accuracy on the *same* item (Hamami & Amalric data). "
        "It reveals whether models stumble on the items humans find hard."
    )
    if human_item.empty:
        st.info("`data/processed/human_per_item_rates.csv` not found.")
        return

    # One source at a time. Pooling runs (raw / raw-cpu / raw-tok1024) with a
    # mean would fill a cell that is blank in one run with another run's parsed
    # answer — which both misrepresents per-item accuracy and misplaces the
    # "no final answer" markers (they belong to the labelled run's blank cells).
    # Default to the canonical ``raw`` run, which is the one the parse-audit
    # labelling is done against.
    has_source = (
        "source" in responses.columns and responses["source"].nunique() > 1
    )
    exps = sorted(human_item["experiment"].dropna().unique())
    if has_source:
        src_c, c1, c2, c3 = st.columns(4)
        sources = sorted(responses["source"].unique())
        source_sel = src_c.selectbox(
            "Source", sources,
            index=sources.index("raw") if "raw" in sources else 0,
            key="ia_src",
            help="Which evaluation run to show. The 'no final answer' markers "
            "correspond to the run the parse-audit labels were made on (raw).",
        )
        responses = responses[responses["source"] == source_sel]
    else:
        c1, c2, c3 = st.columns(3)
    experiment = c1.selectbox(
        "Human experiment", exps, format_func=lambda e: f"Experiment {int(e)}",
        key="ia_exp",
        help="Phase 1 uses the Experiment-1 instructions; item_ids recur across "
        "experiments with different human accuracy.",
    )
    regime = c2.selectbox(
        "Regime", sorted(responses["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r), key="ia_reg",
    )
    cot = c3.selectbox(
        "CoT condition", sorted(responses["cot_condition"].dropna().unique()),
        format_func=lambda c: COT_LABELS.get(c, c), key="ia_cot",
    )
    all_models = sorted(responses["model_id"].dropna().unique())
    models = st.multiselect(
        "Models", all_models, default=all_models, format_func=_short_model,
        key="ia_models",
    )
    if not models:
        st.info("Select at least one model.")
        return

    df, sub = _item_accuracy_frame(
        responses, stimuli, human_item, int(experiment), regime, cot, models
    )
    if df.empty:
        st.info("No items overlap between the selected models and this experiment.")
        return

    models_present = [m for m in models if (sub["model_id"] == m).any()]
    # "No final answer" is a property of the generated text, so it only bears on
    # the verbalized-FC regime (raw_logprob / dc_pmi always have an argmax pick).
    no_answer_cells: set[tuple[str, str]] = set()
    if regime == "verbalized_fc":
        displayed = set(df["item_id"])
        no_answer_cells = {
            (m, i)
            for (m, i) in _no_answer_cells(cot)
            if m in set(models_present) and i in displayed
        }
    st.markdown("##### Per-item accuracy — humans and each model")
    _render_item_heatmap(sub, df, models_present, no_answer_cells)
    st.markdown("##### Human vs. model accuracy")
    _render_item_scatter(df)

    with st.expander("Per-item values"):
        show = df.copy()
        show["human_accuracy"] = show["human_accuracy"].map(lambda v: f"{v:.0%}")
        show["model_accuracy"] = show["model_accuracy"].map(lambda v: f"{v:.0%}")
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.download_button(
            "Download per-item table",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"item_accuracy_exp{int(experiment)}_{regime}_{cot}.csv",
            mime="text/csv",
            key="ia_dl",
        )


# ── hypothesis sections ──────────────────────────────────────────────────────


def _stats_h1_locking() -> None:
    st.markdown(
        "**H1 — Locking-property (circle) bias.** Hamami & Amalric (2024) found "
        "that humans tend to *lock* onto a topological relation between circles "
        "(e.g. one contained in the other) that the premises do not entail — a "
        "systematic bias on specific 'locking' configurations. H1 asks whether "
        "LLMs over-commit in the **same** way. Each bar is the rate at which a "
        "model committed to the biased reading, against a chance baseline "
        "(one-sided test that the rate exceeds chance)."
    )
    t = _load_table("table02_phase1_locking_bias.csv")
    if t.empty:
        st.info("`results/tables/table02_phase1_locking_bias.csv` not found.")
        return

    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox(
        "Bias metric", sorted(t["metric"].dropna().unique()),
        format_func=lambda m: METRIC_LABELS.get(m, m), key="h1_metric",
    )
    regime = c2.selectbox(
        "Regime", sorted(t["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r), key="h1_reg",
    )
    cot = c3.selectbox(
        "CoT", sorted(t["cot_condition"].dropna().unique()),
        format_func=lambda c: COT_LABELS.get(c, c), key="h1_cot",
    )
    sub = t[
        (t["metric"] == metric) & (t["regime"] == regime) & (t["cot_condition"] == cot)
    ].copy()
    if sub.empty:
        st.info("No rows for this selection.")
        return

    sub["Model"] = sub["model_id"].map(_short_model)
    sub["Family"] = sub["inference_family"].map(lambda f: FAMILY_LABELS.get(f, f))
    sub["err_hi"] = sub["ci_upper"] - sub["rate"]
    sub["err_lo"] = sub["rate"] - sub["ci_lower"]
    fig = px.bar(
        sub, x="Model", y="rate", color="Family", barmode="group",
        error_y="err_hi", error_y_minus="err_lo",
        color_discrete_map={"Circle conclusion": ACCENT, "Point conclusion": SYS_AMBER},
        labels={"rate": "Biased-commitment rate"}, height=400,
        hover_data=["n_items", "n_biased", "p_value_greater"],
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    for ch in sorted(sub["chance_rate"].dropna().unique()):
        fig.add_hline(
            y=ch, line_dash="dot", line_color=MUTED,
            annotation_text=f"chance = {ch:.0%}", annotation_font_size=10,
        )
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    show = [
        c for c in [
            "Model", "Family", "n_items", "n_biased", "rate", "chance_rate",
            "excess_over_chance", "p_value_greater",
        ] if c in sub.columns
    ]
    st.dataframe(sub[show], hide_index=True, use_container_width=True)
    _validation_caveat(
        "Cells here often contain very few items (sometimes only 2), and many "
        "rates sit at the 0/1 floor or ceiling. Treat any 'significant' excess "
        "over chance as a pipeline check, not as evidence for or against H1."
    )


def _stats_h2_cot() -> None:
    st.markdown(
        "**H2 — Chain-of-thought: translation, not scaling.** H2 asks whether "
        "adding a chain-of-thought *changes* the bias rate, tested **within "
        "item** (No-CoT → CoT, McNemar). A translation account predicts CoT "
        "shifts the pattern of errors rather than simply scaling accuracy."
    )
    t = _load_table("table04_phase2_cot_effect.csv")
    if t.empty:
        st.info("`results/tables/table04_phase2_cot_effect.csv` not found.")
        return

    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox(
        "Bias metric", sorted(t["metric"].dropna().unique()),
        format_func=lambda m: METRIC_LABELS.get(m, m), key="h2_metric",
    )
    regime = c2.selectbox(
        "Regime", sorted(t["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r), key="h2_reg",
    )
    fam = c3.selectbox(
        "Family", sorted(t["inference_family"].dropna().unique()),
        format_func=lambda f: FAMILY_LABELS.get(f, f), key="h2_fam",
    )
    sub = t[
        (t["metric"] == metric)
        & (t["regime"] == regime)
        & (t["inference_family"] == fam)
    ].copy()
    if sub.empty:
        st.info("No rows for this selection.")
        return

    sub["Model"] = sub["model_id"].map(_short_model)
    melt = sub.melt(
        id_vars=["Model"], value_vars=["rate_no_cot", "rate_cot"],
        var_name="Condition", value_name="rate",
    )
    melt["Condition"] = melt["Condition"].map(
        {"rate_no_cot": "No CoT", "rate_cot": "CoT"}
    )
    fig = px.bar(
        melt, x="Model", y="rate", color="Condition", barmode="group",
        color_discrete_map={"No CoT": SYS_GRAY, "CoT": ACCENT},
        labels={"rate": "Biased-commitment rate"}, height=400,
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    sub["McNemar p"] = sub["mcnemar_p_value"].map(lambda v: f"{v:.3g}")
    show = [
        c for c in [
            "Model", "n_paired", "rate_no_cot", "rate_cot", "rate_diff", "McNemar p",
        ] if c in sub.columns
    ]
    st.dataframe(sub[show], hide_index=True, use_container_width=True)
    _validation_caveat(
        "The paired-item counts (n_paired) are tiny in this validation run "
        "(often 2), so the McNemar tests are not interpretable as evidence for "
        "or against H2 — this view confirms the pipeline runs end to end."
    )


# ─── Tab 3: Statistical Results ───────────────────────────────────────────────


def _tab_statistics(responses: pd.DataFrame, stimuli: pd.DataFrame) -> None:
    human_item = _load_human_per_item()
    t_glm, t_items, t_h1, t_h2 = st.tabs(
        ["GLM & forest", "Item accuracy vs humans", "H1 · Locking bias", "H2 · CoT effect"]
    )
    with t_glm:
        _stats_glm_forest()
    with t_items:
        _stats_item_accuracy(responses, stimuli, human_item)
    with t_h1:
        _stats_h1_locking()
    with t_h2:
        _stats_h2_cot()


# ─── Tab 4: Figures Gallery ───────────────────────────────────────────────────


def _tab_figures() -> None:
    figs_dir = RESULTS / "figures"
    all_figs = sorted(figs_dir.glob("*.png")) if figs_dir.exists() else []

    if not all_figs:
        st.info(f"No PNG figures found in `{figs_dir}`.")
        return

    query = st.text_input("Filter by filename", placeholder="e.g.  locking  or  fig03")
    shown = [f for f in all_figs if query.lower() in f.name.lower()] if query else all_figs

    st.markdown(f"**{len(shown)} / {len(all_figs)} figure(s)**")
    cols = st.columns(2)
    for i, fp in enumerate(shown):
        with cols[i % 2]:
            st.image(str(fp), caption=fp.name, use_container_width=True)


# ─── Tab 5: Raw Inspector ────────────────────────────────────────────────────


def _tab_raw(responses: pd.DataFrame) -> None:
    st.markdown(
        "Inspect raw JSONL records for any (model, item) pair — "
        "independent of the sidebar filters. "
        "Useful for verifying prompts and debugging parse failures."
    )

    has_source = "source" in responses.columns
    all_sources = sorted(responses["source"].dropna().unique()) if has_source else [
        DEFAULT_SOURCE
    ]

    s_col, r_col, i_col = st.columns([1, 2, 2])
    sel_source = s_col.selectbox("Source", all_sources, key="ri_src")
    src_df = responses[responses["source"] == sel_source] if has_source else responses
    all_models = sorted(src_df["model_id"].dropna().unique())
    sel_model = r_col.selectbox("Model", all_models, format_func=_short_model, key="ri_m")
    all_items = sorted(src_df["item_id"].dropna().unique())
    sel_item = i_col.selectbox("Item", all_items, key="ri_i")

    srow = _load_stimuli()
    srow = srow[srow["item_id"] == sel_item]
    correct_index: int | None = None
    if not srow.empty and pd.notna(srow.iloc[0].get("correct_answer_index")):
        correct_index = int(srow.iloc[0]["correct_answer_index"])
        correct_letter = (
            _OPTION_LETTERS[correct_index]
            if 0 <= correct_index < len(_OPTION_LETTERS)
            else "?"
        )
        correct_text = str(srow.iloc[0].get("correct_answer_text", "") or "")
        st.markdown(f"**Expected answer:**  `({correct_letter})`  {correct_text}")
    else:
        st.caption("No expected answer recorded for this item in the stimuli table.")

    g_col, s_col = st.columns([3, 2])

    with g_col:
        st.markdown("#### Generated outputs")
        gens = _load_generations(sel_model, sel_source)
        if gens.empty:
            st.info("No generations file for this model.")
        else:
            item_gens = (
                gens[gens["item_id"] == sel_item]
                if "item_id" in gens.columns
                else pd.DataFrame()
            )
            if item_gens.empty:
                st.info("No generation records for this item.")
            else:
                for _, gr in item_gens.iterrows():
                    variant = gr.get("variant", "full")
                    # A bordered container (not an expander) so the metadata /
                    # prompt / raw-JSON expanders below can nest legally.
                    with st.container(border=True):
                        st.markdown(f"**Variant** &nbsp; `{variant}`")
                        # ── parse summary ─────────────────────────────────
                        parsed_letter = gr.get("parsed_letter", None)
                        parsed_index = gr.get("parsed_index", None)
                        finish_reason = gr.get("finish_reason", None)
                        st.markdown(
                            "**Parsed answer:** "
                            + _correctness_pill(parsed_letter, parsed_index, correct_index)
                            + "&nbsp;&nbsp;·&nbsp;&nbsp;"
                            + f"**Finish reason:** `{finish_reason or '—'}`",
                            unsafe_allow_html=True,
                        )

                        # ── generated text as readable block ─────────────
                        generated_text = gr.get("generated_text", "") or ""
                        st.markdown("**Generated output**")
                        st.text_area(
                            "output",
                            value=generated_text if generated_text else "(empty)",
                            height=320,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"ri_text_{sel_source}_{sel_model}_{sel_item}_{variant}",
                        )

                        # ── metadata ──────────────────────────────────────
                        with st.expander("Metadata & sampling params", expanded=False):
                            meta_keys = [
                                "model_id", "model_revision", "item_id",
                                "problem_number", "inference_family", "validity",
                                "sampling_params", "timestamp_utc",
                            ]
                            meta_rows = []
                            for k in meta_keys:
                                v = gr.get(k, None)
                                if v is None:
                                    continue
                                # Flatten sampling_params dict into individual rows
                                if k == "sampling_params" and isinstance(v, dict):
                                    for pk, pv in v.items():
                                        meta_rows.append({"Field": pk, "Value": str(pv)})
                                else:
                                    meta_rows.append({"Field": k, "Value": str(v)})
                            if meta_rows:
                                st.dataframe(
                                    pd.DataFrame(meta_rows),
                                    hide_index=True,
                                    use_container_width=True,
                                )

                        # ── prompt ────────────────────────────────────────
                        with st.expander("Full prompt", expanded=False):
                            st.text(gr.get("prompt", "(not stored)"))

                        # ── raw JSON (advanced) ───────────────────────────
                        with st.expander("Raw JSON (advanced)", expanded=False):
                            d = gr.to_dict()
                            for drop in ("generated_token_ids", "token_logprobs"):
                                d.pop(drop, None)
                            st.code(
                                json.dumps(
                                    d, ensure_ascii=False, indent=2, default=str
                                ),
                                language="json",
                            )

    with s_col:
        st.markdown("#### Candidate scores")
        scores_df = _load_scores(sel_model, sel_source)
        if scores_df.empty:
            st.info("No scores file for this model.")
        else:
            item_sc = (
                scores_df[scores_df["item_id"] == sel_item]
                if "item_id" in scores_df.columns
                else pd.DataFrame()
            )
            if item_sc.empty:
                st.info("No score records for this item.")
            else:
                show = [
                    c
                    for c in [
                        "variant",
                        "candidate_index",
                        "candidate_text",
                        "sequence_logprob",
                        "n_completion_tokens",
                        "timestamp_utc",
                    ]
                    if c in item_sc.columns
                ]
                st.dataframe(
                    item_sc[show],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "sequence_logprob": st.column_config.NumberColumn(
                            "log P", format="%.4f"
                        ),
                    },
                )


# ─── Tab 7: Vision (Exp 4) ────────────────────────────────────────────────────
#
# Phase 2b multimodal results: each verbal inference is paired with a *locked* or
# *non-locked* diagram, and we test whether the diagram shifts the model toward
# the locked containment topology (the "locking property" bias). All stats read
# data/processed/exp4_visual_responses.csv (results/raw only, per the homogeneity
# policy); the diagram browser / labeling / raw inspector read the per-model
# exp4_visual/ JSONL and may inspect results/raw-cpu too. Self-contained: nothing
# here touches the Phase-1 loaders.

VISUAL_LABELS_PATH = VISUAL_PARSE_AUDIT_LABELS
VISUAL_LABEL_KEY = ["model_id", "item_id", "image_condition"]
EXP4_PNG_DIR = DATA_PROCESSED / "exp4_diagrams_png"
IMAGE_CONDITIONS = ["locked", "nonlocked"]
VISUAL_REGIME_ORDER = ["verbalized_fc", "raw_logprob", "dc_pmi"]
# Exp-4 items are all circle-conclusion (5 options); the re-parse uses that.
VISUAL_N_CONCLUSIONS = 5


@st.cache_data
def _load_visual_responses() -> pd.DataFrame:
    """Vision responses (labeled overlay if present and fresh, else baseline).

    Mirrors :func:`_preferred_responses_path` for the single raw-only vision
    table written by ``13_compute_phase2b_visual_responses`` / ``13c``."""
    base, lab = VISUAL_RESPONSES, VISUAL_RESPONSES_LABELED
    path = (
        lab
        if lab.exists()
        and (not base.exists() or lab.stat().st_mtime >= base.stat().st_mtime)
        else base
    )
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_csv(path, encoding="utf-8")
    if "answer_source" not in d.columns:
        d["answer_source"] = "parser"
    for col in ("correct_bool", "is_locking"):
        if col in d.columns:
            d[col] = d[col].map(
                {True: True, False: False, "True": True, "False": False}
            )
    return d


@st.cache_data
def _load_visual_manifest() -> pd.DataFrame:
    path = DATA_PROCESSED / "exp4_visual_manifest.csv"
    return pd.read_csv(path, encoding="utf-8") if path.exists() else pd.DataFrame()


@st.cache_data
def _exp4_correspondence() -> pd.DataFrame:
    """Exp 4 item_id ↔ PPCC ↔ paper-number cross-walk for the 16 items.

    Single source of truth is the ``in_exp4`` subset of
    ``data/processed/stimuli_phase1.csv``. ``paper_number`` is Hamami &
    Amalric (2024)'s own numbering (Figure S4 / Table S1); ``is_locking``
    is their ``paper_number <= 10`` locking-property flag. We render both
    as a single ``paper_label`` that encodes validity and, for invalids,
    whether the item carries the locking property.

    Returns
    -------
    pd.DataFrame
        Columns ``item_id, problem_number, paper_number, validity,
        is_locking, paper_label``, sorted invalid-then-valid by paper
        number. ``is_locking`` is a Python ``bool`` on invalids and NaN on
        valids (which have no locking property).
    """
    stim = _load_stimuli()
    exp4 = stim[stim["in_exp4"].astype(str).isin({"True", "true", "1"})].copy()
    # Same coercion the rest of the dashboard uses for this column.
    exp4["is_locking"] = exp4["is_locking"].map(
        {True: True, False: False, "True": True, "False": False}
    )
    # Column is float (NaN for non-Exp-4 rows) when read whole; all 16 Exp 4
    # items have a paper number, so the subset casts cleanly to int.
    exp4["paper_number"] = exp4["paper_number"].astype(int)

    def _paper_label(row: pd.Series) -> str:
        n = int(row["paper_number"])
        if row["validity"] == "valid":
            return f"valid #{n}"
        kind = "locking" if row["is_locking"] is True else "non-locking"
        return f"invalid #{n} ({kind})"

    exp4["paper_label"] = exp4.apply(_paper_label, axis=1)
    cols = [
        "item_id",
        "problem_number",
        "paper_number",
        "validity",
        "is_locking",
        "paper_label",
    ]
    return exp4[cols].sort_values(["validity", "paper_number"]).reset_index(drop=True)


@st.cache_data
def _visual_model_dirs() -> dict[str, list[str]]:
    """{source: [model_id, ...]} for every source dir holding exp4_visual runs.

    Cached: this globs the results tree and is consulted by three sub-tabs, so
    without caching it re-scanned the filesystem several times per rerun."""
    out: dict[str, list[str]] = {}
    for source, cfg in SOURCES.items():
        root = cfg["dir"]
        if not root.exists():
            continue
        models = sorted(
            p.parent.parent.name.replace("--", "/")
            for p in root.glob("*/exp4_visual/generations.jsonl")
        )
        if models:
            out[source] = models
    return out


def _visual_model_dirs_view() -> dict[str, list[str]]:
    """
    The exp4_visual sources the current mode may browse.

    Public mode pins the vision views to ``VISION_CANONICAL_SOURCE`` so
    supervisors cannot switch between result folders (e.g. the exploratory
    raw-cpu runs); the local research view sees every source with runs.
    """
    dirs = _visual_model_dirs()
    if _public_mode():
        return {s: m for s, m in dirs.items() if s == VISION_CANONICAL_SOURCE}
    return dirs


@st.cache_data
def _load_visual_generations(model_id: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    path = _source_dir(source) / _model_slug(model_id) / "exp4_visual" / "generations.jsonl"
    return _jsonl_to_df(path)


@st.cache_data
def _load_visual_scores(model_id: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    path = _source_dir(source) / _model_slug(model_id) / "exp4_visual" / "scores.jsonl"
    return _jsonl_to_df(path)


def _visual_png_path(problem_number: str, condition: str) -> Path | None:
    """Local pre-rendered diagram PNG (w768 preferred, w384 fallback).

    The generations' stored ``image_paths`` are cluster-absolute and do not
    resolve locally, so we reconstruct from ``problem_number`` + condition
    against ``data/processed/exp4_diagrams_png/``."""
    for width in (768, 384):
        candidate = EXP4_PNG_DIR / f"{problem_number}_{condition}_w{width}.png"
        if candidate.exists():
            return candidate
    return None


def _load_visual_labels() -> pd.DataFrame:
    """Read the vision parse-label CSV (empty frame if it does not exist yet)."""
    if not VISUAL_LABELS_PATH.exists():
        return pd.DataFrame(
            columns=[
                *VISUAL_LABEL_KEY, "parsed_letter", "status", "label",
                "human_answer", "note", "gen_text_sha256", "timestamp_utc",
            ]
        )
    return pd.read_csv(VISUAL_LABELS_PATH, encoding="utf-8")


def _save_visual_label(record: dict) -> None:
    """Upsert one vision label keyed by (model_id, item_id, image_condition).

    Writes to ``results/parse_audit/parse_audit_labels_visual.csv`` only —
    never ``data/``. Consumed by ``13c_apply_human_labels_visual``."""
    labels = _load_visual_labels()
    if not labels.empty:
        key_mask = (
            (labels.get("model_id") == record["model_id"])
            & (labels.get("item_id") == record["item_id"])
            & (labels.get("image_condition") == record["image_condition"])
        )
        labels = labels[~key_mask]
    labels = pd.concat([labels, pd.DataFrame([record])], ignore_index=True)
    PARSE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(VISUAL_LABELS_PATH, index=False, encoding="utf-8")


def _visual_predicted_by_regime(
    responses: pd.DataFrame, model_id: str, item_id: str, condition: str
) -> dict[str, object]:
    """{regime: predicted_index} for one (model, item, condition) cell."""
    sub = responses[
        (responses["model_id"] == model_id)
        & (responses["item_id"] == item_id)
        & (responses["image_condition"] == condition)
    ]
    out: dict[str, object] = {}
    for regime in VISUAL_REGIME_ORDER:
        r = sub[sub["regime"] == regime]
        if not r.empty:
            out[regime] = r.iloc[0]["predicted_index"]
    return out


def _viz_accuracy_subtab(responses: pd.DataFrame) -> None:
    st.markdown(
        "Per-condition accuracy by model and regime. The locking-bias metrics "
        "(`table10`, computed by `14c`) are shown below when present."
    )
    regime = st.selectbox(
        "Regime", VISUAL_REGIME_ORDER,
        index=VISUAL_REGIME_ORDER.index("dc_pmi"),
        format_func=lambda r: REGIME_LABELS.get(r, r), key="viz_acc_regime",
    )
    sub = responses[responses["regime"] == regime]
    acc = _accuracy_table(sub, ["model_id", "image_condition"])
    if acc.empty:
        st.info("No accuracy rows for this regime yet.")
    else:
        acc = acc.assign(model=acc["model_id"].map(_short_model))
        fig = px.bar(
            acc, x="model", y="accuracy", color="image_condition",
            barmode="group", error_y=acc["ci_hi"] - acc["accuracy"],
            error_y_minus=acc["accuracy"] - acc["ci_lo"],
            category_orders={"image_condition": IMAGE_CONDITIONS},
            title=f"Accuracy by image condition — {REGIME_LABELS.get(regime, regime)}",
        )
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(_style_fig(fig), use_container_width=True)

    table10 = _load_table("table10_exp4_visual_accuracy.csv")
    if not table10.empty:
        st.markdown("**`table10` — rates by model × regime × image_condition (Wilson CI)**")
        st.dataframe(table10, hide_index=True, use_container_width=True)
    else:
        st.caption("Run `python -m src.14c_phase2b_visual_accuracy` to build table10.")


def _viz_figure(name: str, caption: str) -> None:
    fp = RESULTS / "figures" / name
    if fp.exists():
        st.image(str(fp), caption=caption, use_container_width=True)
    else:
        st.caption(f"`{name}` not found — run its script to generate it.")


def _viz_headline_subtab() -> None:
    st.markdown(
        "Headline locking-bias results. The paper-faithful metric "
        "`locked_config_commitment` is defined on the 4 locking-invalid items; "
        "the per-model McNemar (`table06`) is descriptive (N=4), and the "
        "panel mixed-effects model (`table09`) is the powered headline."
    )
    table06 = _load_table("table06_exp4_visual_paired.csv")
    if not table06.empty:
        st.markdown("**`table06` — per-model paired McNemar (descriptive)**")
        st.dataframe(table06, hide_index=True, use_container_width=True)
    table09 = _load_table("table09_exp4_visual_panel.csv")
    if not table09.empty:
        st.markdown("**`table09` — panel mixed-effects + pooled McNemar (headline)**")
        st.dataframe(table09, hide_index=True, use_container_width=True)
    else:
        st.caption("Run `python -m src.14b_phase2b_visual_panel` to build table09.")
    c1, c2 = st.columns(2)
    with c1:
        _viz_figure("fig09_exp4_visual_paired.png", "fig09 · per-model paired effect")
        _viz_figure("fig12_exp4_visual_accuracy.png", "fig12 · per-condition rates")
    with c2:
        _viz_figure("fig11_exp4_visual_panel.png", "fig11 · panel coefficient")
        _viz_figure("fig14_exp4_visual_cross_model_bias.png", "fig14 · bias vs scale")


def _viz_diagram_subtab(responses: pd.DataFrame) -> None:
    st.markdown(
        "The two diagrams a model saw for each Exp 4 item, side by side, with "
        "each regime's pick under each condition. Every verbal inference was "
        "paired with **one diagram of its premises**. In Hamami & Amalric "
        "(2024) this was *between-subjects* (a locked group and a non-locked "
        "group each saw one column); here we show **both** to every model and "
        "compare within-model (paired)."
    )
    st.info(
        "**`locked` / `non-locked` describes the *diagram*, not the "
        "inference** — and it is a *genuine* geometric distinction only for "
        "the 4 **invalid-with-locking** items (`is_locking = True`). There the "
        "counterexample to the locked diagram requires *scaling* the circles, "
        "while the non-locked one is reachable by *translating* them. For the "
        "other 12 items (all 8 valid items + the 4 invalid-without-locking "
        "items) there is **no** genuine locked/non-locked configuration: the "
        "two diagrams were drawn as similar as possible (circles in the exact "
        "same position, only points A/B move per the premisses), so the tag "
        "there merely records *which human group received that diagram*."
    )
    with st.expander("Item ↔ PPCC ↔ paper number (H&A 2024, Fig S4 / Table S1)"):
        corr_disp = _exp4_correspondence().copy()
        corr_disp["is_locking"] = (
            corr_disp["is_locking"].map({True: "yes", False: "no"}).fillna("— (n/a)")
        )
        st.dataframe(
            corr_disp.rename(
                columns={
                    "problem_number": "PPCC",
                    "paper_number": "paper #",
                    "paper_label": "paper label",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    model_dirs = _visual_model_dirs_view()
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return
    sources = list(model_dirs.keys())
    c0, c1, c2 = st.columns([1, 2, 2])
    source = c0.selectbox("Source", sources, key="viz_diag_src")
    models = model_dirs[source]
    model_id = c1.selectbox("Model", models, format_func=_short_model, key="viz_diag_model")
    gens = _load_visual_generations(model_id, source)
    if gens.empty:
        st.info("No generations for this model.")
        return
    items = sorted(gens["item_id"].dropna().unique())
    item_id = c2.selectbox("Item", items, key="viz_diag_item")

    item_gens = gens[gens["item_id"] == item_id]
    problem_number = (
        str(item_gens.iloc[0].get("problem_number", "")) if not item_gens.empty else ""
    )
    validity = str(item_gens.iloc[0].get("validity", "")) if not item_gens.empty else ""

    sel = _exp4_correspondence().query("item_id == @item_id")
    paper_label = str(sel.iloc[0]["paper_label"]) if not sel.empty else "?"
    # NaN (valid items) and False (non-locking invalids) must both read as
    # "not a genuine locked config"; only the Python ``True`` qualifies.
    genuine_lock = (not sel.empty) and (sel.iloc[0]["is_locking"] is True)

    st.caption(
        f"`{item_id}` · {problem_number} · **{paper_label}** · validity={validity}"
    )
    if genuine_lock:
        st.success(
            "This item **has the locking property**: the two diagrams below are "
            "*genuine* locked vs non-locked configurations — this is the actual "
            "Exp 4 manipulation."
        )
    else:
        kind = "valid" if validity == "valid" else "invalid-without-locking"
        st.caption(
            f"This is a **{kind}** (control) item: it has **no** genuine "
            "locked/non-locked configuration. The two diagrams are the "
            "near-identical stimuli the locked vs non-locked human groups saw."
        )

    if genuine_lock:
        condition_headers = {
            "locked": "locked · genuine locked configuration",
            "nonlocked": "non-locked · genuine non-locked configuration",
        }
    else:
        condition_headers = {
            "locked": "locked · locked-group diagram (not a genuine locked config)",
            "nonlocked": (
                "non-locked · non-locked-group diagram (not a genuine non-locked config)"
            ),
        }
    cols = st.columns(2)
    for col, condition in zip(cols, IMAGE_CONDITIONS):
        with col:
            st.markdown(f"**{condition_headers[condition]}**")
            png = _visual_png_path(problem_number, condition)
            if png is not None:
                st.image(str(png), use_container_width=True)
            else:
                st.caption(f"No local PNG for {problem_number}_{condition}.")
            preds = _visual_predicted_by_regime(responses, model_id, item_id, condition)
            for regime in VISUAL_REGIME_ORDER:
                idx = preds.get(regime)
                letter = (
                    _OPTION_LETTERS[int(idx)]
                    if idx is not None and pd.notna(idx)
                    else "—"
                )
                st.markdown(
                    f"&nbsp;&nbsp;{REGIME_LABELS.get(regime, regime)}: `({letter})`"
                )
            crow = item_gens[item_gens["image_condition"] == condition]
            if not crow.empty:
                with st.expander("Verbalized generation"):
                    st.text(crow.iloc[0].get("generated_text", "") or "(empty)")


# ─── vision parse audit (mirrors the Phase-1 Parse Audit, on image_condition) ──
#
# Same design as ``_tab_parse_audit`` — a Triage table plus a one-click Rapid
# review — but the review axis is ``image_condition`` (locked/nonlocked) instead
# of the CoT ``variant``, the data is the exp4_visual JSONL + the vision
# responses CSV, and verdicts persist to ``parse_audit_labels_visual.csv`` via
# ``_save_visual_label``. Axis-agnostic leaves are reused (``_reparse``,
# ``_render_glassbox``, ``_audit_outcome``, ``_review_display``,
# ``get_option_letters`` and the status constants). Distinct widget/session keys
# (``vaudit_*`` / ``vrr_*``) keep it from clashing with the Phase-1 audit.

VISUAL_AUDIT_KEY = ["model_id", "item_id", "image_condition"]


def _load_visual_worklist() -> pd.DataFrame:
    """Read the 13b sampling worklist (empty frame if it does not exist yet)."""
    if VISUAL_PARSE_AUDIT_WORKLIST.exists():
        return pd.read_csv(VISUAL_PARSE_AUDIT_WORKLIST, encoding="utf-8")
    return pd.DataFrame()


@st.cache_data
def _visual_item_correct_map() -> dict[str, int]:
    """{item_id: correct_answer_index}, taken from the vision responses CSV.

    The generations JSONL carries no correctness column, so correctness for the
    audit frame comes from the responses table (constant per item across
    condition and regime)."""
    resp = _load_visual_responses()
    if resp.empty or "correct_answer_index" not in resp.columns:
        return {}
    sub = resp.dropna(subset=["correct_answer_index"]).drop_duplicates("item_id")
    return {
        str(i): int(c) for i, c in zip(sub["item_id"], sub["correct_answer_index"])
    }


def _attach_visual_review_state(
    df: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """Add ``review_label`` / ``review_answer`` / ``reviewed`` to ``df``, joined
    on (model_id, item_id, image_condition). Mirror of ``_attach_review_state``."""
    df = df.copy()
    if labels.empty or df.empty:
        df["review_label"] = ""
        df["review_answer"] = ""
        df["reviewed"] = False
        return df
    lookup = {
        (r["model_id"], r["item_id"], r["image_condition"]): (
            str(r["label"]),
            _clean_letter(r.get("human_answer")),
        )
        for _, r in labels.iterrows()
        if pd.notna(r.get("label"))
    }
    df["review_label"] = [
        lookup.get((m, i, c), ("", ""))[0]
        for m, i, c in zip(df["model_id"], df["item_id"], df["image_condition"])
    ]
    df["review_answer"] = [
        lookup.get((m, i, c), ("", ""))[1]
        for m, i, c in zip(df["model_id"], df["item_id"], df["image_condition"])
    ]
    df["reviewed"] = df["review_label"].str.len() > 0
    return df


@st.cache_data
def _build_visual_audit_frame(
    model_sources: tuple[tuple[str, str], ...],
) -> pd.DataFrame:
    """Re-parse every exp4_visual generation for the given (source, model) pairs.

    One row per (source, model, item, image_condition) with the live parse
    status, correctness and a drift flag vs the stored ``parsed_index``. Mirrors
    ``_build_audit_frame``; ``n_conclusions`` is fixed (vision items are all
    circle-conclusion → ``VISUAL_N_CONCLUSIONS``). Cached on the (source, model)
    pairs so the sweep runs once per selection."""
    correct = _visual_item_correct_map()
    rows: list[dict] = []
    for source, model_id in model_sources:
        gens = _load_visual_generations(model_id, source)
        if gens.empty or "item_id" not in gens.columns:
            continue
        for _, g in gens.iterrows():
            item_id = str(g["item_id"])
            condition = str(g.get("image_condition", ""))
            text = g.get("generated_text", "") or ""
            trace = _reparse(text, VISUAL_N_CONCLUSIONS, g.get("finish_reason"))
            correct_idx = correct.get(item_id)
            stored_raw = g.get("parsed_index")
            stored_val = None if pd.isna(stored_raw) else int(stored_raw)
            decision = trace.decision_index
            rows.append(
                {
                    "source": source,
                    "model_id": model_id,
                    "item_id": item_id,
                    "image_condition": condition,
                    "validity": g.get("validity"),
                    "is_locking": g.get("is_locking"),
                    "problem_number": g.get("problem_number"),
                    "finish_reason": g.get("finish_reason"),
                    "status": trace.status,
                    "parsed_letter": trace.decision_letter,
                    "decision_index": decision,
                    "correct_answer_index": correct_idx,
                    "correct": (
                        None
                        if decision is None or correct_idx is None
                        else int(decision) == int(correct_idx)
                    ),
                    "stored_index": stored_val,
                    "drift": stored_val != decision,
                    "text_tail": " ".join(str(text).split())[-160:],
                }
            )
    return pd.DataFrame(rows)


def _render_visual_audit_summary(audit: pd.DataFrame) -> None:
    n = len(audit)
    committed = int(audit["decision_index"].notna().sum())
    review = int(audit["status"].isin(REVIEW_STATUSES).sum())
    drift = int(audit["drift"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Generations", f"{n:,}")
    c2.metric("Committed", f"{committed / n:.1%}" if n else "—")
    c3.metric("Need review", f"{review:,}")
    c4.metric("Parser drift", f"{drift:,}")
    if drift:
        st.warning(
            f"{drift} stored parse(s) disagree with the current parser. Rebuild "
            "the responses CSV "
            "(`python -m src.13_compute_phase2b_visual_responses`)."
        )


def _render_visual_status_chart(audit: pd.DataFrame) -> None:
    tmp = audit.assign(model_short=audit["model_id"].map(_short_model))
    counts = tmp.groupby(["model_short", "status"]).size().reset_index(name="n")
    counts["Status"] = counts["status"].map(lambda s: PARSE_STATUS_LABELS.get(s, s))
    color_map = {PARSE_STATUS_LABELS.get(s, s): c for s, c in _STATUS_COLOR.items()}
    fig = px.bar(
        counts,
        x="model_short",
        y="n",
        color="Status",
        color_discrete_map=color_map,
        labels={"model_short": "Model", "n": "Generations"},
        height=380,
    )
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)


def _render_visual_finish_matrix(audit: pd.DataFrame) -> None:
    tmp = audit.copy()
    tmp["Outcome"] = tmp["status"].map(_audit_outcome)
    tmp["finish_reason"] = tmp["finish_reason"].fillna("(none)").astype(str)
    matrix = pd.crosstab(tmp["finish_reason"], tmp["Outcome"])
    st.dataframe(matrix, use_container_width=True)
    st.caption(
        "Truncated generations (`max_new_tokens`) that still 'committed' are the "
        "false-positive danger zone; the runner disables the Tier-2 fallback there."
    )


def _render_visual_worklist_coverage(worklist: pd.DataFrame) -> None:
    """Per-model labeling progress against the 13b sampling worklist."""
    wl = _attach_visual_review_state(worklist, _load_visual_labels())
    total = len(wl)
    done = int(wl["reviewed"].sum())
    st.progress(
        done / total if total else 0.0,
        text=f"Worklist labeled: {done}/{total}"
        + (f"  ({done / total:.0%})" if total else ""),
    )
    wl["Model"] = wl["model_id"].map(_short_model)
    rows = []
    for model, sub in wl.groupby("Model"):
        succ = sub[sub["worklist_reason"] == "precision_sample"]
        fail = sub[sub["worklist_reason"] == "failure_census"]
        rows.append(
            {
                "Model": model,
                "Successes labeled": f"{int(succ['reviewed'].sum())}/{len(succ)}",
                "Failures labeled": f"{int(fail['reviewed'].sum())}/{len(fail)}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_visual_label_widget(
    model_id: str,
    item_id: str,
    condition: str,
    trace: ParseTrace,
    allowed_letters: list[str],
    gen_text: str,
) -> None:
    """Record a human verdict on a vision parse and persist it (fingerprinted).

    Mirror of ``_render_label_widget`` keyed on ``image_condition``; the stored
    fingerprint lets ``13c_apply_human_labels_visual`` refuse to apply a verdict
    to a *different* generation after a re-run."""
    labels = _load_visual_labels()
    prior = (
        labels[
            (labels.get("model_id") == model_id)
            & (labels.get("item_id") == item_id)
            & (labels.get("image_condition") == condition)
        ]
        if not labels.empty
        else pd.DataFrame()
    )
    prior_label = str(prior.iloc[0]["label"]) if not prior.empty else ""
    prior_answer = (
        _clean_letter(prior.iloc[0].get("human_answer")) if not prior.empty else ""
    )
    prior_note = str(prior.iloc[0].get("note", "")) if not prior.empty else ""

    if trace.decision_letter is None:
        question = "Did the model commit to a final answer?"
        opt_keys = ["—", "no_answer", "missed"]
        display = {
            "—": "—",
            "no_answer": "No final answer",
            "missed": "Yes — the parser missed it",
        }
        correct_keys = {"missed"}
        canonical_of = {"no_answer": "correct", "missed": "wrong"}
        prior_key = {"correct": "no_answer", "wrong": "missed"}.get(prior_label, "—")
    else:
        letter = trace.decision_letter
        question = f"Is ({letter}) the model's actual final answer?"
        opt_keys = ["—", "right", "wrong"]
        display = {
            "—": "—",
            "right": f"Yes — ({letter}) is correct",
            "wrong": "No — it chose a different letter",
        }
        correct_keys = {"wrong"}
        canonical_of = {"right": "correct", "wrong": "wrong"}
        prior_key = {"correct": "right", "wrong": "wrong"}.get(prior_label, "—")

    st.markdown("**Your verdict on this parse**")
    if not prior.empty:
        saved = display.get(prior_key, prior_label)
        if prior_answer:
            saved += f" → ({prior_answer})"
        st.caption(f"Saved: **{saved}**")

    key_suffix = f"{model_id}_{item_id}_{condition}"
    choice = st.radio(
        question,
        opt_keys,
        index=opt_keys.index(prior_key) if prior_key in opt_keys else 0,
        format_func=lambda o: display[o],
        key=f"vlbl_{key_suffix}",
    )
    corrected = ""
    if choice in correct_keys:
        letters = list(allowed_letters)
        idx = letters.index(prior_answer) if prior_answer in letters else 0
        corrected = st.selectbox(
            "Which letter did the model actually choose?",
            letters,
            index=idx,
            format_func=lambda c: f"({c})",
            key=f"vcorr_{key_suffix}",
        )
    note = st.text_input(
        "Note (optional)",
        value=prior_note if prior_note and prior_note != "nan" else "",
        key=f"vnote_{key_suffix}",
    )
    if st.button("Save verdict", key=f"vsave_{key_suffix}"):
        if choice == "—":
            st.warning("Pick a verdict before saving.")
            return
        if choice == "no_answer":
            human_answer = "none"
        elif choice in correct_keys:
            human_answer = corrected
        else:  # "right"
            human_answer = trace.decision_letter or ""
        _save_visual_label(
            {
                "model_id": model_id,
                "item_id": item_id,
                "image_condition": condition,
                "parsed_letter": trace.decision_letter or "",
                "status": trace.status,
                "label": canonical_of[choice],
                "human_answer": human_answer,
                "note": note,
                "gen_text_sha256": text_fingerprint(gen_text),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        shown = f"({human_answer})" if human_answer != "none" else "no final answer"
        st.success(f"Saved: {shown} for {item_id} · {condition}.")


def _render_visual_audit_detail(audit_row: pd.Series) -> None:
    model_id = str(audit_row["model_id"])
    item_id = str(audit_row["item_id"])
    condition = str(audit_row["image_condition"])
    source = (
        str(audit_row["source"])
        if "source" in audit_row.index and pd.notna(audit_row.get("source"))
        else DEFAULT_SOURCE
    )
    gens = _load_visual_generations(model_id, source)
    if gens.empty:
        st.info("No generations file for this model.")
        return
    match = gens[(gens["item_id"] == item_id) & (gens["image_condition"] == condition)]
    if match.empty:
        st.info("Generation record not found.")
        return
    gr = match.iloc[0]
    text = gr.get("generated_text", "") or ""
    trace = _reparse(text, VISUAL_N_CONCLUSIONS, gr.get("finish_reason"))

    st.markdown(f"#### {item_id}  ·  {_short_model(model_id)}  ·  `{condition}`")
    img_col, gb_col, lbl_col = st.columns([2, 3, 2])
    with img_col:
        png = _visual_png_path(str(gr.get("problem_number", "")), condition)
        if png is not None:
            st.image(str(png), use_container_width=True)
        else:
            st.caption("No local PNG.")
    with gb_col:
        _render_glassbox(text, trace)
    with lbl_col:
        with st.container(border=True):
            _render_visual_label_widget(
                model_id,
                item_id,
                condition,
                trace,
                get_option_letters(VISUAL_N_CONCLUSIONS),
                text,
            )


def _render_visual_triage(audit: pd.DataFrame) -> None:
    audit = _attach_visual_review_state(audit, _load_visual_labels())
    worklist = _load_visual_worklist()

    scope = st.radio(
        "Scope",
        ["Worklist (sampled)", "All generations"],
        index=0 if not worklist.empty else 1,
        horizontal=True,
        key="vaudit_scope",
        help="Worklist = the statistically-sampled set (`13b`): failures censused "
        "+ a per-model success sample. Label this set to keep the precision "
        "guarantee.",
    )
    if scope == "Worklist (sampled)" and worklist.empty:
        st.info(
            "No worklist found — run `python -m src.13b_sample_parse_audit_visual` "
            "to generate one. Showing all generations instead."
        )
        scope = "All generations"
    if scope == "Worklist (sampled)":
        _render_visual_worklist_coverage(worklist)
        keys = worklist[VISUAL_AUDIT_KEY].drop_duplicates()
        audit = audit.merge(keys, on=VISUAL_AUDIT_KEY, how="inner").reset_index(
            drop=True
        )

    review_filter = st.radio(
        "Review state",
        ["All", "Unreviewed only", "Reviewed only"],
        horizontal=True,
        key="vaudit_review_filter",
        help="Hide rows you have already judged so you don't re-verify them.",
    )
    if scope == "All generations":
        statuses = st.multiselect(
            "Statuses to review",
            list(PARSE_STATUS_LABELS),
            default=list(REVIEW_STATUSES),
            format_func=lambda s: PARSE_STATUS_LABELS.get(s, s),
            key="vaudit_status",
        )
        matched = audit[audit["status"].isin(statuses)]
    else:
        matched = audit

    n_reviewed = int(matched["reviewed"].sum())
    sub = matched
    if review_filter == "Unreviewed only":
        sub = matched[~matched["reviewed"]]
    elif review_filter == "Reviewed only":
        sub = matched[matched["reviewed"]]
    sub = sub.reset_index(drop=True)

    st.markdown(
        f"**{len(sub):,}** shown  ·  {n_reviewed:,} of {len(matched):,} "
        "already reviewed."
    )
    if sub.empty:
        st.caption("Nothing to review here — try a different filter.")
        return

    disp = sub.copy()
    disp["Model"] = disp["model_id"].map(_short_model)
    disp["Status"] = disp["status"].map(lambda s: PARSE_STATUS_LABELS.get(s, s))
    disp["Reviewed"] = [
        _review_display(lab, ans)
        for lab, ans in zip(disp["review_label"], disp["review_answer"])
    ]
    cols = [
        "Reviewed", "Model", "item_id", "image_condition", "Status",
        "parsed_letter", "finish_reason", "correct", "drift", "text_tail",
    ]
    event = st.dataframe(
        disp[[c for c in cols if c in disp.columns]],
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        use_container_width=True,
        height=300,
        column_config={
            "Reviewed": st.column_config.TextColumn(
                "Reviewed", width="small", help="Your saved verdict for this row."
            ),
            "correct": st.column_config.CheckboxColumn("Correct"),
            "drift": st.column_config.CheckboxColumn("Drift"),
            "text_tail": st.column_config.TextColumn(
                "Text tail (last 160 chars)", width="large"
            ),
        },
    )
    if not event.selection.rows:
        st.caption(
            "Select a row to open the glass-box parse view and record a verdict."
        )
        return
    sel = event.selection.rows[0]
    if sel >= len(sub):
        st.caption("Selection cleared after the table updated — pick a row again.")
        return
    st.markdown("---")
    _render_visual_audit_detail(sub.iloc[sel])


def _render_visual_audit_cross_regime() -> None:
    responses = _load_visual_responses()
    if responses.empty:
        st.info("No vision responses to compare across regimes.")
        return
    piv = (
        responses.pivot_table(
            index=VISUAL_AUDIT_KEY,
            columns="regime",
            values="predicted_index",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    for regime in VISUAL_REGIME_ORDER:
        if regime not in piv.columns:
            piv[regime] = np.nan

    def _agree(a: object, b: object) -> float:
        if pd.isna(a) or pd.isna(b):
            return float("nan")
        return float(int(a) == int(b))

    piv["verb_vs_raw"] = piv.apply(
        lambda r: _agree(r["verbalized_fc"], r["raw_logprob"]), axis=1
    )
    comparable = piv[piv["verb_vs_raw"].notna()]
    if comparable.empty:
        st.info(
            "No cells have both a parsed verbalized response and a raw-logprob "
            "score."
        )
        return
    agree_rate = float(comparable["verb_vs_raw"].mean())
    c1, c2 = st.columns(2)
    c1.metric("Verbalized vs raw-logprob agreement", f"{agree_rate:.1%}")
    c2.metric("Comparable cells", f"{len(comparable):,}")

    disagree = comparable[comparable["verb_vs_raw"] == 0.0].copy()
    if disagree.empty:
        st.caption("No verbalized/logprob disagreements.")
        return

    def _letter(idx: object) -> str:
        return f"({_OPTION_LETTERS[int(idx)]})" if pd.notna(idx) else "—"

    disagree["Model"] = disagree["model_id"].map(_short_model)
    disagree["Verbalized"] = disagree["verbalized_fc"].map(_letter)
    disagree["Raw logprob"] = disagree["raw_logprob"].map(_letter)
    disagree["DC-PMI"] = disagree["dc_pmi"].map(_letter)
    st.markdown(
        f"**{len(disagree):,}** cell(s) where the verbalized parse and logprob "
        "choice disagree:"
    )
    show = [
        c for c in ["Model", "item_id", "image_condition", "validity",
                    "Verbalized", "Raw logprob", "DC-PMI"]
        if c in disagree.columns
    ]
    st.dataframe(disagree[show], hide_index=True, use_container_width=True)


def _render_visual_labels_panel() -> None:
    labels = _load_visual_labels()
    st.metric("Saved vision parse labels", len(labels))
    if labels.empty:
        st.caption(
            "No labels yet. Select a row in the triage table (or use Rapid "
            "review) and save a verdict — labels are written to "
            "`results/parse_audit/parse_audit_labels_visual.csv`."
        )
        return
    st.download_button(
        "Download vision labels CSV",
        labels.to_csv(index=False).encode("utf-8"),
        file_name="parse_audit_labels_visual.csv",
        mime="text/csv",
        key="dl_visual_labels",
    )
    st.dataframe(labels, hide_index=True, use_container_width=True)


# ── vision Rapid Review: fast one-by-one parse auditing (fragment-isolated) ───


def _vrr_record(label: str, human_answer: str) -> None:
    """Save a verdict for the current vision rapid-review item and advance."""
    cur = st.session_state.get("vrr_current")
    if cur is None:
        return
    model_id, item_id, condition, status, decision_letter, gen_sha = cur
    _save_visual_label(
        {
            "model_id": model_id,
            "item_id": item_id,
            "image_condition": condition,
            "parsed_letter": decision_letter or "",
            "status": status,
            "label": label,
            "human_answer": human_answer,
            "note": "",
            "gen_text_sha256": gen_sha,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    st.session_state.setdefault("vrr_done", {})[(model_id, item_id, condition)] = (
        label,
        human_answer,
    )
    st.session_state["vrr_cursor"] = int(st.session_state.get("vrr_cursor", 0)) + 1


def _vrr_nav(delta: int) -> None:
    """Move the vision rapid-review cursor without saving (Back / Skip)."""
    n = len(st.session_state.get("vrr_queue", []))
    cur = int(st.session_state.get("vrr_cursor", 0))
    st.session_state["vrr_cursor"] = max(0, min(cur + delta, n))


def _vrr_build_queue(
    scope: str, model_sources: tuple[tuple[str, str], ...], outcome: str
) -> list[tuple]:
    """Build the ordered (source, model, item, image_condition) review queue."""
    src_of = {m: s for s, m in model_sources}
    wanted_models = set(src_of)
    if scope == "Worklist (sampled)":
        frame = _load_visual_worklist()
        if frame.empty:
            return []
        frame = frame[frame["model_id"].isin(wanted_models)].copy()
        if outcome == "Failures only":
            frame = frame[frame["parse_outcome"] == "failure"]
        elif outcome == "Successes only":
            frame = frame[frame["parse_outcome"] == "success"]
    else:
        frame = _build_visual_audit_frame(tuple(model_sources))
        if frame.empty:
            return []
        frame = frame[frame["status"].isin(REVIEW_STATUSES)]
        if outcome == "Failures only":
            frame = frame[frame["decision_index"].isna()]
        elif outcome == "Successes only":
            frame = frame[frame["decision_index"].notna()]

    # The worklist has no ``source`` column; resolve each model's folder from
    # the selection so the queue can reload the right generations file.
    frame["source"] = frame["model_id"].map(src_of).fillna(DEFAULT_SOURCE)
    frame = _attach_visual_review_state(frame, _load_visual_labels())
    frame = frame[~frame["reviewed"]].sort_values(
        ["source", "model_id", "item_id", "image_condition"]
    )
    return list(
        frame[["source", "model_id", "item_id", "image_condition"]].itertuples(
            index=False, name=None
        )
    )


@st.fragment
def _visual_rapid_fragment() -> None:
    """One item + a one-click verdict bar. Reruns in isolation between verdicts."""
    queue = st.session_state.get("vrr_queue", [])
    cursor = int(st.session_state.get("vrr_cursor", 0))
    n = len(queue)
    done = len(st.session_state.get("vrr_done", {}))
    st.progress(
        min(cursor, n) / n if n else 0.0,
        text=f"Position {min(cursor, n)}/{n}  ·  {done} saved this session",
    )
    if cursor >= n:
        st.success(
            "Queue complete. Use **Rebuild queue** above to pick up skipped items."
        )
        st.button("Back", on_click=_vrr_nav, args=(-1,), key="vrr_back_end")
        return

    source, model_id, item_id, condition = queue[cursor]
    gens = _load_visual_generations(model_id, source)
    gmatch = (
        gens[(gens["item_id"] == item_id) & (gens["image_condition"] == condition)]
        if not gens.empty
        else pd.DataFrame()
    )
    if gmatch.empty:
        st.warning(f"No generation record for {item_id} / {condition} — skip it.")
        st.button("Skip", on_click=_vrr_nav, args=(1,), key=f"vrr_skipmissing_{cursor}")
        return

    gr = gmatch.iloc[0]
    text = gr.get("generated_text", "") or ""
    allowed = get_option_letters(VISUAL_N_CONCLUSIONS)
    trace = _reparse(text, VISUAL_N_CONCLUSIONS, gr.get("finish_reason"))
    st.session_state["vrr_current"] = (
        model_id, item_id, condition, trace.status, trace.decision_letter,
        text_fingerprint(text),
    )

    correct_index = _visual_item_correct_map().get(item_id)
    correct_letter = (
        _OPTION_LETTERS[correct_index]
        if correct_index is not None and 0 <= correct_index < len(_OPTION_LETTERS)
        else "?"
    )
    st.markdown(
        f"#### {item_id}  ·  {_short_model(model_id)}  ·  `{condition}`  ·  _{source}_"
    )
    st.markdown(f"**Expected answer:**  `({correct_letter})`")
    img_col, gb_col = st.columns([2, 3])
    with img_col:
        png = _visual_png_path(str(gr.get("problem_number", "")), condition)
        if png is not None:
            st.image(str(png), use_container_width=True)
    with gb_col:
        _render_glassbox(text, trace)

    prior = st.session_state.get("vrr_done", {}).get((model_id, item_id, condition))
    if prior:
        extra = f" → ({prior[1]})" if prior[1] not in ("", "none") else ""
        st.caption(f"Saved this session: {prior[0]}{extra}")

    st.markdown("**Record verdict** — one click saves and advances:")
    cols = st.columns([2] + [1] * len(allowed))
    if trace.decision_letter is None:
        st.caption("Parser found no answer — pick the model's actual answer, or none.")
        cols[0].button(
            "No final answer", on_click=_vrr_record, args=("correct", "none"),
            key=f"vrr_na_{cursor}", use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})", on_click=_vrr_record, args=("wrong", letter),
                key=f"vrr_miss_{letter}_{cursor}", use_container_width=True,
            )
    else:
        d = trace.decision_letter
        st.caption(f"Parser committed to ({d}) — confirm, or pick the actual answer.")
        cols[0].button(
            f"Correct ({d})", on_click=_vrr_record, args=("correct", d),
            key=f"vrr_ok_{cursor}", type="primary", use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})", on_click=_vrr_record, args=("wrong", letter),
                key=f"vrr_wrong_{letter}_{cursor}", use_container_width=True,
            )

    nav1, nav2, _sp = st.columns([1, 1, 6])
    nav1.button(
        "Back", on_click=_vrr_nav, args=(-1,), key=f"vrr_back_{cursor}",
        disabled=cursor == 0, use_container_width=True,
    )
    nav2.button(
        "Skip", on_click=_vrr_nav, args=(1,), key=f"vrr_skip_{cursor}",
        use_container_width=True,
    )


def _render_visual_rapid_review(
    model_sources: tuple[tuple[str, str], ...],
) -> None:
    st.caption(
        "Set up the queue once, then judge each item with a single click. Only "
        "the current item repaints between verdicts (no table reload)."
    )
    worklist = _load_visual_worklist()
    c1, c2, c3 = st.columns([2, 2, 1])
    scope = c1.selectbox(
        "Scope",
        ["Worklist (sampled)", "All review-needed"],
        index=0 if not worklist.empty else 1,
        key="vrr_scope",
    )
    outcome = c2.selectbox(
        "Items", ["All", "Failures only", "Successes only"], key="vrr_outcome"
    )
    rebuild = c3.button("Rebuild queue", key="vrr_rebuild")

    sig = (scope, outcome, model_sources)
    if (
        rebuild
        or st.session_state.get("vrr_sig") != sig
        or "vrr_queue" not in st.session_state
    ):
        st.session_state["vrr_queue"] = _vrr_build_queue(scope, model_sources, outcome)
        st.session_state["vrr_cursor"] = 0
        st.session_state["vrr_sig"] = sig
        st.session_state["vrr_done"] = {}

    if not st.session_state["vrr_queue"]:
        st.info(
            "No unreviewed items in this queue. Adjust the setup above, or label "
            "more in Triage mode."
        )
        return

    st.markdown("---")
    _visual_rapid_fragment()


def _viz_labeling_subtab() -> None:
    st.markdown(
        "Audit the verbalized-FC parse on the vision generations and record a "
        "verdict — same workflow as the Phase-1 **Parse Audit** tab (a triage "
        "table or a one-click rapid review), keyed on `image_condition`. "
        "Verdicts are stamped with the generation fingerprint and saved to "
        "`results/parse_audit/parse_audit_labels_visual.csv`; apply them with "
        "`python -m src.13c_apply_human_labels_visual`."
    )
    model_dirs = _visual_model_dirs_view()
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return

    c0, c1 = st.columns([1, 3])
    source = c0.selectbox("Source", list(model_dirs), key="vaudit_src")
    models_all = model_dirs[source]
    models = c1.multiselect(
        "Models", models_all, default=models_all, format_func=_short_model,
        key="vaudit_models",
    )
    if not models:
        st.info("Select at least one model.")
        return
    model_sources = tuple((source, m) for m in models)

    mode = st.radio(
        "Mode",
        ["Triage table", "Rapid review"],
        horizontal=True,
        key="vaudit_mode",
        help="Rapid review = fast one-by-one labeling, a single click per item.",
    )
    if mode == "Rapid review":
        _render_visual_rapid_review(model_sources)
        return

    audit = _build_visual_audit_frame(model_sources)
    if audit.empty:
        st.info("No exp4_visual generations for the selected models.")
        return

    _render_visual_audit_summary(audit)
    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.subheader("Parse status by model")
        _render_visual_status_chart(audit)
    with right:
        st.subheader("finish_reason × parse outcome")
        _render_visual_finish_matrix(audit)
    st.markdown("---")
    st.subheader("Triage — generations needing review")
    _render_visual_triage(audit)
    st.markdown("---")
    st.subheader("Cross-regime coherence")
    _render_visual_audit_cross_regime()
    st.markdown("---")
    st.subheader("Manual labels")
    _render_visual_labels_panel()


def _viz_supplementary_subtab() -> None:
    st.markdown("Cross-regime agreement and the vision↔human accuracy correlation.")
    _viz_figure(
        "fig13_exp4_visual_regime_agreement.png",
        "fig13 · inter-regime agreement (per model × condition)",
    )
    t11 = _load_table("table11_exp4_visual_regime_agreement.csv")
    if not t11.empty:
        with st.expander("table11 — regime agreement"):
            st.dataframe(t11, hide_index=True, use_container_width=True)
    st.divider()
    st.warning(
        "Human Exp 4 is **between-subjects** (locked-group vs nonlocked-group saw "
        "different diagrams) while the LLM design is within-model. The scatter "
        "below is a per-item **accuracy** correlation only — no item-level human "
        "*bias* correlation is claimed (see methodology, 2026-06-22)."
    )
    _viz_figure(
        "fig15_exp4_visual_human_correlation.png",
        "fig15 · per-item vision↔human accuracy (Exp 4)",
    )
    t13 = _load_table("table13_exp4_visual_human_correlation.csv")
    if not t13.empty:
        with st.expander("table13 — human correlation"):
            st.dataframe(t13, hide_index=True, use_container_width=True)


def _viz_raw_subtab() -> None:
    st.markdown("Low-level exp4_visual JSONL drill-down for any (model, item, condition).")
    model_dirs = _visual_model_dirs_view()
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return
    c0, c1, c2, c3 = st.columns([1, 2, 2, 1])
    source = c0.selectbox("Source", list(model_dirs.keys()), key="viz_raw_src")
    model_id = c1.selectbox(
        "Model", model_dirs[source], format_func=_short_model, key="viz_raw_model"
    )
    gens = _load_visual_generations(model_id, source)
    scores = _load_visual_scores(model_id, source)
    if gens.empty:
        st.info("No generations for this model.")
        return
    item_id = c2.selectbox(
        "Item", sorted(gens["item_id"].dropna().unique()), key="viz_raw_item"
    )
    condition = c3.selectbox("Condition", IMAGE_CONDITIONS, key="viz_raw_cond")

    gcell = gens[(gens["item_id"] == item_id) & (gens["image_condition"] == condition)]
    st.markdown("#### Generation")
    if gcell.empty:
        st.info("No generation record.")
    else:
        gr = gcell.iloc[0]
        st.markdown(
            f"**Parsed:** `({gr.get('parsed_letter') or '—'})` · "
            f"**Finish:** `{gr.get('finish_reason') or '—'}`"
        )
        st.text_area(
            "gen", gr.get("generated_text", "") or "(empty)", height=240,
            disabled=True, label_visibility="collapsed", key="viz_raw_gentext",
        )
    st.markdown("#### Candidate scores")
    if not scores.empty and "item_id" in scores.columns:
        sc = scores[scores["item_id"] == item_id]
        # full-prompt rows for this condition + the shared image-stripped baseline
        sc = sc[sc["image_condition"].isin([condition, "none"])]
        show = [
            c for c in ["variant", "image_condition", "candidate_index",
                        "candidate_text", "sequence_logprob", "n_completion_tokens"]
            if c in sc.columns
        ]
        st.dataframe(sc[show], hide_index=True, use_container_width=True)
    else:
        st.info("No scores file for this model.")


def _tab_vision() -> None:
    responses = _load_visual_responses()
    if responses.empty:
        st.info(
            "No vision responses found. Run "
            "`python -m src.13_compute_phase2b_visual_responses` once the "
            "exp4_visual runs are in `results/raw/`."
        )
        return
    n_models = responses["model_id"].nunique()
    src_counts = responses.get("answer_source")
    n_human = (
        int(src_counts.isin(["human_confirmed", "human_corrected"]).sum())
        if src_counts is not None
        else 0
    )
    badge = (
        f"vision overlay: {n_human} human-adjudicated"
        if n_human
        else "vision: automatic parser (no human overlay yet)"
    )
    st.markdown(
        _pill(f"{n_models} model(s)  ·  {badge}", ACCENT if n_human else SYS_GRAY),
        unsafe_allow_html=True,
    )
    # Lazy sub-tabs: ``st.tabs`` renders *every* tab body on every rerun, so a
    # single filter change paid for all six vision views (incl. the per-model
    # re-parse and the figure/image renders). A segmented control runs only the
    # selected view per rerun — ~6x less work per interaction — while keeping a
    # tab-like UI. Sub-tab widget keys stay unique, so no element-key clashes.
    subtabs = {
        "Accuracy & bias": lambda: _viz_accuracy_subtab(responses),
        "Locking-bias headline": _viz_headline_subtab,
        "Diagrams": lambda: _viz_diagram_subtab(responses),
        "Parse audit & labeling": _viz_labeling_subtab,
        "Cross-regime & humans": _viz_supplementary_subtab,
        "Raw inspector": _viz_raw_subtab,
    }
    if _public_mode():
        # The labelling sub-tab is the dashboard's only vision write path
        # (results/parse_audit/parse_audit_labels_visual.csv) and a research
        # workflow, not a result — supervisors get the read-only views.
        del subtabs["Parse audit & labeling"]
    names = list(subtabs)
    choice = st.segmented_control(
        "Vision view",
        names,
        default=names[0],
        key="viz_subtab",
        label_visibility="collapsed",
    )
    subtabs[choice or names[0]]()


# ─── main ────────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title="LLM Geometric Reasoning — Results",
        layout="wide",
    )
    _inject_theme_css()
    public = _public_mode()
    st.title("LLM Geometric Reasoning — Phase 1 Results")
    if public:
        st.caption(
            "Supervisor view  ·  NeuroSpin / UNICOG  ·  CEA Paris-Saclay  ·  "
            "Canonical runs only (Phase 1: raw-tok1024 · Exp 4: raw)  ·  "
            "Read-only."
        )
    else:
        st.caption(
            "Local research dashboard  ·  NeuroSpin / UNICOG  ·  CEA Paris-Saclay  ·  "
            "Read-only — all data from `results/` and `data/processed/`."
        )

    responses = _load_responses()
    stimuli = _load_stimuli()
    human_agg = _load_human_aggregates()

    # Provenance badge: are human-adjudicated answers feeding the analysis?
    src_counts = responses.get("answer_source")
    n_human = int(src_counts.isin(["human_confirmed", "human_corrected"]).sum()) if src_counts is not None else 0
    if n_human:
        n_corrected = int((responses["answer_source"] == "human_corrected").sum())
        st.markdown(
            _pill(
                f"Dependent variable: human-adjudicated  ·  {n_human} reviewed, "
                f"{n_corrected} corrected",
                ACCENT,
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            _pill("Dependent variable: automatic parser (no human overlay yet)", SYS_GRAY),
            unsafe_allow_html=True,
        )

    filtered = _sidebar_filters(responses)

    # Public/hosted view: the supervisor-selected tabs, with every folder
    # choice pinned to the canonical Phase-1 source. Parse Audit / Item Browser
    # (labelling workflows) and the Figures gallery are local-only.
    if public:
        if "source" in responses.columns:
            responses = responses[responses["source"] == DEFAULT_SOURCE]
        tab_overview, tab_mo, tab_stats, tab_raw, tab_vis = st.tabs(
            [
                "Overview",
                "Model Overview (Exp 2)",
                "Statistical Results",
                "Raw Inspector",
                "Vision (Exp 4)",
            ]
        )
        with tab_overview:
            _tab_overview(filtered, human_agg)
        with tab_mo:
            _tab_model_overview(filtered, stimuli)
        with tab_stats:
            _tab_statistics(responses, stimuli)
        with tab_raw:
            _tab_raw(responses)
        with tab_vis:
            _tab_vision()
        return

    tab1, tab_mo, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "Overview",
            "Model Overview (Exp 2)",
            "Parse Audit",
            "Item Browser",
            "Statistical Results",
            "Figures",
            "Raw Inspector",
            "Vision (Exp 4)",
        ]
    )
    with tab1:
        _tab_overview(filtered, human_agg)
    with tab_mo:
        _tab_model_overview(filtered, stimuli)
    with tab2:
        _tab_parse_audit(filtered, stimuli)
    with tab3:
        _tab_item_browser(filtered, stimuli)
    with tab4:
        _tab_statistics(responses, stimuli)
    with tab5:
        _tab_figures()
    with tab6:
        _tab_raw(responses)
    with tab7:
        _tab_vision()


if __name__ == "__main__":
    main()
