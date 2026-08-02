"""
scripts/dashboard.py

Local research dashboard for visualising Phase-1 LLM evaluation results.

Read-only with ONE exception: the manual parse-labelling feature appends to
``results/parse_audit/parse_audit_labels.csv`` (created on first save). Nothing
under ``data/`` is ever written.

Usage
-----
    .venv/Scripts/streamlit run scripts/dashboard.py

    # Supervisor-facing view (Overview, Model Overview, Choice dist.,
    # Statistical Results, Raw Inspector, Vision — no free-form folder choice,
    # no labelling write path; a Panel toggle switches between the Local and
    # Frontier buckets, one at a time). Set via the DASHBOARD_PUBLIC env var,
    # which scripts/dashboard_public.py does for you — point a host at that file.
    .venv/Scripts/streamlit run scripts/dashboard_public.py

Inputs
------
    data/processed/phase1_responses.csv           (source: raw)
    data/processed/phase1_responses_cpu.csv       (source: raw-cpu, optional)
    data/processed/phase1_responses_frontier.csv  (source: raw-frontier, optional)
    data/processed/stimuli_phase1.csv
    data/processed/human_aggregates.csv
    results/raw-tok1024/<model_slug>/{generations,scores}.jsonl  (source: raw-tok1024)
    results/raw/<model_slug>/{generations,scores}.jsonl          (source: raw)
    results/raw-cpu/<model_slug>/{generations,scores}.jsonl      (source: raw-cpu)
    results/raw-frontier/<model_slug>/{generations,scores}.jsonl (source: raw-frontier)
    results/tables/table01_phase1_glm_coefficients.csv
    results/figures/*.png

Every row is tagged with ``source`` ("raw-tok1024" = canonical 1024-token runs,
"raw" = demoted 256-token robustness runs, "raw-cpu" = earlier CPU runs,
"raw-frontier" = hosted frontier tier). Locally a sidebar Source multiselect
picks between them (default: canonical only); public mode replaces it with a
Panel toggle offering Local (raw-tok1024) or Frontier (raw-frontier), one at a
time. To populate the raw-cpu table:
    python -m src.03_compute_phase1_responses \
        --results-raw results/raw-cpu --output data/processed/phase1_responses_cpu.csv
and the frontier table:
    python -m src.03_compute_phase1_responses \
        --results-raw results/raw-frontier \
        --output data/processed/phase1_responses_frontier.csv

The frontier source is verbalized-FC only (hosted chat APIs cannot score a
supplied continuation) and its models have no published parameter count, so it
must not be pooled with the local buckets — select it alone.

Outputs (parse-audit labelling only)
------------------------------------
    results/parse_audit/parse_audit_labels.csv
"""

from __future__ import annotations

import html
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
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
    PARSE_AUDIT_WORKLIST_FRONTIER,
    REASONING_TAXONOMY_LABELS,
    RESPONSES,
    RESPONSES_FRONTIER,
    RESPONSES_FRONTIER_LABELED,
    RESPONSES_LABELED,
    RESPONSES_NATIVE_EFFORT,
    RESPONSES_TOK256,
    RESPONSES_TOK256_LABELED,
    RESULTS,
    RESULTS_RAW_CANONICAL,
    RESULTS_RAW_FRONTIER,
    RESULTS_RAW_FRONTIER_NATIVE_EFFORT,
    RESULTS_RAW_FRONTIER_VISUAL,
    VISUAL_PARSE_AUDIT_LABELS,
    VISUAL_PARSE_AUDIT_WORKLIST,
    VISUAL_RESPONSES,
    VISUAL_RESPONSES_FRONTIER,
    VISUAL_RESPONSES_FRONTIER_LABELED,
    VISUAL_RESPONSES_LABELED,
)
from src.llm.parse import (  # noqa: E402
    PARSE_STATUS_LABELS,
    ParseTrace,
    explain_letter_choice,
)
from src.llm.prompts import get_option_letters  # noqa: E402
from src.model_metadata import load_model_metadata  # noqa: E402
from src.utils import text_fingerprint  # noqa: E402

# The replicate-aware dedupe (src/utils), NOT this module's local
# `_dedupe_generations`. The local copy keys on (item_id, variant) only — it
# predates the 2026-07-17 replicate amendment (G-d) that put `replicate` in the
# identity key — so it keeps one arbitrary draw per cell. The Reasoning Taxonomy
# tab is replicate-level by design (a 2-correct/1-wrong cell's wrong draw is
# exactly what it exists to show), so it must use the same key `src/41` used to
# build the worklist, or its trace ids would not line up with the labels.
from src.utils import dedupe_generations as _dedupe_generations_by_replicate  # noqa: E402


def _load_pipeline_module(stem: str, mod_name: str):
    """
    Import a numeric-prefixed ``src/NN_*.py`` pipeline module by file path.

    The pipeline-script naming convention (``NN_*.py``) yields module names that
    are not valid Python identifiers, so a plain ``import`` fails. We load each
    by file path, mirroring how the test suite imports the numbered modules. The
    dashboard reuses these scripts' pure ``compute_*`` functions so a subset
    re-slice (Results Explorer tab) recomputes results with the *same* code the
    canonical pipeline runs — never a re-implementation that could drift.

    Parameters
    ----------
    stem : str
        The file stem without extension, e.g. ``"06_phase1_locking_bias"``.
    mod_name : str
        A valid identifier to register the loaded module under.

    Notes
    -----
    The module is registered in ``sys.modules`` *before* execution, which is what
    Python's own import machinery does and what ``tests/conftest.load_script``
    already documents: ``@dataclass`` resolves
    ``sys.modules[cls.__module__].__dict__`` while the class body is processed,
    so an unregistered module raises ``AttributeError: 'NoneType' object has no
    attribute '__dict__'``. ``src/44_classify_reasoning_patterns.py`` defines a
    dataclass and cannot be loaded here without this.
    """
    import importlib.util
    import sys

    path = _ROOT / "src" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


_EXP2_OVERVIEW = _load_pipeline_module("20_exp2_model_overview", "exp2_model_overview")
compute_exp2_overview = _EXP2_OVERVIEW.compute_exp2_overview

# Pure per-model compute functions reused by the Results Explorer tab. Loaded
# once at import; each takes a responses DataFrame and returns a result table,
# so calling them on a model-filtered frame recomputes the canonical tables on
# the chosen subset. The heavy / side-effecting fits (05's fit_all writes .txt
# summaries; 06b/15/18 fit mixed-effects models) are deliberately NOT loaded —
# the Explorer is the cheap, inherently per-model set only.
_LOCKING_BIAS = _load_pipeline_module("06_phase1_locking_bias", "phase1_locking_bias")
compute_bias_metrics = _LOCKING_BIAS.compute_bias_metrics
_REGIME_AGREEMENT = _load_pipeline_module(
    "07_phase1_regime_agreement", "phase1_regime_agreement"
)
compute_agreement = _REGIME_AGREEMENT.compute_agreement
_COT_EFFECT = _load_pipeline_module("08_phase2_cot_effect", "phase2_cot_effect")
compute_cot_effect = _COT_EFFECT.compute_cot_effect
_HUMAN_CORR = _load_pipeline_module("10_human_llm_correlation", "human_llm_correlation")
compute_correlations = _HUMAN_CORR.compute_correlations
# src/23 supplies the choice-behavior / entropy metrics (balanced accuracy,
# reject share, normalised choice entropy) surfaced as headline numbers in
# nb04_findings_report §3. build_table(_prepare(df)) is the reusable pair.
_CHOICE_BEHAVIOR = _load_pipeline_module(
    "23_phase1_choice_behavior", "phase1_choice_behavior"
)
compute_choice_behavior = _CHOICE_BEHAVIOR.build_table
_prepare_choice_frame = _CHOICE_BEHAVIOR._prepare

# src/24 + src/25 supply the nb05 "competence is not human-likeness" decomposition:
# the three alignment senses (direction / level / signature) and the panel-level
# dissociation of competence against each. All correlation / RMSE — no model
# fitting — so they re-slice live on a model subset exactly like 06/07/08/10/20/23.
_ALIGN_DECOMP = _load_pipeline_module(
    "24_human_alignment_decomposition", "human_alignment_decomposition"
)
compute_alignment = _ALIGN_DECOMP.compute_alignment
compute_locking_deconfound = _ALIGN_DECOMP.compute_locking_deconfound
_COMPETENCE_ALIGN = _load_pipeline_module(
    "25_competence_vs_alignment", "competence_vs_alignment"
)
build_model_table = _COMPETENCE_ALIGN.build_model_table
compute_dissociation = _COMPETENCE_ALIGN.compute_dissociation
compute_deconfounded_dissociation = _COMPETENCE_ALIGN.compute_deconfounded_dissociation
# [(column, human-readable label)] for the alignment components crossed against
# competence; mirrors src/25 so the dashboard never re-hardcodes the sign notes.
ALIGNMENT_COMPONENTS: list[tuple[str, str]] = list(_COMPETENCE_ALIGN.COMPONENTS)

# The reasoning-feature extractor (src/16). We import it for its *frozen*
# lexicons so the Reasoning Audit tab highlights the exact spans each regex
# matched — re-hardcoding the patterns here would let them silently drift from
# the extractor being validated.
_REASONING_FEATURES = _load_pipeline_module(
    "16_extract_reasoning_features", "extract_reasoning_features"
)
# Feature column -> the compiled-regex lexicon that produces it. Keys must match
# the ``reasoning_features.csv`` columns. Length/commitment/enumeration and the
# degeneration primitives (compression_ratio, prompt_echo, empty_or_stub) have no
# lexicon (not highlightable) and are absent here by design. The 2026-07-09
# additive columns are wired here too, so highlighting stays in lockstep with the
# extractor. ``src/16``'s bare ``re.compile`` lexicons are single patterns, so
# they are wrapped in a 1-tuple to match ``_highlight_lexicon_html``'s iteration.
_REASONING_LEXICONS: dict[str, tuple] = {
    "counterexample_markers": _REASONING_FEATURES._COUNTEREXAMPLE,
    "definitional_moves": _REASONING_FEATURES._DEFINITIONAL,
    "logical_connectives": _REASONING_FEATURES._CONNECTIVES,
    "hedging": _REASONING_FEATURES._HEDGING,
    "self_correction": _REASONING_FEATURES._SELF_CORRECTION,
    "coordinate_instantiation": _REASONING_FEATURES._COORDINATE,
    "think_tag": _REASONING_FEATURES._THINK_TAG,
    "necessity_affirmation": _REASONING_FEATURES._NECESSITY_AFFIRMATION,
    "necessity_negation": _REASONING_FEATURES._NECESSITY_NEGATION,
    "possibility_markers": _REASONING_FEATURES._POSSIBILITY,
    "coordinate_pair": (_REASONING_FEATURES._COORDINATE_PAIR,),
    "latex_math": (_REASONING_FEATURES._LATEX_MATH,),
    "markdown_structure": (_REASONING_FEATURES._MARKDOWN_STRUCTURE,),
    "off_task_continuation": (_REASONING_FEATURES._OFF_TASK,),
    "non_english": (_REASONING_FEATURES._SCRIPT_DRIFT,),
}

try:
    from src.plotting import REGIME_LABELS
except Exception:
    REGIME_LABELS: dict[str, str] = {
        "verbalized_fc": "Verbalized FC",
        "raw_logprob": "Raw logprob",
        "dc_pmi": "DC-PMI",
    }

# The three rungs of the within-model reasoning factor, in ladder order:
# reasoning elicited by nothing → by our prompt → by the model's own chat
# template. See docs/methodology_decisions.md (2026-07-08 Phase 3 entry, D2;
# renamed from "trained" 2026-07-16 — "trained" collides with is_instruct).
COT_LABELS: dict[str, str] = {
    "no_cot": "No CoT",
    "cot": "CoT",
    "think": "Native <think>",
    # A fourth arm used only by the Reasoning & Effort tab: the frontier no-CoT
    # prompt with provider reasoning ON, measurable by token count only (no
    # readable trace). Deliberately NOT added to COT_ORDER — the parse audit,
    # Model Overview and _cot_radio assume the three-rung ladder.
    "native_effort": "Native effort (no trace)",
}
COT_ORDER: tuple[str, ...] = ("no_cot", "cot", "think")
# The reasoning-effort ladder, which extends COT_ORDER with the native-effort
# arm. Local by construction never populates the last rung.
LADDER_ORDER: tuple[str, ...] = ("no_cot", "cot", "think", "native_effort")
REGIME_ORDER: tuple[str, ...] = ("verbalized_fc", "raw_logprob", "dc_pmi")

# Options of the scoring-regime radio. "Native" is NOT a stored regime value: it
# means "each model's own read-out" (verbalized free choice for instruct/chat
# models, raw log-prob for base ones) and resolves through the precomputed
# `is_native_regime` flag, which is why it has no entry in REGIME_MODE_MAP.
REGIME_MODE_NATIVE = "Native (per model type)"
REGIME_MODES: tuple[str, ...] = (
    REGIME_MODE_NATIVE,
    "Verbalized FC",
    "Raw logprob",
    "DC-PMI",
)
REGIME_MODE_MAP: dict[str, str] = {
    "Verbalized FC": "verbalized_fc",
    "Raw logprob": "raw_logprob",
    "DC-PMI": "dc_pmi",
}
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

# Exp-2 choice-distribution roles (src/20b_exp2_choice_distribution.py) and their
# meaning colours: green = correct, red = the locking lure (the H1 bias), amber =
# over-rejection error, grey = other distractor, hairline = parse failure.
CHOICE_ROLE_LABELS: dict[str, str] = {
    "correct": "Correct",
    "locking_lure": "Locking lure",
    "nota_reject": "NOTA / over-reject",
    "other": "Other distractor",
    "unanswered": "Unanswered",
}
CHOICE_ROLE_PLOT_ORDER: tuple[str, ...] = tuple(CHOICE_ROLE_LABELS.values())
ITEM_CLASS_LABELS: dict[str, str] = {
    "invalid_locking": "Invalid · locking (10)",
    "invalid_nonlocking": "Invalid · non-locking (8)",
    "valid": "Valid (18)",
}
ITEM_CLASS_ORDER: tuple[str, ...] = (
    "invalid_locking",
    "invalid_nonlocking",
    "valid",
)


def _public_mode() -> bool:
    """
    Whether to render the lightweight, supervisor-facing view.

    Read live from the ``DASHBOARD_PUBLIC`` environment variable (truthy values:
    ``1`` / ``true`` / ``yes``) rather than cached at import time, so the gate is
    robust to module-import order and unit-testable via ``monkeypatch.setenv``.
    The dedicated entry point ``scripts/dashboard_public.py`` sets the variable.

    In public mode ``main()`` renders six tabs — Overview, Model Overview
    (Exp 2), Choice dist. (Exp 2), Statistical Results, Raw Inspector and Vision
    (Exp 4) — with the free-form result-folder picker replaced by the Panel
    toggle (``PANEL_SOURCES``: one pinned bucket at a time, never pooled), Exp 4
    pinned to ``VISION_CANONICAL_SOURCE``, Statistical Results pinned to
    ``DEFAULT_SOURCE`` regardless of the panel, and the parse-labelling write
    paths removed (Parse Audit tab and the vision labelling sub-tab).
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

INK = "#1d1d1f"  # primary text — near-black
MUTED = "#6e6e73"  # secondary text
HAIRLINE = "#d2d2d7"  # 1px borders
SURFACE = "#f5f5f7"  # light grey panels
ACCENT = "#0071e3"  # the one accent (Apple blue)
SYS_GREEN = "#34c759"
SYS_RED = "#ff3b30"
SYS_AMBER = "#ff9f0a"
SYS_PURPLE = "#5e5ce6"
SYS_GRAY = "#8e8e93"

# Calm categorical sequence for grouped charts.
APPLE_SEQUENCE = [
    ACCENT,
    SYS_GREEN,
    SYS_AMBER,
    SYS_PURPLE,
    "#30b0c7",
    SYS_RED,
    SYS_GRAY,
]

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


def _style_fig(fig: go.Figure, *, ygrid: bool = True, xgrid: bool = False) -> go.Figure:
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
        showgrid=xgrid,
        gridcolor=grid,
        zeroline=False,
        linecolor=HAIRLINE,
        tickcolor=HAIRLINE,
        tickfont=dict(color=MUTED),
    )
    fig.update_yaxes(
        showgrid=ygrid,
        gridcolor=grid,
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=MUTED),
    )
    return fig


# ─── pure helpers ─────────────────────────────────────────────────────────────


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "--")


def _short_model(model_id: str) -> str:
    return model_id.split("/")[-1]


def _item_ppcc_label(item_id: str, ppcc_by_item: Mapping[str, str]) -> str:
    """Render an item as ``"<item_id> · <PPCC code>"`` for a selectbox option.

    Parameters
    ----------
    item_id : str
        Dashboard-internal item key, e.g. ``"inv_001"``.
    ppcc_by_item : Mapping[str, str]
        ``item_id`` → PPCC code map, as returned by :func:`_ppcc_by_item`.

    Returns
    -------
    str
        ``"inv_001 · PPCC_1"``, or the bare ``item_id`` when no PPCC code is
        known for it (so an unmapped item stays selectable rather than
        disappearing behind an exception).

    Notes
    -----
    Streamlit's ``selectbox`` type-ahead matches the *rendered* label, so
    putting the PPCC code in the label is what makes typing ``PPCC_45`` filter
    the list. Keeping both identifiers in one option avoids a second widget
    that could desync from the item selection.
    """
    code = ppcc_by_item.get(str(item_id))
    return f"{item_id} · {code}" if code else str(item_id)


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
    margin = (
        z * np.sqrt(p * (1 - p) / n_total + z * z / (4 * n_total * n_total)) / denom
    )
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def _proportion_ci(values: pd.Series, z: float = 1.96) -> tuple[float, float]:
    """
    95% CI for the mean of per-item accuracy scores.

    Parameters
    ----------
    values : pd.Series
        Per-item accuracy in [0, 1]: 0/1 for a single-draw item, a graded
        proportion for a replicated item (fraction of parsed draws correct).
    z : float
        Normal quantile for the interval (default 1.96 ≈ 95%).

    Returns
    -------
    tuple[float, float]
        (lower, upper), clipped to [0, 1].

    Notes
    -----
    When every value is 0 or 1 (all Local rows, and any Frontier model run once)
    this is the exact Wilson score interval, so those CIs stay byte-identical to
    the pre-replicate dashboard. When the group holds graded proportions (a
    replicated Frontier model that flip-flopped across draws) Wilson's binomial
    assumption no longer holds, so we report a normal-approximation interval on
    the item-level mean instead.
    """
    vals = values.astype(float)
    n_items = int(len(vals))
    if n_items == 0:
        return (float("nan"), float("nan"))
    if bool(((vals == 0.0) | (vals == 1.0)).all()):
        return _wilson_ci(int(vals.sum()), n_items, z)
    mean = float(vals.mean())
    standard_error = float(vals.std(ddof=1) / np.sqrt(n_items)) if n_items > 1 else 0.0
    return (max(0.0, mean - z * standard_error), min(1.0, mean + z * standard_error))


def _accuracy_table(
    df: pd.DataFrame, groupby: list[str], graded: bool = False
) -> pd.DataFrame:
    """
    Compute per-group accuracy and its 95% CI.

    Parameters
    ----------
    df : pd.DataFrame
        Response rows, one per (item, regime, cot). Must carry ``correct_bool``;
        ``proportion_correct`` is required only when ``graded`` is True.
    groupby : list[str]
        Columns to aggregate over (e.g. ``["model_id", "regime", "cot_condition"]``).
    graded : bool
        When True and ``proportion_correct`` is present, each item's score is the
        fraction of its parsed replicate draws that were correct, rather than the
        majority-vote ``correct_bool``. For single-draw data (every
        ``n_replicates == 1``: all Local rows and any Frontier model run once)
        ``proportion_correct`` equals ``correct_bool``, so the two modes coincide;
        the flag only changes the replicated Frontier ``think`` arms
        (deepseek/qwen), where it stops re-binarising the graded per-item score
        the replicates were collected to produce. Default False preserves the
        original behaviour for callers whose schema lacks replicate columns
        (e.g. the Exp-4 vision view).

    Returns
    -------
    pd.DataFrame
        Columns: the ``groupby`` keys, ``n_correct`` (sum of the scored DV),
        ``n_total`` (item count), ``accuracy`` (mean DV), ``ci_lo``, ``ci_hi``.

    Notes
    -----
    Rows whose DV is null (nothing parsed for that item) are dropped: a parse
    failure is a missing observation, never a wrong answer. See
    ``src/03_compute_phase1_responses.py`` ``_aggregate_replicates`` and
    docs/methodology_decisions.md (2026-07-17).
    """
    dv = (
        "proportion_correct"
        if graded and "proportion_correct" in df.columns
        else "correct_bool"
    )
    valid = df.dropna(subset=[dv])
    columns = [*groupby, "n_correct", "n_total", "accuracy", "ci_lo", "ci_hi"]
    records: list[dict] = []
    for keys, sub in valid.groupby(groupby):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        scores = sub[dv].astype(float)
        ci_lo, ci_hi = _proportion_ci(scores)
        record = dict(zip(groupby, key_tuple))
        record.update(
            n_correct=float(scores.sum()),
            n_total=int(len(scores)),
            accuracy=float(scores.mean()),
            ci_lo=ci_lo,
            ci_hi=ci_hi,
        )
        records.append(record)
    return pd.DataFrame(records, columns=columns)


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
            st.markdown(
                f":green[**({letter})** {conc}]  ·  :green[correct — model agreed]"
            )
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
    # Hosted frontier tier (docs/methodology_decisions.md, 2026-07-15). Kept
    # LAST on purpose: _resolve_source returns the FIRST source whose raw dir
    # holds a model, so appending cannot change where an existing model
    # resolves. Frontier models appear in no other bucket, so they fall through
    # to here.
    #
    # Rows here are verbalized_fc ONLY (hosted chat APIs cannot score a supplied
    # continuation, so regimes 2/3 are never emitted) and carry n_params_b=NaN
    # (no published parameter count). Never pool with the local buckets: the
    # source multiselect below defaults to the canonical bucket alone, and
    # public mode pins to DEFAULT_SOURCE, so neither picks this up implicitly.
    "raw-frontier": {
        "dir": RESULTS_RAW_FRONTIER,
        "baseline": RESPONSES_FRONTIER,
        "labeled": RESPONSES_FRONTIER_LABELED,
    },
}
DEFAULT_SOURCE = "raw-tok1024"
FRONTIER_SOURCE = "raw-frontier"
# Exp 4 vision runs live under ``results/raw`` (768 px, the canonical vision
# bucket per docs/methodology_decisions.md) — NOT under raw-tok1024, which
# holds Phase-1 text runs only. Public mode's Local vision panel pins here.
VISION_CANONICAL_SOURCE = "raw"

# Hosted-API vision tier — the Exp-4 analogue of the raw-frontier text tier.
# Kept in a SEPARATE registry from ``SOURCES`` on purpose: ``_load_responses``
# concatenates every ``SOURCES`` baseline into the Phase-1 TEXT frame, so a
# vision responses CSV registered there would inject Exp-4 rows into the text
# views (and add a spurious source to the text picker). The two vision tiers are
# never pooled: hosted APIs are verbalized-FC only (no raw_logprob / DC-PMI) and
# carry no parameter count, so the scale- and regime-based Exp-4 analyses
# (fig14 bias-vs-scale, fig13/table11 regime agreement) are undefined for them.
# See docs/methodology_decisions.md (2026-07-21 frontier-vision entry).
VISION_FRONTIER_SOURCE = "raw-frontier-visual"
VISION_PANEL_LOCAL = "Local (open-weights)"
VISION_PANEL_FRONTIER = "Frontier (hosted APIs)"
VISION_SOURCES: dict[str, dict[str, Path]] = {
    VISION_CANONICAL_SOURCE: {
        "dir": RESULTS / "raw",
        "baseline": VISUAL_RESPONSES,
        "labeled": VISUAL_RESPONSES_LABELED,
    },
    VISION_FRONTIER_SOURCE: {
        "dir": RESULTS_RAW_FRONTIER_VISUAL,
        "baseline": VISUAL_RESPONSES_FRONTIER,
        "labeled": VISUAL_RESPONSES_FRONTIER_LABELED,
    },
}
VISION_PANEL_TO_SOURCE: dict[str, str] = {
    VISION_PANEL_LOCAL: VISION_CANONICAL_SOURCE,
    VISION_PANEL_FRONTIER: VISION_FRONTIER_SOURCE,
}
# Frontier vision has no logprob-scored regimes, so these open-weights-only
# analyses have no frontier counterpart; the Vision tab shows an explicit note
# instead of a stale local figure when the Frontier panel is active.
VISION_FRONTIER_UNDEFINED_FIGS = frozenset(
    {
        "fig13_exp4_visual_regime_agreement.png",  # needs >1 regime
        "fig14_exp4_visual_cross_model_bias.png",  # needs parameter count
    }
)

# Public mode never exposes the free-form folder multiselect. It offers exactly
# two *panels*, each pinned to one bucket, and shows one at a time. The two are
# not comparable and must never be pooled: frontier rows are verbalized-FC only
# and carry n_params_b=NaN, so pooling would silently mix scoring regimes and
# break every parameter-count covariate. A radio (single-select) enforces this
# structurally — there is no widget state that yields both at once.
# See docs/methodology_decisions.md (2026-07-16, decisions P1–P2).
PANEL_LOCAL = "Local (open-weights)"
PANEL_FRONTIER = "Frontier (hosted APIs)"
PANEL_SOURCES: dict[str, str] = {
    PANEL_LOCAL: DEFAULT_SOURCE,
    PANEL_FRONTIER: FRONTIER_SOURCE,
}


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
            df[col] = df[col].map(
                {True: True, False: False, "True": True, "False": False}
            )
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
    """
    Concatenated parse-audit worklist across the local and frontier panels.

    Each panel's worklist is built and stored separately (src/03b run once per
    responses file); they carry disjoint model ids. Merging them here is safe
    because _worklist_join inner-joins on (model_id, item_id, variant), so the
    active panel's response frame keeps only its own rows.
    """
    frames = [
        pd.read_csv(path, encoding="utf-8")
        for path in (PARSE_AUDIT_WORKLIST, PARSE_AUDIT_WORKLIST_FRONTIER)
        if path.exists()
    ]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def _load_stimuli() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "stimuli_phase1.csv", encoding="utf-8")


@st.cache_data
def _ppcc_by_item() -> dict[str, str]:
    """Map ``item_id`` → PPCC code, from the canonical stimuli table.

    ``problem_number`` (``"PPCC_45"``) is Hamami & Amalric's own per-inference
    identifier and the one supervisors quote; ``item_id`` (``"inv_012"``) is the
    dashboard's key. The mapping is 1:1 over the Phase-1 stimuli.

    Returns
    -------
    dict[str, str]
        ``{item_id: problem_number}``. Empty if the stimuli table lacks either
        column, in which case callers fall back to bare ``item_id`` labels.
    """
    stim = _load_stimuli()
    if not {"item_id", "problem_number"}.issubset(stim.columns):
        return {}
    pairs = stim[["item_id", "problem_number"]].dropna()
    return dict(zip(pairs["item_id"].astype(str), pairs["problem_number"].astype(str)))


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


# The frontier tier gets its own pair of choice-distribution artifacts rather
# than a `source` column inside the local pair: `table34`'s existing `source`
# column already means the *model id* (or "human"), not the result folder, so
# reusing it would collide. Written by `src/20b_exp2_choice_distribution.py
# --input data/processed/phase1_responses_frontier.csv`, following the
# `table21_..._frontier_*` precedent.
EXP2_CHOICE_TABLES: dict[str, tuple[str, str]] = {
    DEFAULT_SOURCE: (
        "table34_exp2_choice_distribution.csv",
        "exp2_choice_per_item.csv",
    ),
    FRONTIER_SOURCE: (
        "table34_exp2_choice_distribution_frontier.csv",
        "exp2_choice_per_item_frontier.csv",
    ),
}


@st.cache_data
def _load_exp2_choice_categories(source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """
    Category-share table for the Exp-2 choice-distribution tab (bars source).

    Parameters
    ----------
    source : str
        Result-folder key; must be in ``EXP2_CHOICE_TABLES``.

    Returns
    -------
    pd.DataFrame
        Empty when the table has not been generated yet.
    """
    if source not in EXP2_CHOICE_TABLES:
        raise ValueError(
            f"source must be one of {sorted(EXP2_CHOICE_TABLES)}, got {source!r}"
        )
    return _load_table(EXP2_CHOICE_TABLES[source][0])


@st.cache_data
def _load_exp2_choice_per_item(source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """
    Per-item option-share table for the Exp-2 choice tab (heatmap source).

    Parameters
    ----------
    source : str
        Result-folder key; must be in ``EXP2_CHOICE_TABLES``.

    Returns
    -------
    pd.DataFrame
        Empty when the table has not been generated yet.
    """
    if source not in EXP2_CHOICE_TABLES:
        raise ValueError(
            f"source must be one of {sorted(EXP2_CHOICE_TABLES)}, got {source!r}"
        )
    path = DATA_PROCESSED / EXP2_CHOICE_TABLES[source][1]
    return pd.read_csv(path, encoding="utf-8") if path.exists() else pd.DataFrame()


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
    raw = _jsonl_to_df(
        _source_dir(source) / _model_slug(model_id) / "generations.jsonl"
    )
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
                *LABEL_KEY,
                "parsed_letter",
                "status",
                "label",
                "human_answer",
                "note",
                "gen_text_sha256",
                "timestamp_utc",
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

    verb, raw, dcpmi = (
        _letter("verbalized_fc"),
        _letter("raw_logprob"),
        _letter("dc_pmi"),
    )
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


# ─── shared: cascading filter widgets ─────────────────────────────────────────


def _reconcile_selection(
    current: list[str], options: list[str], prev_pool: list[str]
) -> list[str]:
    """
    New multiselect value after its option pool changed.

    Keeps selections that are still in ``options`` and auto-adds options that
    just entered the pool (a parent filter was loosened), preserving pool order.
    A selection the user removed by hand while the option stayed available is
    therefore respected; an option that vanished and returned is re-selected.
    """
    appeared = [opt for opt in options if opt not in prev_pool]
    kept = [opt for opt in current if opt in options]
    return kept + appeared


def _cascade_multiselect(
    label: str,
    options: list[str],
    key: str,
    *,
    format_func=None,
    help: str | None = None,
) -> list[str]:
    """
    A multiselect whose option pool can shrink or grow when a parent filter
    changes, kept in a valid state each rerun.

    Selections that leave the pool are dropped; options that newly enter the
    pool (e.g. a family is re-added upstream) are auto-selected, so a child
    filter always reflects the full parent scope unless the user narrows it by
    hand. On the first render the widget defaults to all options.
    """
    options = list(options)
    pool_key = f"{key}__pool"
    extra: dict = {}
    if format_func is not None:
        extra["format_func"] = format_func
    if help is not None:
        extra["help"] = help
    if key not in st.session_state:
        st.session_state[pool_key] = options
        return st.multiselect(label, options, default=options, key=key, **extra)
    prev_pool = st.session_state.get(pool_key, options)
    st.session_state[key] = _reconcile_selection(
        st.session_state[key], options, prev_pool
    )
    st.session_state[pool_key] = options
    return st.multiselect(label, options, key=key, **extra)


def _cascade_filter(
    frame: pd.DataFrame,
    column: str,
    label: str,
    key: str,
    *,
    format_func=None,
) -> pd.DataFrame:
    """
    Render a cascading multiselect over the values still present in ``frame``
    and return ``frame`` narrowed to the selection.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows surviving every filter above this one in the cascade. Its distinct
        values in ``column`` are the options offered, so upstream choices shrink
        this widget's menu.
    column : str
        Column of ``frame`` to filter on. Must exist.
    label, key : str
        Widget label and its (unique) ``st.session_state`` key.
    format_func : callable, optional
        Maps a raw value to its display label.

    Returns
    -------
    pd.DataFrame
        ``frame`` restricted to the selected values. Rows whose ``column`` is
        NaN are dropped, matching the ``isin`` semantics of the original
        non-cascading filters.
    """
    options = sorted(frame[column].dropna().unique())
    selected = _cascade_multiselect(label, options, key, format_func=format_func)
    return frame[frame[column].isin(selected)]


# ─── sidebar ──────────────────────────────────────────────────────────────────


def _cot_radio(present: Iterable[str], key: str, label: str = "CoT condition") -> str:
    """
    Radio over whichever rungs of the reasoning ladder the data actually holds.

    Offering the levels that are present (rather than a hardcoded No-CoT / CoT
    pair) is what keeps single-rung models visible: R1-Distill always emits a
    ``<think>`` block and so has no ``no_cot`` cell at all, and a hardcoded pair
    would drop it from the view without saying so. Renders no widget when only
    one rung exists, since a one-option radio is a label, not a choice.

    Parameters
    ----------
    present : Iterable[str]
        The ``cot_condition`` values available in the current selection.
    key : str
        Streamlit widget key (must be unique across tabs).
    label : str
        Widget label.

    Returns
    -------
    str
        The selected rung. Defaults to the first level of ``COT_ORDER`` that is
        present, i.e. ``no_cot`` whenever it exists — the pre-existing default.
    """
    levels = [c for c in COT_ORDER if c in set(present)]
    if not levels:
        return COT_ORDER[0]
    if len(levels) == 1:
        return levels[0]
    return st.radio(
        label,
        levels,
        horizontal=True,
        key=key,
        format_func=lambda c: COT_LABELS.get(c, c),
    )


def _regime_radio(source: str, key: str, label: str = "Scoring regime") -> str:
    """
    Scoring-regime selector, defaulting to the mode the source can actually
    serve.

    The frontier tier is verbalized-FC only, so we default it to that explicit
    label rather than to "Native (per model type)": the two coincide there (every
    hosted model is instruct-tuned), but "Native" advertises a per-model branch
    that never happens and invites the reader to think a base-model comparison is
    in view. The other two options stay *selectable* — hiding them would hide
    that the frontier tier cannot support the project's other two regimes, which
    is itself a result. Selecting one yields an explicit note (see
    ``_regime_empty_note``) rather than a bare empty table.

    The widget key is scoped by ``source`` so each panel keeps its own selection:
    without this, switching panels would carry a stale regime across and
    Streamlit would ignore the new default (a keyed widget's ``index`` is only
    read on first render). Per docs/methodology_decisions.md (2026-07-16, P4).

    Parameters
    ----------
    source : str
        Result-folder key of the panel being rendered.
    key : str
        Streamlit widget key *prefix*; the source is appended.
    label : str
        Widget label.

    Returns
    -------
    str
        One of ``REGIME_MODES``.
    """
    default = "Verbalized FC" if source == FRONTIER_SOURCE else REGIME_MODE_NATIVE
    return st.radio(
        label,
        list(REGIME_MODES),
        index=REGIME_MODES.index(default),
        horizontal=True,
        key=f"{key}_{source}",
        help=(
            "Native = verbalized free-choice for instruct/chat models, raw "
            "log-prob for base models (the project's headline read-out). The "
            "other options force a single regime across all models. Hosted "
            "frontier models expose verbalized free choice only."
        ),
    )


def _regime_empty_note(source: str, regime_mode: str) -> str | None:
    """
    Explain an empty regime slice the source can never fill, or ``None`` when
    the emptiness has no structural explanation (and so is worth investigating
    rather than papering over).

    Parameters
    ----------
    source : str
        Result-folder key of the panel being rendered.
    regime_mode : str
        The selected member of ``REGIME_MODES``.

    Returns
    -------
    str | None
        Markdown for ``st.info``.
    """
    if source == FRONTIER_SOURCE and regime_mode in ("Raw logprob", "DC-PMI"):
        return (
            f"The frontier tier has no **{regime_mode}** rows, and cannot have "
            "any: both regimes score a *supplied* continuation, which hosted "
            "chat APIs do not expose (they return log-probs only over tokens "
            "they themselves generated). Verbalized free choice is the only "
            "read-out available here — this is a property of the APIs, not a "
            "gap in the run. See docs/methodology_decisions.md (2026-07-15)."
        )
    return None


def _frontier_caption(source: str) -> None:
    """
    Render the caveats that any frontier read-out has to carry with it, or
    nothing at all for the local panels.

    Three claims a reader would otherwise make for us, and shouldn't:

    1. The no-CoT arm is *prompt-defined*, not enforced. We ask for the answer
       without reasoning; we cannot stop a hosted model from reasoning before it
       answers. This is intention-to-treat — the manipulation is the prompt.
    2. Gemini's ``full`` variant runs at *minimal* thinking, which is the floor
       the API allows, not "thinking disabled". Calling it a no-reasoning cell
       would overclaim.
    3. Frontier rows are verbalized-FC only, so a cross-panel comparison against
       the Local panel's *Native* default is confounded by scoring regime (base
       models there are read out by raw log-prob). The caption has to say how to
       get a single-factor contrast, not merely that one is unavailable —
       required by decision P4.

    Parameters
    ----------
    source : str
        Result-folder key of the panel being rendered.
    """
    if source != FRONTIER_SOURCE:
        return
    st.caption(
        "**Hosted frontier tier.** The no-CoT arm is defined by the *prompt* "
        "(we ask for an answer without reasoning); it is not enforced, and a "
        "hosted model may reason internally regardless — read these as "
        "intention-to-treat. Gemini's no-CoT cell runs at the API's *minimal* "
        "thinking floor, which is not the same as thinking disabled. Scores "
        "here are verbalized free choice only, with no published parameter "
        "counts. **Comparing across panels:** set the Local panel's regime to "
        "*Verbalized FC* first — at its *Native* default, base models are read "
        "out by raw log-prob and any difference you see is confounded by "
        "scoring regime rather than by tier."
    )


def _available_panels(responses: pd.DataFrame) -> list[str]:
    """
    The public-mode panels that ``responses`` can actually populate, in
    ``PANEL_SOURCES`` order.

    Empty when neither panel's bucket is present (a deployment shipping some
    other folder); callers fall back rather than render an empty panel.

    Parameters
    ----------
    responses : pd.DataFrame
        Combined response table; needs a ``source`` column to discriminate.

    Returns
    -------
    list[str]
        Panel labels (keys of ``PANEL_SOURCES``) with at least one row.
    """
    if "source" not in responses.columns:
        return []
    present = set(responses["source"].dropna().unique())
    return [panel for panel, src in PANEL_SOURCES.items() if src in present]


def _panel_source(responses: pd.DataFrame) -> str:
    """
    Resolve the result folder the public-mode Panel toggle currently selects.

    Reads the radio's session state rather than re-rendering it, so ``main()``
    can re-apply the same pin to the tabs that bypass the sidebar cascade
    (Raw Inspector, Choice dist.) without creating a duplicate widget key.

    Parameters
    ----------
    responses : pd.DataFrame
        Combined, unfiltered response table.

    Returns
    -------
    str
        A key of ``SOURCES``. Falls back to ``DEFAULT_SOURCE`` when the toggle
        never rendered (single-panel deployment) or holds a stale panel.
    """
    panels = _available_panels(responses)
    if not panels:
        return DEFAULT_SOURCE
    chosen = st.session_state.get("sidebar_panel")
    if chosen not in panels:
        chosen = panels[0]
    return PANEL_SOURCES[chosen]


def _sidebar_source_filter(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Narrow ``responses`` to the selected result folder(s) — the root of the
    sidebar cascade, and so the only filter whose options never shrink.

    Returns ``responses`` untouched when the table carries no ``source`` column.
    """
    if "source" not in responses.columns:
        return responses

    all_sources = sorted(responses["source"].dropna().unique())
    # Default to the canonical bucket only: mixing buckets duplicates every
    # (model, item) pair and would let the parse-audit queue serve the
    # 256-token twin of a generation for labelling.
    default_sources = [DEFAULT_SOURCE] if DEFAULT_SOURCE in all_sources else all_sources

    if _public_mode():
        # Supervisors get no folder choice — they get the Panel toggle, which
        # pins each option to one bucket and shows one at a time (never pooled;
        # see PANEL_SOURCES). Falls back to whatever exists so a deployment
        # shipping a single source and a local preview both behave.
        panels = _available_panels(responses)
        if not panels:
            sel_sources = default_sources
        else:
            if len(panels) > 1:
                st.sidebar.markdown("##### Panel")
                st.sidebar.radio(
                    "Model tier",
                    panels,
                    key="sidebar_panel",
                    help="Local = open-weights runs at 1024 tokens (the "
                    "canonical bucket, all three scoring regimes). Frontier = "
                    "hosted APIs, which can only be scored by verbalized free "
                    "choice and publish no parameter counts. Shown one at a "
                    "time: the two tiers are not directly comparable.",
                )
            sel_sources = [_panel_source(responses)]
    elif len(all_sources) > 1:
        st.sidebar.markdown("##### Result source")
        sel_sources = st.sidebar.multiselect(
            "Source (folder)",
            all_sources,
            default=default_sources,
            key="sidebar_source",
            help="raw-tok1024 (canonical 1024-token runs) vs raw (256-token "
            "robustness runs) vs raw-cpu (earlier CPU runs) vs raw-frontier "
            "(hosted frontier tier: verbalized-FC only, no parameter counts — "
            "do not pool with the local buckets).",
        )
    else:
        sel_sources = all_sources

    return responses[responses["source"].isin(sel_sources)]


def _sidebar_filters(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Render the sidebar filters and return the filtered response DataFrame.

    The filters cascade top-down: each one only offers values that survive the
    filters above it, so choosing a result folder shrinks the Model pool,
    choosing models shrinks the Regime / CoT pools, and so on. This keeps the
    sidebar from proposing combinations that can only return an empty table
    (e.g. a DC-PMI regime that exists in ``raw-tok1024`` but not in
    ``raw-frontier``). Loosening an upstream filter re-selects the options that
    return, so widening the scope never silently leaves a child filter narrow.
    """
    st.sidebar.title("Filters")
    frame = _sidebar_source_filter(responses)

    with st.sidebar:
        st.caption("Each filter offers only what the filters above it leave.")

        st.markdown("##### Model & regime")
        frame = _cascade_filter(
            frame, "model_id", "Model", "sidebar_model", format_func=_short_model
        )
        frame = _cascade_filter(
            frame,
            "regime",
            "Regime",
            "sidebar_regime",
            format_func=lambda r: REGIME_LABELS.get(r, r),
        )
        frame = _cascade_filter(
            frame,
            "cot_condition",
            "CoT condition",
            "sidebar_cot",
            format_func=lambda c: COT_LABELS.get(c, c),
        )

        st.markdown("##### Item properties")
        frame = _cascade_filter(
            frame,
            "inference_family",
            "Inference family",
            "sidebar_family",
            format_func=lambda f: FAMILY_LABELS.get(f, f),
        )
        frame = _cascade_filter(frame, "validity", "Validity", "sidebar_validity")
        locking = st.radio(
            "Locking config",
            ["All", "Locking only", "Non-locking only"],
            key="sidebar_locking",
        )

    # The loader normalises is_locking to True/False/NaN, so the column stays
    # object dtype. `.eq(True)` maps NaN to False and yields bool dtype in one
    # step, without the object→bool downcast that pandas has deprecated inside
    # fillna (an `.infer_objects()` afterwards cannot help: fillna warns first).
    is_locking = frame["is_locking"].eq(True)
    if locking == "Locking only":
        frame = frame[is_locking]
    elif locking == "Non-locking only":
        frame = frame[~is_locking]

    return frame.copy()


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
    the dashboard and the CSV table (``table21_exp2_model_overview.csv``, plus
    the ``_frontier_<cot>`` variants) are guaranteed to agree.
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
    work_source = DEFAULT_SOURCE
    if "source" in work.columns:
        sources = sorted(work["source"].dropna().unique())
        if len(sources) > 1:
            work_source = st.radio(
                "Source", sources, horizontal=True, key="exp2_overview_source"
            )
            work = work[work["source"] == work_source]
        elif sources:
            work_source = sources[0]
    _frontier_caption(work_source)

    cot_present = work.get("cot_condition", pd.Series([COT_ORDER[0]])).dropna().unique()
    cot_choice = _cot_radio(cot_present, key="exp2_overview_cot")

    overview = compute_exp2_overview(work, stimuli, cot_condition=cot_choice)
    if overview.empty:
        st.info("No Experiment-2 responses for the current selection.")
        return

    regime_mode = _regime_radio(work_source, key="exp2_overview_regime")
    if regime_mode == REGIME_MODE_NATIVE:
        view = overview[overview["is_native_regime"]].copy()
    else:
        view = overview[overview["regime"] == REGIME_MODE_MAP[regime_mode]].copy()
    if view.empty:
        st.info(
            _regime_empty_note(work_source, regime_mode)
            or f"No rows for regime selection “{regime_mode}”."
        )
        return

    view["model_short"] = view["model_id"].map(_short_model)
    view["regime_label"] = view["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    view = view.sort_values("locking_accuracy_gap", na_position="last")

    # ── Formatted table (Styler: percentages + diverging colour on the gap) ──
    disp = view[list(_EXP2_OVERVIEW_DISPLAY)].rename(columns=_EXP2_OVERVIEW_DISPLAY)
    pct_labels = [_EXP2_OVERVIEW_DISPLAY[c] for c in _EXP2_PCT_COLS]
    gap_label = _EXP2_OVERVIEW_DISPLAY["locking_accuracy_gap"]
    styler = disp.style.format(
        {c: "{:.0%}" for c in pct_labels} | {gap_label: "{:+.0%}"}
    ).background_gradient(cmap="RdYlGn_r", subset=[gap_label], vmin=-1.0, vmax=1.0)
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
        bars["locking_accuracy_gap"] < 0,
        "Human-like (worse on locking)",
        "No bias / reverse",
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


def _choice_role_colors() -> dict[str, str]:
    """Meaning colours for the choice-distribution roles (built at call time so
    the module-level palette constants are already defined)."""
    return {
        CHOICE_ROLE_LABELS["correct"]: SYS_GREEN,
        CHOICE_ROLE_LABELS["locking_lure"]: SYS_RED,
        CHOICE_ROLE_LABELS["nota_reject"]: SYS_AMBER,
        CHOICE_ROLE_LABELS["other"]: SYS_GRAY,
        CHOICE_ROLE_LABELS["unanswered"]: HAIRLINE,
    }


def _exp2_choice_regime_filter(models: pd.DataFrame, regime_mode: str) -> pd.DataFrame:
    """Apply the tab's regime radio to the *model* rows (humans are added back
    by the caller and never filtered by regime)."""
    if regime_mode == REGIME_MODE_NATIVE:
        return models[models["is_native_regime"] == True]  # noqa: E712
    return models[models["regime"] == REGIME_MODE_MAP[regime_mode]]


def _exp2_option_heatmap(
    sub: pd.DataFrame, title: str, item_order: list[str]
) -> go.Figure:
    """Per-item option-share heatmap for one source (humans or a model).

    Rows are the Exp-2 items (grouped by class), columns the option positions
    a..e; the correct option is marked ✓ and the locking lure ★."""
    share = sub.pivot_table(
        index="item_id", columns="option_index", values="share"
    ).reindex(item_order)
    role = sub.pivot_table(
        index="item_id", columns="option_index", values="role", aggfunc="first"
    ).reindex(item_order)
    cols = sorted(share.columns)
    z = share[cols].to_numpy(dtype=float)
    role_arr = role[cols].to_numpy()
    marker = np.where(
        role_arr == "correct", "✓", np.where(role_arr == "locking_lure", "★", "")
    )
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"({_OPTION_LETTERS[c]})" for c in cols],
            y=item_order,
            colorscale="Blues",
            zmin=0.0,
            zmax=1.0,
            text=marker,
            texttemplate="%{text}",
            textfont=dict(size=11, color=INK),
            hovertemplate="%{y}<br>option %{x}<br>share %{z:.0%}<extra></extra>",
            colorbar=dict(title="share", tickformat=".0%"),
        )
    )
    fig.update_layout(title=title, height=max(420, 16 * len(item_order)))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    return _style_fig(fig, ygrid=False)


def _choice_tab_source(filtered: pd.DataFrame) -> str:
    """
    Which choice-distribution table pair the full-mode tab should read.

    This tab is backed by precomputed tables rather than by ``responses``, so it
    cannot follow the sidebar cascade row by row — it follows the *bucket*. Only
    an unambiguous frontier-alone selection switches the pair; a pooled
    multi-source selection falls back to the canonical pair, because these
    tables have no folder dimension to pool over (``source`` there is the model
    id) and silently showing the local pair under a pooled selection is the
    conservative failure.

    Parameters
    ----------
    filtered : pd.DataFrame
        The sidebar-filtered response table (read for its ``source`` column
        only).

    Returns
    -------
    str
        A key of ``EXP2_CHOICE_TABLES``.
    """
    if "source" not in filtered.columns:
        return DEFAULT_SOURCE
    sources = set(filtered["source"].dropna().unique())
    return FRONTIER_SOURCE if sources == {FRONTIER_SOURCE} else DEFAULT_SOURCE


def _tab_exp2_choice(source: str = DEFAULT_SOURCE) -> None:
    """
    Experiment-2 **choice distribution** for humans and every model: which of
    the five options each source picked, grouped by the semantic role that is
    comparable across items (correct / locking-lure / NOTA-reject / other /
    unanswered), faceted by item class and filterable by regime, CoT, and the
    curated model metadata (family / size / instruct-vs-base).

    Backed by the committed tables from ``src/20b_exp2_choice_distribution.py``
    (``table34_*`` for the bars, ``exp2_choice_per_item*`` for the heatmap), so
    this renders identically in the local and the slim public deployment.

    Parameters
    ----------
    source : str
        Result-folder key selecting which table pair to read (see
        ``EXP2_CHOICE_TABLES``). Public mode passes the Panel toggle's pin; the
        human reference rows are identical in both pairs.
    """
    st.subheader("Experiment 2 — choice distribution")
    st.caption(
        "What each source *chose* among the five options (not just accuracy). "
        "A large **red (locking-lure)** segment on the invalid-locking items is "
        "the human-like bias direction (Hamami & Amalric, 2024): the locked "
        "configuration lures the responder away from the correct “nothing "
        "necessarily follows”. Humans are always shown as the reference."
    )
    _frontier_caption(source)

    cat = _load_exp2_choice_categories(source)
    per_item = _load_exp2_choice_per_item(source)
    if cat.empty:
        hint = "python -m src.20b_exp2_choice_distribution"
        if source == FRONTIER_SOURCE:
            hint += " --input data/processed/phase1_responses_frontier.csv"
        st.info(
            f"Choice-distribution tables for `{source}` not found. Run "
            f"`{hint}` to generate them."
        )
        return

    available = sorted(cat.loc[cat["source"] != "human", "source"].unique())

    st.markdown("##### Filters")
    selected = _model_subset_picker(available, key_prefix="exp2choice")

    col_regime, col_cot = st.columns([3, 1])
    with col_regime:
        regime_mode = _regime_radio(source, key="exp2choice_regime")
    with col_cot:
        cot_key = _cot_radio(
            cat.loc[cat["source"] != "human", "cot_condition"].unique(),
            key="exp2choice_cot",
            label="CoT",
        )

    if not selected:
        st.info("Select at least one model above.")
        return

    models = cat[cat["source"].isin(selected) & (cat["cot_condition"] == cot_key)]
    models = _exp2_choice_regime_filter(models, regime_mode)
    if models.empty:
        # Checked before the humans are concatenated in: the human reference is
        # always present, so a `view.empty` test could never fire and the tab
        # would render a lone Humans bar as if every model had simply been
        # deselected.
        st.info(
            _regime_empty_note(source, regime_mode)
            or "No model rows for the current filter selection."
        )
        return
    humans = cat[cat["source"] == "human"]
    view = pd.concat([humans, models], ignore_index=True)

    # ── Headline: stacked category-share bars, one bar per source, per facet ──
    view = view.copy()
    view["role_label"] = view["role"].map(CHOICE_ROLE_LABELS)
    view["class_label"] = view["item_class"].map(ITEM_CLASS_LABELS)
    view["source_label"] = view["source"].map(
        lambda s: "Humans" if s == "human" else _short_model(s)
    )
    # Order sources by locking-lure share on invalid-locking items (bias order),
    # so the most human-like models sit next to the Humans reference bar.
    lure = (
        view[
            (view["item_class"] == "invalid_locking") & (view["role"] == "locking_lure")
        ]
        .set_index("source")["share"]
        .reindex(view["source"].unique())
        .fillna(0.0)
        .sort_values()
    )
    source_order = ["Humans" if s == "human" else _short_model(s) for s in lure.index]

    fig = px.bar(
        view,
        x="share",
        y="source_label",
        color="role_label",
        facet_col="class_label",
        orientation="h",
        color_discrete_map=_choice_role_colors(),
        category_orders={
            "role_label": list(CHOICE_ROLE_PLOT_ORDER),
            "class_label": [ITEM_CLASS_LABELS[c] for c in ITEM_CLASS_ORDER],
            "source_label": source_order,
        },
        labels={"share": "Choice share", "source_label": "", "role_label": "Choice"},
        height=max(360, 22 * len(source_order)),
    )
    fig.update_layout(barmode="stack", legend_title_text="")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download choice-distribution CSV (current selection)",
        data=view.drop(columns=["role_label", "class_label", "source_label"])
        .to_csv(index=False)
        .encode("utf-8"),
        file_name=f"exp2_choice_distribution_{regime_mode}_{cot_key}.csv",
        mime="text/csv",
        key="exp2choice_download",
    )

    # ── Drill-down: per-item option heatmap, Humans vs one selected model ──
    with st.expander("Per-item option heatmap (Humans vs one model)"):
        if per_item.empty:
            st.info("Per-item table not found; re-run the pipeline script.")
            return
        st.caption(
            "Each cell is the share of choices on that item's option "
            "(✓ = correct option, ★ = locking lure). Point-conclusion valid "
            "items have four options, so column (e) is blank there."
        )
        model_pick = st.selectbox(
            "Model",
            selected,
            format_func=_short_model,
            key="exp2choice_heatmap_model",
        )
        item_meta = (
            per_item[["item_id", "item_class"]]
            .drop_duplicates()
            .assign(
                _rank=lambda d: d["item_class"].map(
                    {c: i for i, c in enumerate(ITEM_CLASS_ORDER)}
                )
            )
            .sort_values(["_rank", "item_id"])
        )
        item_order = item_meta["item_id"].tolist()

        human_sub = per_item[per_item["source"] == "human"]
        model_sub = per_item[
            (per_item["source"] == model_pick) & (per_item["cot_condition"] == cot_key)
        ]
        if regime_mode != REGIME_MODE_NATIVE:
            model_sub = model_sub[model_sub["regime"] == REGIME_MODE_MAP[regime_mode]]
        else:
            model_sub = model_sub[model_sub["is_native_regime"] == True]  # noqa: E712

        col_h, col_m = st.columns(2)
        with col_h:
            st.plotly_chart(
                _exp2_option_heatmap(human_sub, "Humans", item_order),
                use_container_width=True,
            )
        with col_m:
            if model_sub.empty:
                st.info(f"No rows for {_short_model(model_pick)} under this filter.")
            else:
                st.plotly_chart(
                    _exp2_option_heatmap(
                        model_sub, _short_model(model_pick), item_order
                    ),
                    use_container_width=True,
                )


def _overview_key_results(df: pd.DataFrame, dv: str) -> dict:
    """
    Headline metrics recomputed for the currently filtered selection.

    Returns the **locking gap** (accuracy on invalid locking circle items minus
    invalid non-locking circle items; negative is the human-like direction —
    same sign convention as ``locking_accuracy_gap`` in the Model Overview), the
    **CoT effect** (accuracy with any chain-of-thought minus No-CoT), and the
    **best / worst model** by accuracy. The locking gap stays within the circle
    family (never pooled with point-conclusion items). Any value whose slice is
    empty is ``NaN`` / ``None``.
    """
    out: dict = {
        "locking_gap": float("nan"),
        "cot_effect": float("nan"),
        "best": None,
        "best_acc": float("nan"),
        "worst": None,
        "worst_acc": float("nan"),
    }
    valid = df.dropna(subset=[dv])
    needed = {"validity", "is_locking", "cot_condition", "inference_family"}
    if valid.empty or not needed.issubset(valid.columns):
        return out
    circle_inv = valid[
        _invalid_mask(valid) & valid["inference_family"].eq("circle_conclusion")
    ]
    lock = circle_inv[circle_inv["is_locking"].eq(True)]
    nonlock = circle_inv[circle_inv["is_locking"].eq(False)]
    if not lock.empty and not nonlock.empty:
        out["locking_gap"] = float(lock[dv].mean() - nonlock[dv].mean())
    no_cot = valid[valid["cot_condition"] == "no_cot"]
    with_cot = valid[valid["cot_condition"].isin(["cot", "think"])]
    if not no_cot.empty and not with_cot.empty:
        out["cot_effect"] = float(with_cot[dv].mean() - no_cot[dv].mean())
    per_model = valid.groupby("model_id")[dv].mean()
    if not per_model.empty:
        out["best"] = _short_model(per_model.idxmax())
        out["best_acc"] = float(per_model.max())
        out["worst"] = _short_model(per_model.idxmin())
        out["worst_acc"] = float(per_model.min())
    return out


def _tab_overview(df: pd.DataFrame, human_agg: pd.DataFrame) -> None:
    if df.empty:
        st.info("No data matches the current filters.")
        return

    # Graded DV where available: proportion_correct == correct_bool for every
    # single-draw row (all Local, and Frontier models run once), so this only
    # changes the replicated Frontier arms. See _accuracy_table(graded=...).
    acc_dv = (
        "proportion_correct" if "proportion_correct" in df.columns else "correct_bool"
    )
    valid_rows = df.dropna(subset=[acc_dv])
    mean_acc = valid_rows[acc_dv].mean() if not valid_rows.empty else float("nan")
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

    # Key-result strip: three headline numbers that recompute under the sidebar
    # filters, so the landing view answers "what does the current selection say?"
    key = _overview_key_results(df, acc_dv)
    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Locking gap (circle: lock − non)",
        f"{key['locking_gap']:+.1%}" if not np.isnan(key["locking_gap"]) else "—",
        help="Accuracy on invalid *locking* circle items minus invalid "
        "non-locking circle items. Negative is the human-like direction (worse "
        "on locking). Within the circle family only.",
    )
    k2.metric(
        "CoT effect (any CoT − No-CoT)",
        f"{key['cot_effect']:+.1%}" if not np.isnan(key["cot_effect"]) else "—",
        help="Mean accuracy with CoT or native <think> minus No-CoT, over the "
        "current selection.",
    )
    if key["best"] is not None:
        k3.metric(
            f"Best model: {key['best']}",
            f"{key['best_acc']:.1%}",
            delta=f"worst: {key['worst']} ({key['worst_acc']:.0%})",
            delta_color="off",
        )
    else:
        k3.metric("Best / worst model", "—")

    st.markdown("---")

    # Accuracy by model × regime × CoT
    st.subheader("Accuracy by model, regime and CoT condition")
    acc = _accuracy_table(df, ["model_id", "regime", "cot_condition"], graded=True)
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
        labels={
            "model_short": "Model",
            "accuracy": "Accuracy",
            "group": "Regime · CoT",
        },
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

    if "n_replicates" in df.columns and (df["n_replicates"] > 1).any():
        n_replicated_models = int(df.loc[df["n_replicates"] > 1, "model_id"].nunique())
        st.caption(
            f"**Graded scoring for replicated models.** {n_replicated_models} model(s) "
            "in this view were queried several times per item (repeat draws to average "
            "out hosted-API nondeterminism). Their bars use each item's *proportion of "
            "parsed draws correct*, not a majority vote of those draws: an item answered "
            "correctly on 2 of 3 draws counts as 0.67, not 1. Single-draw models are "
            "unchanged. CIs for a graded model are a normal approximation on the "
            "item-level mean rather than the Wilson interval used elsewhere."
        )

    # Accuracy by validity × family, faceted by model
    st.subheader("Accuracy by validity and inference family")
    acc2 = _accuracy_table(
        df, ["model_id", "validity", "inference_family"], graded=True
    )
    acc2["model_short"] = acc2["model_id"].map(_short_model)
    acc2["family_label"] = acc2["inference_family"].map(
        lambda f: FAMILY_LABELS.get(f, f)
    )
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
        labels={
            "validity": "Validity",
            "accuracy": "Accuracy",
            "family_label": "Family",
        },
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
        fail_by_model["parse_rate"] = (
            fail_by_model["n_parsed"] / fail_by_model["n_total"]
        )
        fail_by_model["Model"] = fail_by_model["model_id"].map(_short_model)
        fail_by_model["Parse rate"] = fail_by_model["parse_rate"].map(
            lambda v: f"{v:.1%}"
        )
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
    source = (
        str(row["source"])
        if "source" in row.index and pd.notna(row.get("source"))
        else DEFAULT_SOURCE
    )

    st.markdown("---")

    # ── item header ──────────────────────────────────────────────────────────
    item_stim = stimuli[stimuli["item_id"] == item_id]
    correct_idx = (
        int(item_stim.iloc[0]["correct_answer_index"]) if not item_stim.empty else -1
    )
    correct_letter = (
        _OPTION_LETTERS[correct_idx] if 0 <= correct_idx < len(_OPTION_LETTERS) else "?"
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
            fam = FAMILY_LABELS.get(
                str(row["inference_family"]), str(row["inference_family"])
            )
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
                f"- Predicted: `({pred_letter})` "
                if pred_letter
                else "- Predicted: `(not parsed)`"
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
                st.info(
                    f"No generation record for item `{item_id}` / variant `{variant}`."
                )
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
                            model_id,
                            item_id,
                            variant,
                            trace,
                            get_option_letters(n_conc),
                            text,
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
    counts = tmp.groupby(["model_short", "status"]).size().reset_index(name="n")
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
        "Reviewed",
        "Source",
        "Model",
        "item_id",
        "variant",
        "Status",
        "parsed_letter",
        "finish_reason",
        "correct",
        "drift",
        "text_tail",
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
    st.markdown(
        f"**{len(disagree):,}** item(s) where the verbalized parse and "
        "logprob choice disagree:"
    )
    show = [
        c
        for c in [
            "Model",
            "item_id",
            "cot_condition",
            "inference_family",
            "validity",
            "Verbalized",
            "Raw logprob",
            "DC-PMI",
        ]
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
        model_id,
        item_id,
        variant,
        trace.status,
        trace.decision_letter,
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
            "No final answer",
            on_click=_rr_record,
            args=("correct", "none"),
            key=f"rr_na_{cursor}",
            use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})",
                on_click=_rr_record,
                args=("wrong", letter),
                key=f"rr_miss_{letter}_{cursor}",
                use_container_width=True,
            )
    else:
        d = trace.decision_letter
        st.caption(f"Parser committed to ({d}) — confirm, or pick the actual answer.")
        cols[0].button(
            f"Correct ({d})",
            on_click=_rr_record,
            args=("correct", d),
            key=f"rr_ok_{cursor}",
            type="primary",
            use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})",
                on_click=_rr_record,
                args=("wrong", letter),
                key=f"rr_wrong_{letter}_{cursor}",
                use_container_width=True,
            )

    nav1, nav2, _sp = st.columns([1, 1, 6])
    nav1.button(
        "Back",
        on_click=_rr_nav,
        args=(-1,),
        key=f"rr_back_{cursor}",
        disabled=cursor == 0,
        use_container_width=True,
    )
    nav2.button(
        "Skip",
        on_click=_rr_nav,
        args=(1,),
        key=f"rr_skip_{cursor}",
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
        "Models",
        models_all,
        default=models_all,
        format_func=_short_model,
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
            "Model",
            "Regime",
            "term",
            "coef",
            "std_err",
            "z",
            "p (sig)",
            "OR [95% CI]",
            "fit_status",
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
        t
        for t in sub["term"].unique()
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
    has_source = "source" in responses.columns and responses["source"].nunique() > 1
    exps = sorted(human_item["experiment"].dropna().unique())
    if has_source:
        src_c, c1, c2, c3 = st.columns(4)
        sources = sorted(responses["source"].unique())
        source_sel = src_c.selectbox(
            "Source",
            sources,
            index=sources.index("raw") if "raw" in sources else 0,
            key="ia_src",
            help="Which evaluation run to show. The 'no final answer' markers "
            "correspond to the run the parse-audit labels were made on (raw).",
        )
        responses = responses[responses["source"] == source_sel]
    else:
        c1, c2, c3 = st.columns(3)
    experiment = c1.selectbox(
        "Human experiment",
        exps,
        format_func=lambda e: f"Experiment {int(e)}",
        key="ia_exp",
        help="Phase 1 uses the Experiment-1 instructions; item_ids recur across "
        "experiments with different human accuracy.",
    )
    regime = c2.selectbox(
        "Regime",
        sorted(responses["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="ia_reg",
    )
    cot = c3.selectbox(
        "CoT condition",
        sorted(responses["cot_condition"].dropna().unique()),
        format_func=lambda c: COT_LABELS.get(c, c),
        key="ia_cot",
    )
    all_models = sorted(responses["model_id"].dropna().unique())
    models = st.multiselect(
        "Models",
        all_models,
        default=all_models,
        format_func=_short_model,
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
        "Bias metric",
        sorted(t["metric"].dropna().unique()),
        format_func=lambda m: METRIC_LABELS.get(m, m),
        key="h1_metric",
    )
    regime = c2.selectbox(
        "Regime",
        sorted(t["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="h1_reg",
    )
    cot = c3.selectbox(
        "CoT",
        sorted(t["cot_condition"].dropna().unique()),
        format_func=lambda c: COT_LABELS.get(c, c),
        key="h1_cot",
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
        sub,
        x="Model",
        y="rate",
        color="Family",
        barmode="group",
        error_y="err_hi",
        error_y_minus="err_lo",
        color_discrete_map={"Circle conclusion": ACCENT, "Point conclusion": SYS_AMBER},
        labels={"rate": "Biased-commitment rate"},
        height=400,
        hover_data=["n_items", "n_biased", "p_value_greater"],
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    for ch in sorted(sub["chance_rate"].dropna().unique()):
        fig.add_hline(
            y=ch,
            line_dash="dot",
            line_color=MUTED,
            annotation_text=f"chance = {ch:.0%}",
            annotation_font_size=10,
        )
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    show = [
        c
        for c in [
            "Model",
            "Family",
            "n_items",
            "n_biased",
            "rate",
            "chance_rate",
            "excess_over_chance",
            "p_value_greater",
        ]
        if c in sub.columns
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
        "Bias metric",
        sorted(t["metric"].dropna().unique()),
        format_func=lambda m: METRIC_LABELS.get(m, m),
        key="h2_metric",
    )
    regime = c2.selectbox(
        "Regime",
        sorted(t["regime"].dropna().unique()),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="h2_reg",
    )
    fam = c3.selectbox(
        "Family",
        sorted(t["inference_family"].dropna().unique()),
        format_func=lambda f: FAMILY_LABELS.get(f, f),
        key="h2_fam",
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
        id_vars=["Model"],
        value_vars=["rate_no_cot", "rate_cot"],
        var_name="Condition",
        value_name="rate",
    )
    melt["Condition"] = melt["Condition"].map(
        {"rate_no_cot": "No CoT", "rate_cot": "CoT"}
    )
    fig = px.bar(
        melt,
        x="Model",
        y="rate",
        color="Condition",
        barmode="group",
        color_discrete_map={"No CoT": SYS_GRAY, "CoT": ACCENT},
        labels={"rate": "Biased-commitment rate"},
        height=400,
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)

    sub["McNemar p"] = sub["mcnemar_p_value"].map(lambda v: f"{v:.3g}")
    show = [
        c
        for c in [
            "Model",
            "n_paired",
            "rate_no_cot",
            "rate_cot",
            "rate_diff",
            "McNemar p",
        ]
        if c in sub.columns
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
        [
            "GLM & forest",
            "Item accuracy vs humans",
            "H1 · Locking bias",
            "H2 · CoT effect",
        ]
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
    shown = (
        [f for f in all_figs if query.lower() in f.name.lower()] if query else all_figs
    )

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
        "Useful for verifying prompts and debugging parse failures. "
        "Items are listed as `item_id · PPCC code`; type either into the "
        "**Item** box to filter the list."
    )

    has_source = "source" in responses.columns
    all_sources = (
        sorted(responses["source"].dropna().unique())
        if has_source
        else [DEFAULT_SOURCE]
    )

    s_col, r_col, i_col = st.columns([1, 2, 2])
    sel_source = s_col.selectbox("Source", all_sources, key="ri_src")
    src_df = responses[responses["source"] == sel_source] if has_source else responses
    all_models = sorted(src_df["model_id"].dropna().unique())
    sel_model = r_col.selectbox(
        "Model", all_models, format_func=_short_model, key="ri_m"
    )
    ppcc_by_item = _ppcc_by_item()
    all_items = sorted(src_df["item_id"].dropna().unique())
    sel_item = i_col.selectbox(
        "Item",
        all_items,
        format_func=lambda item_id: _item_ppcc_label(item_id, ppcc_by_item),
        help=(
            "Type an item_id (`inv_012`) or a PPCC code (`PPCC_45`) to filter. "
            "PPCC codes are Hamami & Amalric (2024)'s per-inference numbering."
        ),
        key="ri_i",
    )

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
                            + _correctness_pill(
                                parsed_letter, parsed_index, correct_index
                            )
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
                                "model_id",
                                "model_revision",
                                "item_id",
                                "problem_number",
                                "inference_family",
                                "validity",
                                "sampling_params",
                                "timestamp_utc",
                            ]
                            meta_rows = []
                            for k in meta_keys:
                                v = gr.get(k, None)
                                if v is None:
                                    continue
                                # Flatten sampling_params dict into individual rows
                                if k == "sampling_params" and isinstance(v, dict):
                                    for pk, pv in v.items():
                                        meta_rows.append(
                                            {"Field": pk, "Value": str(pv)}
                                        )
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
def _load_visual_responses(source: str = VISION_CANONICAL_SOURCE) -> pd.DataFrame:
    """Vision responses (labeled overlay if present and fresh, else baseline).

    Mirrors :func:`_preferred_responses_path` for the per-tier vision tables
    written by ``13_compute_phase2b_visual_responses`` / ``13c``. ``source``
    selects the vision tier: the open-weights bucket (``raw``) or the hosted-API
    frontier bucket (``raw-frontier-visual``); see :data:`VISION_SOURCES`."""
    cfg = VISION_SOURCES.get(source, VISION_SOURCES[VISION_CANONICAL_SOURCE])
    base, lab = cfg["baseline"], cfg["labeled"]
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


def _visual_source_dir(source: str) -> Path:
    """Raw-output dir for a vision source.

    The frontier-visual bucket lives outside the global :data:`SOURCES` map (so
    ``_load_responses`` never pulls it into the Phase-1 text frame), so resolve
    it from :data:`VISION_SOURCES` first, falling back to ``_source_dir`` for the
    open-weights buckets (raw, raw-cpu, …)."""
    if source in VISION_SOURCES:
        return VISION_SOURCES[source]["dir"]
    return _source_dir(source)


@st.cache_data
def _visual_model_dirs() -> dict[str, list[str]]:
    """{source: [model_id, ...]} for every source dir holding exp4_visual runs.

    Scans the global :data:`SOURCES` buckets plus the vision-only frontier
    bucket. Cached: this globs the results tree and is consulted by three
    sub-tabs, so without caching it re-scanned the filesystem several times per
    rerun."""
    scan = {src: cfg["dir"] for src, cfg in SOURCES.items()}
    scan[VISION_FRONTIER_SOURCE] = VISION_SOURCES[VISION_FRONTIER_SOURCE]["dir"]
    out: dict[str, list[str]] = {}
    for source, root in scan.items():
        if not root.exists():
            continue
        models = sorted(
            p.parent.parent.name.replace("--", "/")
            for p in root.glob("*/exp4_visual/generations.jsonl")
        )
        if models:
            out[source] = models
    return out


def _visual_model_dirs_view(
    vision_source: str = VISION_CANONICAL_SOURCE,
) -> dict[str, list[str]]:
    """
    The exp4_visual sources browsable within the selected vision tier.

    The Frontier tier exposes only ``raw-frontier-visual``. The Local tier
    exposes every open-weights vision bucket in local research mode (raw,
    raw-cpu, …), but public mode pins it to ``VISION_CANONICAL_SOURCE`` so
    supervisors cannot switch to exploratory raw-cpu runs.
    """
    dirs = _visual_model_dirs()
    if vision_source == VISION_FRONTIER_SOURCE:
        return {s: m for s, m in dirs.items() if s == VISION_FRONTIER_SOURCE}
    local = {s: m for s, m in dirs.items() if s != VISION_FRONTIER_SOURCE}
    if _public_mode():
        return {s: m for s, m in local.items() if s == VISION_CANONICAL_SOURCE}
    return local


@st.cache_data
def _load_visual_generations(
    model_id: str, source: str = VISION_CANONICAL_SOURCE
) -> pd.DataFrame:
    path = (
        _visual_source_dir(source)
        / _model_slug(model_id)
        / "exp4_visual"
        / "generations.jsonl"
    )
    return _jsonl_to_df(path)


@st.cache_data
def _load_visual_scores(
    model_id: str, source: str = VISION_CANONICAL_SOURCE
) -> pd.DataFrame:
    path = (
        _visual_source_dir(source)
        / _model_slug(model_id)
        / "exp4_visual"
        / "scores.jsonl"
    )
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
                *VISUAL_LABEL_KEY,
                "parsed_letter",
                "status",
                "label",
                "human_answer",
                "note",
                "gen_text_sha256",
                "timestamp_utc",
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


def _viz_accuracy_subtab(
    responses: pd.DataFrame, source: str = VISION_CANONICAL_SOURCE
) -> None:
    st.markdown(
        "Per-condition accuracy by model and regime. The locking-bias metrics "
        "(`table10`, computed by `14c`) are shown below when present."
    )
    # Only offer regimes actually present in this tier: hosted APIs are
    # verbalized-FC only, so the DC-PMI / raw-logprob options would be empty.
    regimes_present = [r for r in VISUAL_REGIME_ORDER if r in set(responses["regime"])]
    if not regimes_present:
        regimes_present = list(VISUAL_REGIME_ORDER)
    default_regime = "dc_pmi" if "dc_pmi" in regimes_present else regimes_present[0]
    regime = st.selectbox(
        "Regime",
        regimes_present,
        index=regimes_present.index(default_regime),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key=f"viz_acc_regime_{source}",
    )
    sub = responses[responses["regime"] == regime]
    acc = _accuracy_table(sub, ["model_id", "image_condition"])
    if acc.empty:
        st.info("No accuracy rows for this regime yet.")
    else:
        acc = acc.assign(model=acc["model_id"].map(_short_model))
        fig = px.bar(
            acc,
            x="model",
            y="accuracy",
            color="image_condition",
            barmode="group",
            error_y=acc["ci_hi"] - acc["accuracy"],
            error_y_minus=acc["accuracy"] - acc["ci_lo"],
            category_orders={"image_condition": IMAGE_CONDITIONS},
            title=f"Accuracy by image condition — {REGIME_LABELS.get(regime, regime)}",
        )
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(_style_fig(fig), use_container_width=True)

    table10 = _viz_table_tier("table10_exp4_visual_accuracy.csv", source)
    if not table10.empty:
        st.markdown(
            "**`table10` — rates by model × regime × image_condition (Wilson CI)**"
        )
        st.dataframe(table10, hide_index=True, use_container_width=True)
    else:
        st.caption("Run `python -m src.14c_phase2b_visual_accuracy` to build table10.")


def _viz_figure(name: str, caption: str) -> None:
    fp = RESULTS / "figures" / name
    if fp.exists():
        st.image(str(fp), caption=caption, use_container_width=True)
    else:
        st.caption(f"`{name}` not found — run its script to generate it.")


def _vision_tier_name(base: str, source: str) -> str:
    """Insert the ``_frontier`` tier suffix before a table/figure's extension.

    ``table10_exp4_visual_accuracy.csv`` → ``..._accuracy_frontier.csv`` for the
    frontier tier; unchanged for the open-weights tier."""
    if source != VISION_FRONTIER_SOURCE:
        return base
    stem, _, ext = base.rpartition(".")
    return f"{stem}_frontier.{ext}"


def _viz_figure_tier(base_name: str, caption: str, source: str) -> None:
    """Render the tier's variant of a figure, or a note when the analysis has no
    frontier counterpart (scale / regime-agreement views need params / >1
    regime, which hosted APIs lack)."""
    if source == VISION_FRONTIER_SOURCE and base_name in VISION_FRONTIER_UNDEFINED_FIGS:
        st.caption(
            f"_{caption}_ — not defined for hosted APIs "
            "(verbalized-FC only: no scoring-regime or parameter-count axis)."
        )
        return
    _viz_figure(_vision_tier_name(base_name, source), caption)


def _viz_table_tier(base_csv: str, source: str) -> pd.DataFrame:
    """Load the tier's variant of a results table (``*_frontier.csv`` on the
    frontier tier)."""
    return _load_table(_vision_tier_name(base_csv, source))


def _viz_headline_subtab(source: str = VISION_CANONICAL_SOURCE) -> None:
    st.markdown(
        "Headline locking-bias results. The paper-faithful metric "
        "`locked_config_commitment` is defined on the 4 locking-invalid items; "
        "the per-model McNemar (`table06`) is descriptive (N=4), and the "
        "panel mixed-effects model (`table09`) is the powered headline."
    )
    table06 = _viz_table_tier("table06_exp4_visual_paired.csv", source)
    if not table06.empty:
        st.markdown("**`table06` — per-model paired McNemar (descriptive)**")
        st.dataframe(table06, hide_index=True, use_container_width=True)
    table09 = _viz_table_tier("table09_exp4_visual_panel.csv", source)
    if not table09.empty:
        st.markdown("**`table09` — panel mixed-effects + pooled McNemar (headline)**")
        st.dataframe(table09, hide_index=True, use_container_width=True)
    else:
        st.caption("Run `python -m src.14b_phase2b_visual_panel` to build table09.")
    c1, c2 = st.columns(2)
    with c1:
        _viz_figure_tier(
            "fig09_exp4_visual_paired.png", "fig09 · per-model paired effect", source
        )
        _viz_figure_tier(
            "fig12_exp4_visual_accuracy.png", "fig12 · per-condition rates", source
        )
    with c2:
        _viz_figure_tier(
            "fig11_exp4_visual_panel.png", "fig11 · panel coefficient", source
        )
        _viz_figure_tier(
            "fig14_exp4_visual_cross_model_bias.png", "fig14 · bias vs scale", source
        )


def _viz_diagram_subtab(
    responses: pd.DataFrame, vision_source: str = VISION_CANONICAL_SOURCE
) -> None:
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
    model_dirs = _visual_model_dirs_view(vision_source)
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return
    sources = list(model_dirs.keys())
    c0, c1, c2 = st.columns([1, 2, 2])
    source = c0.selectbox("Source", sources, key=f"viz_diag_src_{vision_source}")
    models = model_dirs[source]
    model_id = c1.selectbox(
        "Model", models, format_func=_short_model, key="viz_diag_model"
    )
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
    return {str(i): int(c) for i, c in zip(sub["item_id"], sub["correct_answer_index"])}


def _attach_visual_review_state(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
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
        "Reviewed",
        "Model",
        "item_id",
        "image_condition",
        "Status",
        "parsed_letter",
        "finish_reason",
        "correct",
        "drift",
        "text_tail",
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
        c
        for c in [
            "Model",
            "item_id",
            "image_condition",
            "validity",
            "Verbalized",
            "Raw logprob",
            "DC-PMI",
        ]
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
        model_id,
        item_id,
        condition,
        trace.status,
        trace.decision_letter,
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
            "No final answer",
            on_click=_vrr_record,
            args=("correct", "none"),
            key=f"vrr_na_{cursor}",
            use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})",
                on_click=_vrr_record,
                args=("wrong", letter),
                key=f"vrr_miss_{letter}_{cursor}",
                use_container_width=True,
            )
    else:
        d = trace.decision_letter
        st.caption(f"Parser committed to ({d}) — confirm, or pick the actual answer.")
        cols[0].button(
            f"Correct ({d})",
            on_click=_vrr_record,
            args=("correct", d),
            key=f"vrr_ok_{cursor}",
            type="primary",
            use_container_width=True,
        )
        for j, letter in enumerate(allowed):
            cols[j + 1].button(
                f"({letter})",
                on_click=_vrr_record,
                args=("wrong", letter),
                key=f"vrr_wrong_{letter}_{cursor}",
                use_container_width=True,
            )

    nav1, nav2, _sp = st.columns([1, 1, 6])
    nav1.button(
        "Back",
        on_click=_vrr_nav,
        args=(-1,),
        key=f"vrr_back_{cursor}",
        disabled=cursor == 0,
        use_container_width=True,
    )
    nav2.button(
        "Skip",
        on_click=_vrr_nav,
        args=(1,),
        key=f"vrr_skip_{cursor}",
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


def _viz_labeling_subtab(vision_source: str = VISION_CANONICAL_SOURCE) -> None:
    st.markdown(
        "Audit the verbalized-FC parse on the vision generations and record a "
        "verdict — same workflow as the Phase-1 **Parse Audit** tab (a triage "
        "table or a one-click rapid review), keyed on `image_condition`. "
        "Verdicts are stamped with the generation fingerprint and saved to "
        "`results/parse_audit/parse_audit_labels_visual.csv`; apply them with "
        "`python -m src.13c_apply_human_labels_visual`."
    )
    model_dirs = _visual_model_dirs_view(vision_source)
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return

    c0, c1 = st.columns([1, 3])
    source = c0.selectbox("Source", list(model_dirs), key=f"vaudit_src_{vision_source}")
    models_all = model_dirs[source]
    models = c1.multiselect(
        "Models",
        models_all,
        default=models_all,
        format_func=_short_model,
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


def _viz_supplementary_subtab(source: str = VISION_CANONICAL_SOURCE) -> None:
    st.markdown("Cross-regime agreement and the vision↔human accuracy correlation.")
    _viz_figure_tier(
        "fig13_exp4_visual_regime_agreement.png",
        "fig13 · inter-regime agreement (per model × condition)",
        source,
    )
    if source != VISION_FRONTIER_SOURCE:
        t11 = _viz_table_tier("table11_exp4_visual_regime_agreement.csv", source)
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
    _viz_figure_tier(
        "fig15_exp4_visual_human_correlation.png",
        "fig15 · per-item vision↔human accuracy (Exp 4)",
        source,
    )
    t13 = _viz_table_tier("table13_exp4_visual_human_correlation.csv", source)
    if not t13.empty:
        with st.expander("table13 — human correlation"):
            st.dataframe(t13, hide_index=True, use_container_width=True)


def _viz_raw_subtab(vision_source: str = VISION_CANONICAL_SOURCE) -> None:
    st.markdown(
        "Low-level exp4_visual JSONL drill-down for any (model, item, condition)."
    )
    model_dirs = _visual_model_dirs_view(vision_source)
    if not model_dirs:
        st.info("No exp4_visual runs found under results/.")
        return
    c0, c1, c2, c3 = st.columns([1, 2, 2, 1])
    source = c0.selectbox(
        "Source", list(model_dirs.keys()), key=f"viz_raw_src_{vision_source}"
    )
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
            "gen",
            gr.get("generated_text", "") or "(empty)",
            height=240,
            disabled=True,
            label_visibility="collapsed",
            key="viz_raw_gentext",
        )
    st.markdown("#### Candidate scores")
    if not scores.empty and "item_id" in scores.columns:
        sc = scores[scores["item_id"] == item_id]
        # full-prompt rows for this condition + the shared image-stripped baseline
        sc = sc[sc["image_condition"].isin([condition, "none"])]
        show = [
            c
            for c in [
                "variant",
                "image_condition",
                "candidate_index",
                "candidate_text",
                "sequence_logprob",
                "n_completion_tokens",
            ]
            if c in sc.columns
        ]
        st.dataframe(sc[show], hide_index=True, use_container_width=True)
    else:
        st.info("No scores file for this model.")


def _vision_available_panels() -> dict[str, str]:
    """{panel_label: vision_source} for the vision tiers that have runs on disk,
    in :data:`VISION_PANEL_TO_SOURCE` order (Local first)."""
    present = _visual_model_dirs()
    local_present = any(s != VISION_FRONTIER_SOURCE for s in present)
    out: dict[str, str] = {}
    for panel, src in VISION_PANEL_TO_SOURCE.items():
        if (src == VISION_FRONTIER_SOURCE and src in present) or (
            src == VISION_CANONICAL_SOURCE and local_present
        ):
            out[panel] = src
    return out


def _tab_vision() -> None:
    # Vision has two never-pooled tiers: open-weights (results/raw) and hosted-API
    # frontier (results/raw-frontier-visual). This tier radio is deliberately
    # independent of the sidebar Local/Frontier panel (which maps to the *text*
    # buckets raw-tok1024 / raw-frontier): the vision tiers point at different
    # dirs and different responses CSVs. Frontier is verbalized-FC only, so its
    # scale- and regime-based views have no counterpart (shown as a note).
    panels = _vision_available_panels()
    if len(panels) > 1:
        panel = st.radio(
            "Vision tier",
            list(panels),
            horizontal=True,
            key="viz_tier",
            help=(
                "Open-weights vision models (results/raw) vs hosted-API frontier "
                "models. Never pooled: hosted APIs are verbalized-FC only, with "
                "no logprob-scored regimes and no parameter count."
            ),
        )
    else:
        panel = next(iter(panels), VISION_PANEL_LOCAL)
    source = panels.get(panel, VISION_CANONICAL_SOURCE)

    responses = _load_visual_responses(source)
    if responses.empty:
        script = (
            "python -m src.13_compute_phase2b_visual_responses "
            "--results-raw results/raw-frontier-visual "
            "--output data/processed/exp4_visual_responses_frontier.csv"
            if source == VISION_FRONTIER_SOURCE
            else "python -m src.13_compute_phase2b_visual_responses"
        )
        st.info(
            f"No vision responses for this tier. Run `{script}` once the "
            "exp4_visual runs are in place."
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
    tier_note = (
        " · hosted-API tier (verbalized-FC only)"
        if source == VISION_FRONTIER_SOURCE
        else ""
    )
    st.markdown(
        _pill(
            f"{n_models} model(s)  ·  {badge}{tier_note}",
            ACCENT if n_human else SYS_GRAY,
        ),
        unsafe_allow_html=True,
    )
    # Lazy sub-tabs: ``st.tabs`` renders *every* tab body on every rerun, so a
    # single filter change paid for all six vision views (incl. the per-model
    # re-parse and the figure/image renders). A segmented control runs only the
    # selected view per rerun — ~6x less work per interaction — while keeping a
    # tab-like UI. Sub-tab widget keys stay unique, so no element-key clashes.
    subtabs = {
        "Accuracy & bias": lambda: _viz_accuracy_subtab(responses, source),
        "Locking-bias headline": lambda: _viz_headline_subtab(source),
        "Diagrams": lambda: _viz_diagram_subtab(responses, source),
        "Parse audit & labeling": lambda: _viz_labeling_subtab(source),
        "Cross-regime & humans": lambda: _viz_supplementary_subtab(source),
        "Raw inspector": lambda: _viz_raw_subtab(source),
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


# ─── shared: curated-metadata model-subset picker ────────────────────────────


# Colour swatches used to tint the filter labels by family (§ picker). Emoji
# swatches are the only per-option colouring st.multiselect supports portably,
# so we prefix each label with one; the mapping is deterministic on the full
# family list so a family keeps its colour across sessions and subsets.
_SWATCH_GLYPHS = ["🔴", "🟠", "🟡", "🟢", "🔵", "🟣", "🟤", "⚫"]


def _family_swatch_map() -> dict[str, str]:
    """Deterministic family → colour-swatch glyph, stable across subsets."""
    fams = sorted(load_model_metadata()["family"].dropna().unique())
    return {fam: _SWATCH_GLYPHS[i % len(_SWATCH_GLYPHS)] for i, fam in enumerate(fams)}


def _model_subset_picker(available: list[str], key_prefix: str) -> list[str]:
    """
    Render family / base-vs-instruct / size / model controls from the curated
    metadata (``src/model_metadata.py``) and return the selected model-id subset.

    Shared by the Reasoning Audit and Results Explorer tabs. ``available`` bounds
    the choices to the models actually present in the data at hand. Models with
    no metadata row are still offered (surfaced separately) so a newly-added run
    is never silently dropped.

    The filters cascade top-down: Family narrows the Generation and Model pools,
    Generation narrows the Model pool. Family / Generation / Model labels carry a
    colour swatch so models of one family read as a group.
    """
    meta_all = load_model_metadata()
    meta = meta_all[meta_all["model_id"].isin(available)]
    sizes = meta["n_params_b"].dropna()
    max_size = float(sizes.max()) if not sizes.empty else 0.0

    swatch = _family_swatch_map()
    gen_family = dict(zip(meta_all["generation"], meta_all["family"]))
    model_family = dict(zip(meta_all["model_id"], meta_all["family"]))

    def _glyph(family) -> str:
        return swatch.get(family, "⚪") if isinstance(family, str) else "⚪"

    row1 = st.columns([2, 2, 1])
    with row1[0]:
        fams = sorted(meta["family"].dropna().unique())
        sel_fams = st.multiselect(
            "Family",
            fams,
            default=fams,
            format_func=lambda f: f"{_glyph(f)} {f}",
            key=f"{key_prefix}_fam",
        )
    with row1[1]:
        # Generation pool cascades from the selected families.
        gens = sorted(
            meta.loc[meta["family"].isin(sel_fams), "generation"].dropna().unique()
        )
        sel_gens = _cascade_multiselect(
            "Generation",
            gens,
            f"{key_prefix}_gen",
            format_func=lambda g: f"{_glyph(gen_family.get(g))} {g}",
        )
    with row1[2]:
        kind = st.radio(
            "Type", ["All", "Instruct only", "Base only"], key=f"{key_prefix}_kind"
        )

    row2 = st.columns([1, 1, 1])
    with row2[0]:
        min_size = (
            st.slider(
                "Min size (B)",
                0.0,
                max_size,
                0.0,
                step=0.5,
                key=f"{key_prefix}_minsize",
                help="Hosted models (undisclosed size) drop when the floor > 0.",
            )
            if max_size > 0
            else 0.0
        )
    with row2[1]:
        max_keep = (
            st.slider(
                "Max size (B)",
                0.0,
                max_size,
                max_size,
                step=0.5,
                key=f"{key_prefix}_maxsize",
                help="Hosted models (undisclosed size) drop when the ceiling < max.",
            )
            if max_size > 0
            else max_size
        )
    with row2[2]:
        accesses = sorted(meta["access"].dropna().unique())
        sel_access = st.multiselect(
            "Access", accesses, default=accesses, key=f"{key_prefix}_access"
        )

    keep = meta[
        meta["family"].isin(sel_fams)
        & meta["generation"].isin(sel_gens)
        & meta["access"].isin(sel_access)
    ]
    if kind == "Instruct only":
        keep = keep[keep["is_instruct"]]
    elif kind == "Base only":
        keep = keep[~keep["is_instruct"]]
    if min_size > 0:
        keep = keep[keep["n_params_b"].fillna(-1.0) >= min_size]
    if max_size > 0 and max_keep < max_size:
        # A lowered ceiling drops hosted (undisclosed → +inf) alongside big models.
        keep = keep[keep["n_params_b"].fillna(float("inf")) <= max_keep]

    unknown = sorted(set(available) - set(meta["model_id"]))
    # Model pool cascades from the family / generation / access / size filters.
    options = sorted(keep["model_id"]) + unknown
    return _cascade_multiselect(
        "Models",
        options,
        f"{key_prefix}_models",
        format_func=lambda mid: f"{_glyph(model_family.get(mid))} {_short_model(mid)}",
    )


# ─── Tab: Reasoning Audit (validate the src/16 feature extractor) ─────────────
#
# Mirrors the parse-audit trio (load/save-label + widget + panel) at the grain
# of a CoT generation's *reasoning features*: a human confirms whether a
# frozen-lexicon feature faithfully reflects the reasoning, or is a keyword-only
# false positive / a missed false negative. Personal-only; the sole write is an
# upsert to results/parse_audit/reasoning_audit_labels.csv. The goal is
# spot-checking for consistency — not labelling every generation.

REASONING_FEATURES_PATH = DATA_PROCESSED / "reasoning_features.csv"
# The frontier bucket's readable-trace features (raw-frontier: no_cot/cot/think).
# Deliberately NOT the native-effort file: its "trace" is a provider-written
# summary, not the model's own reasoning, so the src/16 lexicons do not apply to
# it (see src/16 docstring, full_native_effort note). Auditing it would validate
# the extractor against text the model never emitted.
REASONING_FEATURES_FRONTIER_PATH = DATA_PROCESSED / "reasoning_features_frontier.csv"
# The native-effort features (raw-frontier-native-effort). Used ONLY by the
# Reasoning & Effort tab, and only for its token-count / accuracy / truncation
# views — never the lexical-signature views, for the reason above. Excluded from
# the Reasoning Audit entirely (see _load_reasoning_features).
REASONING_FEATURES_NATIVE_EFFORT_PATH = (
    DATA_PROCESSED / "reasoning_features_native_effort.csv"
)
REASONING_LABELS_PATH = PARSE_AUDIT_DIR / "reasoning_audit_labels.csv"
REASONING_LABEL_KEY = ["model_id", "item_id", "cot_condition", "feature"]
REASONING_VERDICTS = ["faithful", "false_positive", "false_negative", "partial"]
_REASONING_VERDICT_DISPLAY: dict[str, str] = {
    "—": "—",
    "faithful": "Faithful",
    "false_positive": "False positive (keyword only)",
    "false_negative": "False negative (missed)",
    "partial": "Partial / unsure",
}

# Focus label -> (feature column judged, row predicate). Lets the reviewer target
# the occurrences worth checking rather than scrolling all rows. "overall" keeps
# every row and records a holistic verdict. The second block targets the
# 2026-07-09 additive columns, which are the newest and least-validated and so
# most in need of spot-checking; non_english is omitted because it is all-zero
# corpus-wide (kept for pending hosted runs), so a focus on it never has rows.
_REASONING_FOCUS_OPTIONS: dict[str, tuple[str, str]] = {
    "counterexample_markers > 0": ("counterexample_markers", "gt0"),
    "definitional_moves > 0": ("definitional_moves", "gt0"),
    "logical_connectives > 0": ("logical_connectives", "gt0"),
    "hedging > 0": ("hedging", "gt0"),
    "self_correction > 0": ("self_correction", "gt0"),
    "coordinate_instantiation (flag set)": ("coordinate_instantiation", "truthy"),
    "think_tag (flag set)": ("think_tag", "truthy"),
    "not committed": ("committed", "falsy"),
    "truncated": ("truncated", "truthy"),
    "necessity_affirmation > 0": ("necessity_affirmation", "gt0"),
    "necessity_negation > 0": ("necessity_negation", "gt0"),
    "possibility_markers > 0": ("possibility_markers", "gt0"),
    "coordinate_pair (flag set)": ("coordinate_pair", "truthy"),
    "latex_math (flag set)": ("latex_math", "truthy"),
    "markdown_structure (flag set)": ("markdown_structure", "truthy"),
    "off_task_continuation (flag set)": ("off_task_continuation", "truthy"),
    "degenerate_repetition (flag set)": ("degenerate_repetition", "truthy"),
    "prompt_echo (flag set)": ("prompt_echo", "truthy"),
    "empty_or_stub (flag set)": ("empty_or_stub", "truthy"),
    "overall (all rows)": ("overall", "all"),
}

# Feature columns shown beside the reasoning text for the reviewer. The second
# block is the 2026-07-09 additive set; the raw degeneration primitives
# (n_lines, distinct_line_ratio, max_line_repeat, compression_ratio) are shown
# instead in the dedicated readout (_render_degeneration_metrics) so the table
# stays a list of feature *outputs*.
_REASONING_FEATURE_COLS = [
    "reasoning_word_len",
    "truncated",
    "committed",
    "commit_status",
    "option_enumeration_count",
    "counterexample_markers",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    "coordinate_instantiation",
    "think_tag",
    "necessity_affirmation",
    "necessity_negation",
    "possibility_markers",
    "coordinate_pair",
    "latex_math",
    "markdown_structure",
    "off_task_continuation",
    "non_english",
    "empty_or_stub",
    "degenerate_repetition",
    "prompt_echo",
]

# Raw degeneration primitives surfaced by _render_degeneration_metrics when the
# reviewer is judging a loop/echo/stub flag — they explain *why* the flag fired.
_DEGENERATION_METRIC_COLS = [
    "n_lines",
    "max_line_repeat",
    "distinct_line_ratio",
    "compression_ratio",
]
_DEGENERATION_FOCUS_COLS = {
    "degenerate_repetition",
    "prompt_echo",
    "empty_or_stub",
}

# Fixed pixel height of the per-item problem+reasoning viewport. Holding it
# constant is what stops the verdict controls from jumping vertically as the
# reviewer pages between items of different premise/option/trace length; the
# viewport scrolls internally instead.
_ITEM_VIEWPORT_HEIGHT = 460

# ─── Classification audit (validate src/44's deterministic class assignments) ──
#
# The feature-level review above asks "did lexicon X fire faithfully here", one
# feature at a time. That is a useful question and it survives as the Feature
# check view, but it is not the question the taxonomy rests on. Since src/44
# assigns the 11 taxonomy classes to every trace in the corpus with rules, the
# question that decides whether those classes are real is "is THIS trace's class
# assignment right", and it is asked here.
#
# Three things are put side by side for one trace: the rule's assignment with
# the exact character span that triggered it, the src/16 feature values behind
# it, and the LLM analyst's label for the same trace where one exists. The
# reviewer's verdict is the tie-breaker between the last two.
#
# Verdicts are keyed by (gen_text_sha256, class), NOT by
# (model_id, item_id, cot_condition): the rules are deterministic functions of
# the text, so a verdict is a property of the text and the class. That key also
# addresses a single replicate draw, which the feature-level key cannot, and it
# means the ~76 traces sharing one of the six bare-answer texts are reviewed
# once rather than 76 times. The count of traces a verdict covers is shown.
CLASS_LABELS_PATH = PARSE_AUDIT_DIR / "reasoning_class_labels.csv"
CLASS_LABEL_KEY = ["gen_text_sha256", "class"]
CLASS_VERDICTS = ["correct", "wrong_class", "missed_class", "unsure"]
_CLASS_VERDICT_DISPLAY: dict[str, str] = {
    "—": "—",
    "correct": "Correct (the class really is there)",
    "wrong_class": "Wrong (the rule fired, the class is not there)",
    "missed_class": "Missed (the class is there, the rule did not fire)",
    "unsure": "Unsure / needs a second reader",
}

# tier -> (class table, raw bucket). Mirrors src/44's TIERS; the bucket is where
# the trace text is fetched from for highlighting.
CLASS_SOURCES: dict[str, tuple[Path, Path]] = {
    "open_weights": (
        DATA_PROCESSED / "reasoning_classes.csv",
        RESULTS_RAW_CANONICAL,
    ),
    "frontier": (
        DATA_PROCESSED / "reasoning_classes_frontier.csv",
        RESULTS_RAW_FRONTIER,
    ),
    "native_effort": (
        DATA_PROCESSED / "reasoning_classes_native_effort.csv",
        RESULTS_RAW_FRONTIER_NATIVE_EFFORT,
    ),
}
CLASS_VALIDATION_PATH = RESULTS / "tables" / "table47_class_rule_validation.csv"

# src/44, imported for its RULES so the spans highlighted here are recomputed by
# the same predicates that made the assignment. Re-deriving them from the CSV's
# single stored offset would show only the first hit; re-implementing them would
# let the view and the classifier drift.
_CLASSIFY = _load_pipeline_module(
    "44_classify_reasoning_patterns", "classify_reasoning_patterns"
)
_CLASS_RULES: dict[str, object] = {rule.name: rule for rule in _CLASSIFY.RULES}


@st.cache_data
def _load_reasoning_features() -> pd.DataFrame:
    """
    Load the reasoning-feature tables for the audit (empty frame if none exist).

    Concatenates the local canonical bucket with the frontier readable-trace
    bucket, tagging each row's ``source`` so the reviewer can tell them apart.
    The two carry disjoint ``model_id`` sets, so no label key
    (model_id, item_id, cot_condition) collides. The native-effort bucket is
    excluded on purpose (see REASONING_FEATURES_FRONTIER_PATH).

    This audit is extractor validation at the grain of a single generation, not
    an analysis panel, so pooling local and frontier here does not violate the
    Local/Frontier panel-separation rule (which exists to keep scoring regimes
    and the n_params covariate from mixing in *analyses*).
    """
    frames: list[pd.DataFrame] = []
    for path, source in (
        (REASONING_FEATURES_PATH, "local"),
        (REASONING_FEATURES_FRONTIER_PATH, "frontier"),
    ):
        if path.exists():
            frame = pd.read_csv(path, encoding="utf-8")
            if not frame.empty:
                frame["source"] = source
                frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_reasoning_labels() -> pd.DataFrame:
    """
    Read the reasoning-audit label CSV (empty typed frame if it does not exist).

    Deliberately not cached, so a freshly saved verdict shows on the next rerun
    (mirrors ``_load_labels``).
    """
    if not REASONING_LABELS_PATH.exists():
        return pd.DataFrame(
            columns=[
                *REASONING_LABEL_KEY,
                "variant",
                "feature_value",
                "verdict",
                "note",
                "gen_text_sha256",
                "timestamp_utc",
            ]
        )
    return pd.read_csv(REASONING_LABELS_PATH, encoding="utf-8")


def _save_reasoning_label(record: dict) -> None:
    """
    Upsert one reasoning-audit verdict keyed by
    (model_id, item_id, cot_condition, feature).

    Writes only under ``results/parse_audit/`` — never ``data/`` — mirroring the
    parse-audit ``_save_label``.
    """
    labels = _load_reasoning_labels()
    if not labels.empty:
        key_mask = (
            (labels.get("model_id") == record["model_id"])
            & (labels.get("item_id") == record["item_id"])
            & (labels.get("cot_condition") == record["cot_condition"])
            & (labels.get("feature") == record["feature"])
        )
        labels = labels[~key_mask]
    labels = pd.concat([labels, pd.DataFrame([record])], ignore_index=True)
    PARSE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(REASONING_LABELS_PATH, index=False, encoding="utf-8")


def _lexicon_spans(text: str, patterns: tuple) -> list[tuple[int, int]]:
    """Character spans every compiled regex in ``patterns`` matches in ``text``."""
    return sorted({(m.start(), m.end()) for p in patterns for m in p.finditer(text)})


def _highlight_spans_html(
    text: str,
    spans: Sequence[tuple[int, int]],
    *,
    scroll: bool = True,
    color: str = SYS_GREEN,
    text_color: str = "#1a7a37",
) -> str:
    """
    Render ``text`` with the given character spans highlighted.

    The span form is the general one: ``src/16`` lexicon hits arrive here as
    regex match offsets (via :func:`_highlight_lexicon_html`), and taxonomy
    evidence arrives as the ``evidence_start`` / ``evidence_end`` offsets
    ``src/42`` recorded when it verified the quote against the trace. Both
    highlight through this one code path, so a span shown to a reviewer is
    always a real offset into the text and never a re-search that could land
    somewhere else.

    Parameters
    ----------
    text : str
        The text to render. ``None`` is treated as empty.
    spans : sequence of (int, int)
        Half-open character ranges. Need not be sorted; overlapping spans keep
        the first, and out-of-range spans are dropped rather than raising, since
        a stale label should degrade to "not highlighted" rather than break the
        page.
    scroll : bool, keyword-only, default True
        ``False`` drops the box's own scrollbar so the text flows at natural
        height; used when the box lives inside a fixed-height ``st.container``
        that provides the single scroll, avoiding a nested scroll-within-scroll.
    color, text_color : str, keyword-only
        Highlight border/background hue and the marked text colour, so different
        kinds of evidence stay visually distinct.
    """
    text = text or ""
    ordered = sorted({(int(s), int(e)) for s, e in spans if 0 <= s < e <= len(text)})
    pieces: list[str] = []
    cursor = 0
    for start, end in ordered:
        if start < cursor:
            continue
        pieces.append(html.escape(text[cursor:start]))
        css = (
            f"background:{_hex_to_rgba(color, 0.16)};"
            f"border:1px solid {color};color:{text_color}"
        )
        pieces.append(
            f"<mark style='{css};font-weight:600;border-radius:4px;padding:0 3px'>"
            f"{html.escape(text[start:end])}</mark>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    body = "".join(pieces).replace("\n", "<br>")
    scroll_css = "max-height:340px;overflow-y:scroll;" if scroll else ""
    return (
        f"<div style='{scroll_css}padding:14px 16px;"
        f"border:1px solid {HAIRLINE};border-radius:12px;background:{SURFACE};"
        "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        f"font-size:0.82rem;line-height:1.6;white-space:pre-wrap;color:{INK}'>"
        f"{body or '(empty)'}</div>"
    )


def _highlight_lexicon_html(text: str, patterns: tuple, scroll: bool = True) -> str:
    """
    Render ``text`` with every match of a compiled-regex lexicon highlighted.

    Shows the reviewer exactly which spans a ``src/16`` feature regex fired on,
    so they can judge whether the surface hit reflects the cognitive move it
    proxies. An empty ``patterns`` tuple renders the plain (escaped) text.
    Overlapping matches keep the first. Thin wrapper over
    :func:`_highlight_spans_html`.
    """
    text = text or ""
    return _highlight_spans_html(text, _lexicon_spans(text, patterns), scroll=scroll)


def _reasoning_focus_frame(
    features: pd.DataFrame, focus_col: str, predicate: str
) -> pd.DataFrame:
    """Filter feature rows to the occurrences implied by a focus predicate."""
    if predicate == "all" or focus_col not in features.columns:
        return features
    col = features[focus_col]
    numeric = pd.to_numeric(col, errors="coerce")
    truthy = col.astype(str).str.lower().isin(["1", "true"]) | (numeric > 0)
    if predicate == "gt0":
        return features[numeric.fillna(0) > 0]
    if predicate == "truthy":
        return features[truthy]
    if predicate == "falsy":
        return features[~truthy]
    return features


def _attach_reasoning_review_state(
    features: pd.DataFrame, labels: pd.DataFrame, feature: str
) -> pd.DataFrame:
    """
    Add ``review_verdict`` / ``reviewed`` for ``feature``, joined on
    (model_id, item_id, cot_condition).

    A saved verdict only counts when its ``gen_text_sha256`` matches the feature
    row's fingerprint, so a verdict recorded against a since-regenerated
    generation comes back as unreviewed (mirrors ``_attach_review_state`` and
    ``03c``'s skip rule).
    """
    features = features.copy()
    if labels.empty or features.empty:
        features["review_verdict"] = ""
        features["reviewed"] = False
        return features
    sub = labels[labels.get("feature") == feature]
    lookup = {
        (r["model_id"], r["item_id"], r["cot_condition"]): (
            str(r["verdict"]),
            str(r["gen_text_sha256"]) if pd.notna(r.get("gen_text_sha256")) else "",
        )
        for _, r in sub.iterrows()
        if pd.notna(r.get("verdict"))
    }
    row_shas = (
        features["gen_text_sha256"].fillna("").astype(str)
        if "gen_text_sha256" in features.columns
        else pd.Series("", index=features.index)
    )
    verdicts: list[str] = []
    for model_id, item_id, cot, row_sha in zip(
        features["model_id"], features["item_id"], features["cot_condition"], row_shas
    ):
        verdict, label_sha = lookup.get((model_id, item_id, cot), ("", ""))
        if verdict and label_sha and row_sha and label_sha != row_sha:
            verdict = ""
        verdicts.append(verdict)
    features["review_verdict"] = verdicts
    features["reviewed"] = features["review_verdict"].str.len() > 0
    return features


def _render_reasoning_label_widget(row: pd.Series, feature: str, gen_text: str) -> None:
    """Record a human verdict on whether ``feature`` faithfully reflects the
    reasoning, and persist it (fingerprinted for staleness)."""
    model_id, item_id = row["model_id"], row["item_id"]
    cot, variant = row["cot_condition"], row["variant"]
    labels = _load_reasoning_labels()
    prior = labels[
        (labels.get("model_id") == model_id)
        & (labels.get("item_id") == item_id)
        & (labels.get("cot_condition") == cot)
        & (labels.get("feature") == feature)
    ]
    prior_verdict = str(prior.iloc[0]["verdict"]) if not prior.empty else ""
    prior_note = str(prior.iloc[0].get("note", "")) if not prior.empty else ""

    if feature == "overall":
        question = "Do the extracted features faithfully summarise this reasoning?"
    else:
        question = (
            f"Does `{feature}` (= {row.get(feature)}) faithfully reflect the reasoning?"
        )
    st.markdown("**Your verdict**")
    if prior_verdict:
        st.caption(
            f"Saved: **{_REASONING_VERDICT_DISPLAY.get(prior_verdict, prior_verdict)}**"
        )

    key = f"{model_id}_{item_id}_{cot}_{feature}"
    opts = ["—", *REASONING_VERDICTS]
    choice = st.radio(
        question,
        opts,
        index=opts.index(prior_verdict) if prior_verdict in opts else 0,
        format_func=lambda o: _REASONING_VERDICT_DISPLAY.get(o, o),
        horizontal=True,
        key=f"rzn_v_{key}",
    )
    note = st.text_input(
        "Note (optional)",
        value=prior_note if prior_note and prior_note != "nan" else "",
        key=f"rzn_n_{key}",
    )
    if st.button("Save verdict", key=f"rzn_s_{key}"):
        if choice == "—":
            st.warning("Pick a verdict before saving.")
            return
        _save_reasoning_label(
            {
                "model_id": model_id,
                "item_id": item_id,
                "cot_condition": cot,
                "feature": feature,
                "variant": variant,
                "feature_value": "" if feature == "overall" else str(row.get(feature)),
                "verdict": choice,
                "note": note,
                "gen_text_sha256": text_fingerprint(gen_text),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        st.success(f"Saved: {choice} for {item_id} · {feature}.")


def _render_degeneration_metrics(row: pd.Series) -> None:
    """
    Show the raw degeneration primitives behind ``degenerate_repetition`` /
    ``prompt_echo`` / ``empty_or_stub``, so a binary flag is falsifiable in the
    UI: the reviewer sees *why* ``src/16`` fired (near-zero compression, a high
    ``max_line_repeat``, a collapsed ``distinct_line_ratio``) rather than
    trusting the bit. Rendered only when a loop/echo/stub flag is the focus.
    """
    present = [c for c in _DEGENERATION_METRIC_COLS if c in row.index]
    if not present:
        return

    def _fmt(col: str) -> str:
        val = row.get(col)
        if pd.isna(val):
            return "—"
        if col in ("distinct_line_ratio", "compression_ratio"):
            return f"{float(val):.3f}"
        return str(int(float(val)))

    st.markdown("**Degeneration metrics**")
    st.caption(" · ".join(f"`{c}` {_fmt(c)}" for c in present))


def _render_reasoning_item(
    row: pd.Series, feature: str, focus_col: str, stimuli: pd.DataFrame
) -> None:
    """Render one generation as a fixed-height card: a stable header, a
    scrollable problem+features / reasoning viewport, then the verdict widget.

    The viewport is a constant-height ``st.container`` (``_ITEM_VIEWPORT_HEIGHT``)
    so the verdict controls stay put as the reviewer pages between items of
    different premise/option/trace length — the fix for the item 'displacement'.
    """
    model_id, item_id, variant = row["model_id"], row["item_id"], row["variant"]

    gens = _load_generations(model_id)
    gmatch = (
        gens[(gens["item_id"] == item_id) & (gens["variant"] == variant)]
        if not gens.empty and "variant" in gens.columns
        else pd.DataFrame()
    )
    gen_text = (
        str(gmatch.iloc[0].get("generated_text", "") or "") if not gmatch.empty else ""
    )
    stored_sha = str(row.get("gen_text_sha256", "") or "")
    stale = bool(gen_text and stored_sha and text_fingerprint(gen_text) != stored_sha)

    stim = stimuli[stimuli["item_id"] == item_id]
    correct_idx = (
        int(stim.iloc[0]["correct_answer_index"])
        if not stim.empty and pd.notna(stim.iloc[0].get("correct_answer_index"))
        else -1
    )
    n_conc = int(row.get("n_conclusions", 5) or 5)
    trace = _reparse(gen_text, n_conc, row.get("finish_reason"))

    with st.container(border=True):
        st.markdown(
            f"**{_short_model(model_id)}**  ·  `{item_id}`  ·  "
            f"{FAMILY_LABELS.get(row['inference_family'], row['inference_family'])}  ·  "
            f"{row['validity']}"
        )
        # Warnings live inside the fixed viewport so their presence/absence does
        # not shift the header or the verdict controls below the card.
        with st.container(height=_ITEM_VIEWPORT_HEIGHT):
            if not gen_text:
                st.warning("No stored generation text for this (model, item, variant).")
            if stale:
                st.warning(
                    "The current generation differs from the one src/16 scored "
                    "(fingerprint mismatch) — re-run `src/16` before labelling."
                )
            col_ref, col_read = st.columns([1, 1])
            with col_ref:
                if not stim.empty:
                    _render_problem(stim.iloc[0], trace.decision_index, correct_idx)
                st.markdown("**src/16 features**")
                # Coerce every value to str: these columns mix int / bool / str,
                # which would otherwise become one object column Arrow can't
                # serialize.
                feat_df = pd.DataFrame(
                    [
                        (c, str(row.get(c)))
                        for c in _REASONING_FEATURE_COLS
                        if c in row.index
                    ],
                    columns=["feature", "value"],
                )
                st.dataframe(feat_df, hide_index=True, use_container_width=True)
                if focus_col in _DEGENERATION_FOCUS_COLS:
                    _render_degeneration_metrics(row)
            with col_read:
                lexicon = _REASONING_LEXICONS.get(focus_col, ())
                label = (
                    f"Reasoning text — `{focus_col}` matches highlighted"
                    if lexicon
                    else "Reasoning text"
                )
                st.markdown(f"**{label}**")
                st.markdown(
                    _highlight_lexicon_html(gen_text, lexicon, scroll=False),
                    unsafe_allow_html=True,
                )
        _render_reasoning_label_widget(row, feature, gen_text)


def _reasoning_consistency_panel() -> None:
    """Coverage + per-feature verdict tallies — the 'is it consistent?' read-out."""
    labels = _load_reasoning_labels()
    st.markdown("#### Reviewed so far")
    st.metric("Saved reasoning verdicts", len(labels))
    if labels.empty:
        st.caption(
            "No verdicts yet. Save one above — written to "
            "`results/parse_audit/reasoning_audit_labels.csv`."
        )
        return
    st.markdown("**Verdicts per feature**")
    tally = labels.groupby(["feature", "verdict"]).size().unstack(fill_value=0)
    st.dataframe(tally, use_container_width=True)
    st.download_button(
        "Download reasoning-audit labels CSV",
        labels.to_csv(index=False).encode("utf-8"),
        file_name="reasoning_audit_labels.csv",
        mime="text/csv",
        key="dl_rzn_labels",
    )
    st.dataframe(labels, hide_index=True, use_container_width=True)


def _feature_check_view(stimuli: pd.DataFrame) -> None:
    """
    The original feature-level review: is lexicon X faithful on this trace?

    Kept as a sub-view rather than deleted. It answers a narrower question than
    the classification review beside it — whether one ``src/16`` column is a
    keyword-only false positive — and that question still has to be answerable,
    because the class rules are built on those columns.
    """
    features = _load_reasoning_features()
    if features.empty:
        st.info(
            "`data/processed/reasoning_features.csv` not found — run "
            "`python -m src.16_extract_reasoning_features` first."
        )
        return

    # Selection controls live in a collapsed expander so the item card sits just
    # under the header and does not scroll away as the reviewer pages.
    with st.expander("Filters & scope", expanded=False):
        st.caption(
            "Spot-check whether `src/16`'s features faithfully reflect the "
            "model's chain-of-thought. You need not label every row — sample "
            "enough per feature to trust the extractor. Verdicts upsert to "
            "`results/parse_audit/reasoning_audit_labels.csv`."
        )
        col_cot, col_fam = st.columns(2)
        with col_cot:
            cot_opts = sorted(features["cot_condition"].dropna().unique())
            cot_default = "cot" if "cot" in cot_opts else cot_opts[0]
            cot = st.selectbox(
                "CoT condition",
                cot_opts,
                index=cot_opts.index(cot_default),
                format_func=lambda c: COT_LABELS.get(c, c),
                key="rzn_cot",
                help="Reasoning text is meaningful in the CoT slice; no-CoT "
                "generations are typically a bare option letter.",
            )
        with col_fam:
            ifam_opts = sorted(features["inference_family"].dropna().unique())
            sel_ifam = st.multiselect(
                "Inference family",
                ifam_opts,
                default=ifam_opts,
                format_func=lambda f: FAMILY_LABELS.get(f, f),
                key="rzn_ifam",
            )
        focus_label = st.selectbox(
            "Feature focus",
            list(_REASONING_FOCUS_OPTIONS),
            key="rzn_focus",
            help="Restrict to generations where a feature fired (or not) and "
            "judge that feature; 'overall' keeps all rows for a holistic verdict.",
        )
        focus_col, predicate = _REASONING_FOCUS_OPTIONS[focus_label]
        feature = "overall" if focus_col == "overall" else focus_col

        sel_models = _model_subset_picker(
            sorted(features["model_id"].dropna().unique()), "rzn"
        )

    cand = features[
        (features["cot_condition"] == cot)
        & (features["inference_family"].isin(sel_ifam))
        & (features["model_id"].isin(sel_models))
    ]
    cand = _reasoning_focus_frame(cand, focus_col, predicate)
    cand = _attach_reasoning_review_state(cand, _load_reasoning_labels(), feature)
    cand = cand.sort_values(["model_id", "item_id"]).reset_index(drop=True)

    if cand.empty:
        st.info("No generations match the current focus filters.")
        with st.expander("Review progress", expanded=False):
            _reasoning_consistency_panel()
        return

    n = len(cand)
    n_rev = int(cand["reviewed"].sum())
    st.markdown(
        f"**{n}** matching generations  ·  **{n_rev}** reviewed for `{feature}`."
    )

    sig = (cot, tuple(sel_ifam), focus_label, tuple(sel_models))
    if st.session_state.get("rzn_sig") != sig:
        st.session_state["rzn_sig"] = sig
        st.session_state["rzn_cursor"] = 0
    cursor = max(0, min(int(st.session_state.get("rzn_cursor", 0)), n - 1))

    nav_prev, nav_next, nav_unrev, nav_pos = st.columns([1, 1, 1, 2])
    with nav_prev:
        if st.button("◀ Prev", key="rzn_prev", disabled=cursor == 0):
            st.session_state["rzn_cursor"] = cursor - 1
            st.rerun()
    with nav_next:
        if st.button("Next ▶", key="rzn_next", disabled=cursor >= n - 1):
            st.session_state["rzn_cursor"] = cursor + 1
            st.rerun()
    with nav_unrev:
        if st.button("Next unreviewed", key="rzn_next_unrev"):
            below = cand.index[(~cand["reviewed"]) & (cand.index > cursor)]
            if len(below):
                st.session_state["rzn_cursor"] = int(below[0])
                st.rerun()
            else:
                st.toast("No unreviewed items below the cursor.")
    with nav_pos:
        st.caption(f"Item {cursor + 1} / {n}")

    _render_reasoning_item(cand.iloc[cursor], feature, focus_col, stimuli)
    with st.expander("Review progress", expanded=False):
        _reasoning_consistency_panel()


@st.cache_data
def _load_reasoning_classes() -> pd.DataFrame:
    """
    Every tier's ``src/44`` class assignments, concatenated.

    Empty frame when the classifier has not been run, which the view reports
    rather than raising: a missing table is a "run this first", not a bug.
    """
    frames = [
        pd.read_csv(path, encoding="utf-8")
        for path, _ in CLASS_SOURCES.values()
        if path.exists()
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data
def _load_class_validation() -> pd.DataFrame:
    """table47 (per-class precision/recall on each split), or an empty frame."""
    if not CLASS_VALIDATION_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(CLASS_VALIDATION_PATH, encoding="utf-8")


@st.cache_data
def _load_analyst_labels() -> pd.DataFrame:
    """The LLM analyst's verified labels (src/42), the reference to compare to."""
    if not REASONING_TAXONOMY_LABELS.exists():
        return pd.DataFrame()
    return pd.read_csv(
        REASONING_TAXONOMY_LABELS, encoding="utf-8", keep_default_na=False
    )


def _load_class_labels() -> pd.DataFrame:
    """Read the reviewer's class verdicts (empty typed frame if absent)."""
    if not CLASS_LABELS_PATH.exists():
        return pd.DataFrame(
            columns=[
                *CLASS_LABEL_KEY,
                "verdict",
                "correct_class",
                "note",
                "model_id",
                "item_id",
                "cot_condition",
                "timestamp_utc",
            ]
        )
    return pd.read_csv(CLASS_LABELS_PATH, encoding="utf-8", keep_default_na=False)


def _save_class_label(record: dict) -> None:
    """
    Upsert one class verdict, keyed by ``(gen_text_sha256, class)``.

    Writes only under ``results/parse_audit/``, never ``data/`` — the same rule
    the parse-audit and feature-audit writers follow, so a review session can
    never mutate a pipeline output.
    """
    labels = _load_class_labels()
    if not labels.empty:
        stale = (labels["gen_text_sha256"] == record["gen_text_sha256"]) & (
            labels["class"] == record["class"]
        )
        labels = labels[~stale]
    labels = pd.concat([labels, pd.DataFrame([record])], ignore_index=True)
    PARSE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(CLASS_LABELS_PATH, index=False, encoding="utf-8")


def _class_trace_text(tier: str, model_id: str, sha: str) -> str:
    """
    The generation text behind one fingerprint, fetched from the tier's bucket.

    Returns '' when the trace is no longer on disk, which the caller renders as
    a warning rather than a blank card.
    """
    entry = CLASS_SOURCES.get(tier)
    if entry is None:
        return ""
    _, bucket = entry
    gens = _taxonomy_dedupe(
        _jsonl_to_df(_taxonomy_gen_path(bucket / _model_slug(model_id)))
    )
    if gens.empty or "generated_text" not in gens.columns:
        return ""
    texts = gens["generated_text"].fillna("")
    match = texts[texts.map(text_fingerprint) == sha]
    return str(match.iloc[0]) if not match.empty else ""


def _class_rule_spans(
    class_name: str, text: str, features: pd.Series | None
) -> list[tuple[int, int]]:
    """
    Every span the class's rule matched, recomputed with src/44's own predicate.

    The stored ``trigger_start`` / ``trigger_end`` is only the first hit; a
    reviewer judging whether a class is really present needs to see all of them.
    Recomputing through the imported rule is what guarantees the highlight and
    the assignment cannot disagree.
    """
    rule = _CLASS_RULES.get(class_name)
    if rule is None or not text:
        return []
    return sorted(set(rule.spans(text, features)))


def _analyst_label_for(analyst: pd.DataFrame, sha: str) -> pd.DataFrame:
    """The analyst's rows for one fingerprint (empty frame when unlabelled)."""
    if analyst.empty:
        return pd.DataFrame()
    return analyst[analyst["gen_text_sha256"] == sha]


def _render_class_verdict_widget(row: pd.Series, n_traces: int, prefix: str) -> None:
    """
    Verdict controls for one (trace, class), with the existing value pre-filled.

    ``prefix`` namespaces the widget keys. Both review queues render on every
    rerun (they are sibling ``st.tabs``, and Streamlit executes every tab body),
    so an unprefixed key collides the moment the same trace appears in both.
    """
    sha, class_name = str(row["gen_text_sha256"]), str(row["class"])
    labels = _load_class_labels()
    current = pd.DataFrame()
    if not labels.empty:
        current = labels[
            (labels["gen_text_sha256"] == sha) & (labels["class"] == class_name)
        ]
    existing = current.iloc[0].to_dict() if not current.empty else {}

    options = ["—", *CLASS_VERDICTS]
    prior = str(existing.get("verdict", "—")) or "—"
    col_verdict, col_class, col_note = st.columns([2, 1.4, 2])
    with col_verdict:
        verdict = st.selectbox(
            f"Verdict — `{class_name}`",
            options,
            index=options.index(prior) if prior in options else 0,
            format_func=lambda v: _CLASS_VERDICT_DISPLAY.get(v, v),
            key=f"{prefix}_verdict_{sha}_{class_name}",
        )
    with col_class:
        correct_class = st.selectbox(
            "If wrong, which class?",
            ["—", *sorted(_CLASS_RULES), "none of them"],
            index=0,
            key=f"{prefix}_correct_{sha}_{class_name}",
            help="Only read when the verdict is 'wrong'; recorded so a "
            "systematic confusion between two classes becomes countable.",
        )
    with col_note:
        note = st.text_input(
            "Note",
            value=str(existing.get("note", "")),
            key=f"{prefix}_note_{sha}_{class_name}",
        )
    if st.button("Save verdict", key=f"{prefix}_save_{sha}_{class_name}"):
        if verdict == "—":
            st.warning("Pick a verdict before saving.")
            return
        _save_class_label(
            {
                "gen_text_sha256": sha,
                "class": class_name,
                "verdict": verdict,
                "correct_class": "" if correct_class == "—" else correct_class,
                "note": note,
                "model_id": row.get("model_id", ""),
                "item_id": row.get("item_id", ""),
                "cot_condition": row.get("cot_condition", ""),
                "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
            }
        )
        st.success(f"Saved — this verdict covers {n_traces} trace(s) with this text.")
        st.rerun()


def _render_class_trace(
    trace_rows: pd.DataFrame,
    text: str,
    features: pd.Series | None,
    analyst: pd.DataFrame,
    stimuli: pd.DataFrame,
    prefix: str,
) -> None:
    """One trace: what the rules assigned, why, and what the analyst said."""
    lead = trace_rows.iloc[0]
    sha = str(lead["gen_text_sha256"])
    same_text = int(lead.get("n_traces_sharing_text", 1))

    header = (
        f"**{_short_model(str(lead['model_id']))}**  ·  `{lead['item_id']}`  ·  "
        f"{COT_LABELS.get(str(lead['cot_condition']), lead['cot_condition'])}"
    )
    if "replicate" in lead.index and pd.notna(lead["replicate"]):
        header += f"  ·  replicate {int(lead['replicate'])}"
    if int(lead.get("is_provider_summary", 0)):
        header += "  ·  ⚠ provider-written summary, not the model's own trace"
    st.markdown(header)
    if same_text > 1:
        st.caption(
            f"{same_text} traces share this exact text, so one verdict settles "
            "all of them. The rules are deterministic functions of the text."
        )
    if not text:
        st.warning("The generation behind this fingerprint is no longer on disk.")

    assigned = list(trace_rows["class"])
    analyst_rows = _analyst_label_for(analyst, sha)
    analyst_classes = (
        sorted(set(analyst_rows["class"])) if not analyst_rows.empty else []
    )

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        stim = stimuli[stimuli["item_id"] == lead["item_id"]]
        if not stim.empty:
            correct_idx = (
                int(stim.iloc[0]["correct_answer_index"])
                if pd.notna(stim.iloc[0].get("correct_answer_index"))
                else -1
            )
            _render_problem(stim.iloc[0], None, correct_idx)
        st.markdown("**Rules assigned**")
        assigned_columns = [
            "class",
            "class_group",
            "is_primary",
            "rule_id",
            "n_triggers",
        ]
        st.dataframe(
            trace_rows[[c for c in assigned_columns if c in trace_rows.columns]],
            hide_index=True,
            use_container_width=True,
        )
        st.markdown("**LLM analyst said**")
        if analyst_classes:
            missed = [c for c in analyst_classes if c not in assigned]
            spurious = [c for c in assigned if c not in analyst_classes]
            st.caption(", ".join(f"`{c}`" for c in analyst_classes))
            if missed:
                st.caption(f"Rules missed: {', '.join(f'`{c}`' for c in missed)}")
            if spurious:
                st.caption(
                    "Rules added: "
                    + ", ".join(f"`{c}`" for c in spurious)
                    + " (may be a real behaviour the analyst did not record)"
                )
        else:
            st.caption("Not in the analyst's 403-trace sample.")
        if features is not None:
            _render_degeneration_metrics(features)

    with col_right:
        focus = st.selectbox(
            "Highlight the trigger for",
            assigned,
            key=f"{prefix}_focus_{sha}",
            help="The character spans src/44's rule matched, recomputed with "
            "the same predicate that made the assignment.",
        )
        spans = _class_rule_spans(focus, text, features)
        st.caption(
            f"`{_CLASS_RULES[focus].rule_id}` — {_CLASS_RULES[focus].describe}"
            f"  ·  {len(spans)} span(s)"
            + (
                "  ·  no span: the evidence is the whole (short) trace"
                if not spans
                else ""
            )
        )
        with st.container(height=_ITEM_VIEWPORT_HEIGHT):
            st.markdown(
                _highlight_spans_html(text, spans, scroll=False),
                unsafe_allow_html=True,
            )

    _render_class_verdict_widget(
        trace_rows[trace_rows["class"] == focus].iloc[0], same_text, prefix
    )


def _class_review_queue(
    classes: pd.DataFrame, analyst: pd.DataFrame, mode: str
) -> pd.DataFrame:
    """
    The traces to review, one row per (trace, class), ordered by the chosen mode.

    ``disagreements`` is the mode that earns its time: the traces where the rules
    and the analyst differ are where either the rule or the reference is wrong,
    and both outcomes are findings.
    """
    if classes.empty:
        return classes
    if mode == "all traces":
        return classes
    if analyst.empty:
        return classes.iloc[0:0]
    analyst_pairs = set(zip(analyst["gen_text_sha256"], analyst["class"]))
    labelled = set(analyst["gen_text_sha256"])
    in_sample = classes[classes["gen_text_sha256"].isin(labelled)]
    if mode == "analyst-labelled only":
        return in_sample
    pairs = list(zip(in_sample["gen_text_sha256"], in_sample["class"]))
    return in_sample[[pair not in analyst_pairs for pair in pairs]]


def _class_coverage_panel(classes: pd.DataFrame) -> None:
    """Per-class held-out scores, review progress, and the extrapolation gap."""
    validation = _load_class_validation()
    st.markdown("#### Rule quality on the held-out third")
    if validation.empty:
        st.info(
            "`table47_class_rule_validation.csv` not found — run "
            "`python -m src.44_classify_reasoning_patterns` first."
        )
    else:
        held = validation[validation["split"] == "heldout"]
        columns = [
            "class",
            "n_reference_traces",
            "precision",
            "recall",
            "f1",
            "low_confidence",
            "asserted_by_rules",
        ]
        # `level` is dropped from each view rather than shown as a column: the
        # two levels must not be read as one ranked list, since a group's score
        # is not comparable to its own members'.
        st.dataframe(
            held.loc[held["level"] == "group", columns],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "The three **super-classes** above are the reporting level. Every "
            "class flagged `low_confidence` below sits inside `geometric_work`, "
            "and the group scores higher than any of them: the rules and the "
            "analysts agree that geometric work is happening and disagree about "
            "which kind. Note `geometric_work` fires on 95 to 98 percent of "
            "traces, so it is a denominator to contrast against, not a headline."
        )
        st.dataframe(
            held.loc[held["level"] == "class", columns],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Precision here is a **lower bound**: the analyst reference records "
            "what a reader chose to note (1.5 classes per trace), not every "
            "behaviour a trace shows, so a rule 'false positive' may be a real "
            "behaviour the reference omits. Separating those two is what this "
            "tab is for. `low_confidence` marks held-out F1 below "
            f"{_CLASSIFY.LOW_CONFIDENCE_F1}, fixed before any rule was written."
        )

    st.markdown("#### Review progress")
    labels = _load_class_labels()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Class verdicts saved", len(labels))
    if not classes.empty:
        col_b.metric("Traces classified", int(classes["gen_text_sha256"].nunique()))
    if not labels.empty:
        col_c.metric("Distinct classes reviewed", int(labels["class"].nunique()))
        st.dataframe(
            labels.groupby(["class", "verdict"]).size().rename("n").reset_index(),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("#### The extrapolation gap")
    st.caption(
        "Every one of the 403 analyst-labelled traces is **frontier**. The rules "
        "were induced there and are applied to the open-weights tier, which "
        "differs in kind (prompt echo, degeneration loops, spontaneous <think> "
        "drift). Held-out precision and recall describe the frontier tier only; "
        "reviewing open-weights traces below is what closes that gap."
    )
    if not labels.empty and not classes.empty:
        tier_of = dict(zip(classes["gen_text_sha256"], classes["tier"]))
        reviewed_tiers = pd.Series(
            [tier_of.get(sha, "unknown") for sha in labels["gen_text_sha256"]]
        )
        st.dataframe(
            reviewed_tiers.value_counts().rename("verdicts").reset_index(names="tier"),
            hide_index=True,
            use_container_width=True,
        )


def _classification_review_view(stimuli: pd.DataFrame, mode: str, prefix: str) -> None:
    """Page through the review queue one (trace, class) at a time."""
    classes = _load_reasoning_classes()
    if classes.empty:
        st.info(
            "No class assignments found — run "
            "`python -m src.44_classify_reasoning_patterns` first."
        )
        return
    analyst = _load_analyst_labels()

    with st.expander("Filters & scope", expanded=False):
        tiers = st.multiselect(
            "Tier",
            sorted(classes["tier"].dropna().unique()),
            default=sorted(classes["tier"].dropna().unique()),
            key=f"{prefix}_tiers",
        )
        class_filter = st.multiselect(
            "Class",
            sorted(classes["class"].dropna().unique()),
            default=[],
            key=f"{prefix}_classes",
            help="Empty means every class.",
        )
        primary_only = st.checkbox(
            "Primary assignment only", value=False, key=f"{prefix}_primary"
        )

    queue = _class_review_queue(classes, analyst, mode)
    queue = queue[queue["tier"].isin(tiers)]
    if class_filter:
        queue = queue[queue["class"].isin(class_filter)]
    if primary_only:
        queue = queue[queue["is_primary"].astype(str).str.lower().isin(("true", "1"))]
    if queue.empty:
        st.info("Nothing matches the current queue and filters.")
        return

    # One card per trace, not per (trace, class): the reviewer reads the trace
    # once and judges each class the rules put on it.
    traces = queue.drop_duplicates("gen_text_sha256").reset_index(drop=True)
    n = len(traces)
    st.markdown(
        f"**{n}** trace(s) in the *{mode}* queue  ·  "
        f"**{len(queue)}** (trace, class) assignment(s)."
    )

    signature = (mode, tuple(tiers), tuple(class_filter), primary_only)
    if st.session_state.get(f"{prefix}_sig") != signature:
        st.session_state[f"{prefix}_sig"] = signature
        st.session_state[f"{prefix}_cursor"] = 0
    cursor = max(0, min(int(st.session_state.get(f"{prefix}_cursor", 0)), n - 1))

    nav_prev, nav_next, nav_pos = st.columns([1, 1, 3])
    with nav_prev:
        if st.button("◀ Prev", key=f"{prefix}_prev", disabled=cursor == 0):
            st.session_state[f"{prefix}_cursor"] = cursor - 1
            st.rerun()
    with nav_next:
        if st.button("Next ▶", key=f"{prefix}_next", disabled=cursor >= n - 1):
            st.session_state[f"{prefix}_cursor"] = cursor + 1
            st.rerun()
    with nav_pos:
        st.caption(f"Trace {cursor + 1} / {n}")

    sha = str(traces.iloc[cursor]["gen_text_sha256"])
    trace_rows = classes[classes["gen_text_sha256"] == sha].copy()
    trace_rows["n_traces_sharing_text"] = len(
        trace_rows.drop_duplicates(
            ["model_id", "item_id", "cot_condition", "replicate"]
        )
    )
    lead = trace_rows.iloc[0]
    text = _class_trace_text(str(lead["tier"]), str(lead["model_id"]), sha)
    features = _reasoning_feature_row(sha)
    _render_class_trace(trace_rows, text, features, analyst, stimuli, prefix)


def _reasoning_feature_row(sha: str) -> pd.Series | None:
    """The src/16 feature row behind one fingerprint, or None when absent."""
    features = _load_reasoning_features()
    if features.empty or "gen_text_sha256" not in features.columns:
        return None
    match = features[features["gen_text_sha256"] == sha]
    return match.iloc[0] if not match.empty else None


def _tab_reasoning_audit(stimuli: pd.DataFrame) -> None:
    """
    Reasoning Audit: is the deterministic classification of this trace right?

    Four views. The first three are about ``src/44``'s class assignments, which
    is what the taxonomy now rests on; the last is the original feature-level
    check, kept because the class rules are built on those feature columns.
    """
    st.subheader("Reasoning Audit — validate the reasoning classification")
    view_review, view_disagree, view_coverage, view_features = st.tabs(
        [
            "Classification review",
            "Disagreements",
            "Coverage & rule quality",
            "Feature check (src/16)",
        ]
    )
    with view_review:
        st.caption(
            "One trace at a time: what `src/44` assigned, the exact span that "
            "triggered each rule, and the LLM analyst's label where the trace is "
            "one of the 403 it read. Verdicts upsert to "
            "`results/parse_audit/reasoning_class_labels.csv`."
        )
        queue_mode = st.radio(
            "Queue",
            ["all traces", "analyst-labelled only"],
            horizontal=True,
            key="cls_mode_review",
        )
        _classification_review_view(stimuli, queue_mode, "clsrev")
    with view_disagree:
        st.caption(
            "Assignments the rules made that the analyst did not record for the "
            "same trace. Either the rule is wrong or the reference is incomplete, "
            "and both answers are worth having — this is where review time pays."
        )
        _classification_review_view(stimuli, "disagreements", "clsdis")
    with view_coverage:
        _class_coverage_panel(_load_reasoning_classes())
    with view_features:
        st.caption(
            "The original check: is one `src/16` lexicon faithful on this trace, "
            "or a keyword-only false positive? Verdicts upsert to "
            "`results/parse_audit/reasoning_audit_labels.csv`."
        )
        _feature_check_view(stimuli)


# ─── Tab: Reasoning Taxonomy (model-agnostic trace inspection) ────────────────
#
# The Reasoning Audit above can only show a generation that ``src/16`` scored,
# which means a CoT-style trace from one of two buckets. This tab drops that
# restriction: it reads generations straight from any raw bucket, for every
# variant including plain ``full``, so a bare 6-word commitment with no visible
# reasoning is inspectable on the same footing as a 20,000-word think trace.
# "Committed with no visible reasoning" is a category, and a view that cannot
# display it cannot record it.
#
# Two label layers sit side by side, never merged:
#   - the AGENT layer, ``data/processed/reasoning_taxonomy_labels.csv`` from
#     ``src/42``: read-only here, every row already past the evidence gate, and
#     highlighted using the character offsets ``src/42`` recorded rather than by
#     re-searching for the quote;
#   - the HUMAN layer, ``results/parse_audit/reasoning_taxonomy_labels.csv``:
#     this tab's only write, an upsert keyed
#     (model_id, item_id, cot_condition, class) and fingerprinted by
#     ``gen_text_sha256`` per the ``03c`` staleness rule.
# Personal-only, like the Reasoning Audit.

TAXONOMY_LABELS_PATH = PARSE_AUDIT_DIR / "reasoning_taxonomy_labels.csv"
TAXONOMY_LABEL_KEY = ["model_id", "item_id", "cot_condition", "class"]
TAXONOMY_VERDICTS = ["present", "absent", "partial", "miscoded"]
_TAXONOMY_VERDICT_DISPLAY: dict[str, str] = {
    "—": "—",
    "present": "Present (the class is really there)",
    "absent": "Absent (the label does not fit)",
    "partial": "Partial / secondary at most",
    "miscoded": "Miscoded (a different class fits better)",
}

# Buckets this tab can read, label -> raw directory. A superset of ``SOURCES``:
# native-effort and the vision tiers are here because the taxonomy is about
# *any* response, while ``SOURCES`` is the Phase-1 responses registry and must
# not gain entries that ``_load_responses`` would then concatenate into the
# text frame. Missing directories are skipped at render time, not asserted.
TAXONOMY_SOURCES: dict[str, Path] = {
    "raw-frontier (hosted, no_cot/cot/think)": RESULTS_RAW_FRONTIER,
    "raw-frontier-native-effort (provider summaries)": (
        RESULTS_RAW_FRONTIER_NATIVE_EFFORT
    ),
    "raw-tok1024 (local canonical)": RESULTS_RAW_CANONICAL,
    "raw (local, 256-token)": RESULTS / "raw",
    "raw-frontier-visual (Exp 4 hosted)": RESULTS / "raw-frontier-visual",
}

# variant -> condition, mirroring src/16's VARIANT_TO_COT. An unregistered
# variant renders under its own raw name rather than being dropped, because in
# this tab an unknown variant is something to look at, not something to hide.
_TAXONOMY_VARIANT_TO_COT: dict[str, str] = {
    "full": "no_cot",
    "full_cot": "cot",
    "full_think": "think",
    "full_native_effort": "native_effort",
}

# The evidence gate, imported rather than reimplemented, so a quote a human
# pastes here is checked by exactly the code that checked the agents'.
_TAXONOMY_CONSOLIDATE = _load_pipeline_module(
    "42_consolidate_reasoning_taxonomy", "consolidate_reasoning_taxonomy"
)
_locate_quote = _TAXONOMY_CONSOLIDATE.locate_quote


@st.cache_data
def _taxonomy_verified_labels() -> pd.DataFrame:
    """
    The agent labels that passed the ``src/42`` evidence gate (read-only).

    Empty frame when the taxonomy pass has not been consolidated yet, which is
    the normal state before the analysts have run.
    """
    if not REASONING_TAXONOMY_LABELS.exists():
        return pd.DataFrame()
    return pd.read_csv(REASONING_TAXONOMY_LABELS, encoding="utf-8")


def _taxonomy_dedupe(gens: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (item_id, variant, **replicate**), via ``src.utils``.

    Deliberately not this module's ``_dedupe_generations``, which keys on
    (item_id, variant) alone and therefore keeps a single arbitrary draw per
    cell. See the import comment at the top of the file.
    """
    if gens.empty or "item_id" not in gens.columns:
        return gens
    gens = gens.copy()
    if "variant" not in gens.columns:
        gens["variant"] = "full"
    gens["variant"] = gens["variant"].fillna("full")
    return _dedupe_generations_by_replicate(gens)


def _taxonomy_gen_path(model_dir: Path) -> Path:
    """
    The generations file for one model directory, text or vision layout.

    Phase-1 text runs write ``<model>/generations.jsonl``; Exp-4 vision runs
    write ``<model>/exp4_visual/generations.jsonl``. Resolving both here is what
    makes the vision buckets genuinely reachable from this tab rather than
    silently empty. Falls back to the text path so a missing file surfaces as
    "no generations" at the usual place.
    """
    vision = model_dir / "exp4_visual" / "generations.jsonl"
    return vision if vision.exists() else model_dir / "generations.jsonl"


@st.cache_data
def _taxonomy_trace_index(source_label: str) -> pd.DataFrame:
    """
    One row per generation draw in a bucket: provenance only, no text.

    Keeping the text out of the index is what lets the picker stay responsive on
    a bucket holding hundreds of multi-thousand-word think traces; the text is
    fetched for the single selected draw by :func:`_taxonomy_trace_text`.
    """
    directory = TAXONOMY_SOURCES.get(source_label)
    if directory is None or not directory.exists():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for model_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        gens = _taxonomy_dedupe(_jsonl_to_df(_taxonomy_gen_path(model_dir)))
        if gens.empty:
            continue
        gens = gens.copy()
        gens["model_id"] = gens.get("model_id", model_dir.name)
        gens["model_id"] = gens["model_id"].fillna(model_dir.name)
        text = gens.get("generated_text", pd.Series("", index=gens.index)).fillna("")
        gens["word_len"] = text.str.split().str.len().fillna(0).astype(int)
        gens["gen_text_sha256"] = text.map(text_fingerprint)
        gens["cot_condition"] = (
            gens["variant"].map(_TAXONOMY_VARIANT_TO_COT).fillna(gens["variant"])
        )
        keep = [
            "model_id",
            "item_id",
            "variant",
            "cot_condition",
            "replicate",
            "finish_reason",
            "word_len",
            "gen_text_sha256",
        ]
        frames.append(gens[[c for c in keep if c in gens.columns]])
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _taxonomy_trace_text(source_label: str, model_id: str, sha: str) -> str:
    """The generation text behind one fingerprint, or '' if it is no longer there."""
    directory = TAXONOMY_SOURCES.get(source_label)
    if directory is None:
        return ""
    gens = _taxonomy_dedupe(
        _jsonl_to_df(_taxonomy_gen_path(directory / _model_slug(model_id)))
    )
    if gens.empty or "generated_text" not in gens.columns:
        return ""
    texts = gens["generated_text"].fillna("")
    match = texts[texts.map(text_fingerprint) == sha]
    return str(match.iloc[0]) if not match.empty else ""


def _load_taxonomy_labels() -> pd.DataFrame:
    """Read the human taxonomy labels (empty typed frame if absent, uncached)."""
    if not TAXONOMY_LABELS_PATH.exists():
        return pd.DataFrame(
            columns=[
                *TAXONOMY_LABEL_KEY,
                "variant",
                "verdict",
                "evidence_quote",
                "evidence_start",
                "evidence_end",
                "note",
                "gen_text_sha256",
                "timestamp_utc",
            ]
        )
    return pd.read_csv(TAXONOMY_LABELS_PATH, encoding="utf-8")


def _save_taxonomy_label(record: dict) -> None:
    """Upsert one human taxonomy verdict; writes only under results/parse_audit/."""
    labels = _load_taxonomy_labels()
    if not labels.empty:
        key_mask = pd.Series(True, index=labels.index)
        for key in TAXONOMY_LABEL_KEY:
            key_mask &= labels.get(key) == record[key]
        labels = labels[~key_mask]
    labels = pd.concat([labels, pd.DataFrame([record])], ignore_index=True)
    PARSE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(TAXONOMY_LABELS_PATH, index=False, encoding="utf-8")


def _taxonomy_vocabulary(verified: pd.DataFrame, human: pd.DataFrame) -> list[str]:
    """Class names seen in either label layer, so the picker follows the data."""
    names: set[str] = set()
    for frame in (verified, human):
        if not frame.empty and "class" in frame.columns:
            names |= {str(c) for c in frame["class"].dropna().unique()}
    return sorted(names)


def _render_taxonomy_evidence(rows: pd.DataFrame, text: str) -> None:
    """Show the agent labels for one trace, with their verified spans marked."""
    if rows.empty:
        st.caption(
            "No agent labels for this trace. It is outside the `src/41` worklist, "
            "or the analysts have not covered it yet."
        )
        st.markdown(
            _highlight_spans_html(text, [], scroll=False), unsafe_allow_html=True
        )
        return
    primary = rows[rows["is_primary"].astype(str).str.lower() == "true"]
    st.markdown(
        "**Agent labels** — primary: "
        + (f"`{primary['class'].iloc[0]}`" if not primary.empty else "_none_")
    )
    st.dataframe(
        rows[
            [
                c
                for c in (
                    "class",
                    "subclass",
                    "is_primary",
                    "confidence",
                    "analyst",
                    "match_mode",
                    "evidence_quote",
                )
                if c in rows.columns
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )
    spans = [
        (int(s), int(e))
        for s, e in zip(rows.get("evidence_start", []), rows.get("evidence_end", []))
        if pd.notna(s) and pd.notna(e)
    ]
    soft = (rows.get("match_mode") == "whitespace_normalized").sum()
    if soft:
        st.caption(
            f"{int(soft)} of {len(rows)} excerpts matched only after collapsing "
            "whitespace; their spans are approximate at the edges."
        )
    st.markdown(
        _highlight_spans_html(
            text, spans, scroll=False, color=SYS_PURPLE, text_color="#3b39a8"
        ),
        unsafe_allow_html=True,
    )


def _render_taxonomy_label_widget(
    row: pd.Series, text: str, vocabulary: list[str]
) -> None:
    """
    Record a human verdict on one class for one trace.

    A pasted excerpt is run through ``src/42.locate_quote`` before saving, so the
    human layer is held to the same standard as the agent layer: a quote that is
    not in the trace is refused here rather than discovered at consolidation.
    """
    key = f"{row['model_id']}|{row['item_id']}|{row['cot_condition']}"
    col_class, col_verdict = st.columns([1, 1])
    with col_class:
        options = [*vocabulary, "(new class…)"] if vocabulary else ["(new class…)"]
        picked = st.selectbox("Class", options, key=f"tax_c_{key}")
        class_name = picked
        if picked == "(new class…)":
            class_name = st.text_input(
                "New class name", key=f"tax_nc_{key}", placeholder="lower_snake_case"
            ).strip()
    with col_verdict:
        choice = st.selectbox(
            "Verdict",
            ["—", *TAXONOMY_VERDICTS],
            format_func=lambda v: _TAXONOMY_VERDICT_DISPLAY.get(v, v),
            key=f"tax_v_{key}",
        )
    quote = st.text_input(
        "Evidence excerpt (verbatim from the trace, optional)", key=f"tax_q_{key}"
    )
    note = st.text_input("Note (optional)", key=f"tax_n_{key}")

    if not st.button("Save taxonomy verdict", key=f"tax_s_{key}"):
        return
    if choice == "—" or not class_name:
        st.warning("Pick a class and a verdict before saving.")
        return
    start, end = "", ""
    if quote.strip():
        located = _locate_quote(quote, text)
        if located is None:
            st.error(
                "That excerpt is not in this trace. Copy it verbatim, or leave the "
                "field empty — the same rule src/42 applies to the agents."
            )
            return
        start, end, mode = located
        if mode != "exact":
            st.info("Matched after collapsing whitespace; recorded as such.")
    _save_taxonomy_label(
        {
            "model_id": row["model_id"],
            "item_id": row["item_id"],
            "cot_condition": row["cot_condition"],
            "class": class_name,
            "variant": row["variant"],
            "verdict": choice,
            "evidence_quote": quote,
            "evidence_start": start,
            "evidence_end": end,
            "note": note,
            "gen_text_sha256": row["gen_text_sha256"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    st.success(f"Saved: {choice} for {row['item_id']} · {class_name}.")


def _tab_reasoning_taxonomy(stimuli: pd.DataFrame) -> None:
    st.subheader("Reasoning Taxonomy — inspect and label any response")
    with st.expander("What this is", expanded=False):
        st.caption(
            "Model-agnostic trace inspection: any bucket, any variant, including "
            "`full` (no-CoT) responses that carry no visible reasoning at all. "
            "Purple highlights are agent evidence excerpts, shown at the exact "
            "character offsets `src/42` verified them at — not re-searched. Your "
            "verdicts upsert to `results/parse_audit/reasoning_taxonomy_labels.csv` "
            "and never touch the agent layer."
        )
    available = [s for s, d in TAXONOMY_SOURCES.items() if d.exists()]
    if not available:
        st.info("No raw buckets found under `results/`.")
        return

    source_label = st.selectbox("Bucket", available, key="tax_src")
    index = _taxonomy_trace_index(source_label)
    if index.empty:
        st.info(f"No generations under `{TAXONOMY_SOURCES[source_label]}`.")
        return

    col_m, col_c, col_i = st.columns([1.4, 1, 1])
    with col_m:
        models = sorted(index["model_id"].dropna().unique())
        model_id = st.selectbox("Model", models, format_func=_short_model, key="tax_m")
    scoped = index[index["model_id"] == model_id]
    with col_c:
        conditions = sorted(scoped["cot_condition"].dropna().unique())
        condition = st.selectbox(
            "Condition",
            conditions,
            format_func=lambda c: COT_LABELS.get(c, c),
            key="tax_cot",
        )
    scoped = scoped[scoped["cot_condition"] == condition].sort_values(
        ["item_id", "replicate"] if "replicate" in scoped.columns else ["item_id"]
    )
    with col_i:

        def _draw_label(i: int) -> str:
            row = scoped.iloc[i]
            rep = f" · rep {int(row['replicate'])}" if "replicate" in row.index else ""
            return f"{row['item_id']}{rep} · {int(row['word_len'])}w"

        position = st.selectbox(
            "Draw",
            range(len(scoped)),
            format_func=_draw_label,
            key="tax_draw",
        )
    row = scoped.iloc[position]

    text = _taxonomy_trace_text(source_label, model_id, row["gen_text_sha256"])
    verified = _taxonomy_verified_labels()
    trace_labels = (
        verified[verified["gen_text_sha256"] == row["gen_text_sha256"]]
        if not verified.empty and "gen_text_sha256" in verified.columns
        else pd.DataFrame()
    )

    with st.container(border=True):
        st.markdown(
            f"**{_short_model(model_id)}**  ·  `{row['item_id']}`  ·  "
            f"`{row['variant']}`  ·  {int(row['word_len'])} words  ·  "
            f"finish `{row.get('finish_reason', '—')}`"
        )
        if int(row["word_len"]) == 0:
            st.warning("Empty generation — the model produced no text at all.")
        elif int(row["word_len"]) < 15:
            st.info(
                "Very short response: there may be no reasoning to read, only a "
                "commitment. That is itself a category."
            )
        with st.container(height=_ITEM_VIEWPORT_HEIGHT):
            col_ref, col_read = st.columns([1, 1])
            with col_ref:
                stim = stimuli[stimuli["item_id"] == row["item_id"]]
                if not stim.empty:
                    correct_idx = int(stim.iloc[0]["correct_answer_index"])
                    n_conc = int(stim.iloc[0]["n_conclusions"])
                    trace = _reparse(text, n_conc, row.get("finish_reason"))
                    _render_problem(stim.iloc[0], trace.decision_index, correct_idx)
                else:
                    st.caption(f"`{row['item_id']}` is not in the stimulus table.")
            with col_read:
                _render_taxonomy_evidence(trace_labels, text)

        _render_taxonomy_label_widget(
            row, text, _taxonomy_vocabulary(verified, _load_taxonomy_labels())
        )

    with st.expander("Saved taxonomy verdicts", expanded=False):
        human = _load_taxonomy_labels()
        st.metric("Saved human verdicts", len(human))
        if not human.empty:
            st.dataframe(human, hide_index=True, use_container_width=True)
            st.download_button(
                "Download taxonomy labels CSV",
                human.to_csv(index=False).encode("utf-8"),
                file_name="reasoning_taxonomy_labels.csv",
                mime="text/csv",
                key="dl_tax_labels",
            )


# ─── Tab: Results Explorer (re-slice results by model subset) ─────────────────
#
# Recomputes the cheap, inherently per-model Phase-1 tables on a chosen model
# subset by calling the *same* pipeline compute functions (06/07/08/10 + 20) on
# a filtered dataframe — never a re-implementation. Personal-only; touches no
# on-disk canonical table. Heavy pooled fits (GLM, cross-family, locking
# contrast, reasoning models) are deferred (see plan).


def _explorer_canonical_responses(panel_source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """
    Phase-1 responses for one panel bucket, never pooled across panels.

    Defaults to the canonical local bucket (``raw-tok1024``), the set nb04/nb05
    were computed on. Passing ``FRONTIER_SOURCE`` selects the hosted tier instead;
    the two are kept strictly separate (different scoring regimes, no published
    sizes), so the caller always works within a single panel.
    """
    resp = _load_responses()
    if "source" in resp.columns:
        resp = resp[resp["source"] == panel_source]
    return resp


def _explorer_alignment_chain(
    resp: pd.DataFrame, human_rates: pd.DataFrame, stimuli: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """
    The nb05 competence↔human-likeness chain, all correlation / RMSE (cheap).

    ``compute_exp2_overview`` (competence + per-model gaps) and ``compute_alignment``
    (the three alignment senses) feed ``build_model_table``; then the panel
    dissociation of competence against each sense, plus the pre-registered
    deconfounded (disjoint-item) split. Empty frames when the subset lacks the
    human join so the caller can skip cleanly.
    """
    empty = pd.DataFrame()
    out = {
        k: empty
        for k in (
            "alignment",
            "model_table",
            "dissociation",
            "dissociation_deconfounded",
        )
    }
    if resp.empty or human_rates.empty:
        return out
    alignment = compute_alignment(resp, human_rates)
    out["alignment"] = alignment
    exp2 = compute_exp2_overview(resp, stimuli, cot_condition="no_cot")
    if not alignment.empty and not exp2.empty:
        model_table = build_model_table(exp2, alignment)
        out["model_table"] = model_table
        if not model_table.empty:
            out["dissociation"] = compute_dissociation(model_table)
    deconfound = compute_locking_deconfound(resp, human_rates)
    if not deconfound.empty:
        out["dissociation_deconfounded"] = compute_deconfounded_dissociation(deconfound)
    return out


@st.cache_data
def _explorer_recompute(
    keep_models: tuple[str, ...], panel_source: str = DEFAULT_SOURCE
) -> dict[str, pd.DataFrame]:
    """
    Recompute the cheap per-model tables on the chosen model subset.

    Cached on the frozen ``keep_models`` tuple and the ``panel_source`` (so the
    local and frontier panels never share a cache entry). Selecting every model
    reproduces the panel's canonical tables, since these are the same compute
    functions the numbered scripts run. Includes the nb05 competence/alignment
    chain (:func:`_explorer_alignment_chain`), which is correlation-only and
    re-slices just as cheaply.
    """
    resp = _explorer_canonical_responses(panel_source)
    resp = resp[resp["model_id"].isin(keep_models)].copy()
    human_rates = _load_human_per_item()
    stimuli = _load_stimuli()
    empty = pd.DataFrame()
    keys = (
        "locking_bias",
        "cot_effect",
        "regime_agreement",
        "human_corr",
        "accuracy",
        "choice",
        "alignment",
        "model_table",
        "dissociation",
        "dissociation_deconfounded",
    )
    if resp.empty:
        return {k: empty for k in keys}
    tables = {
        "locking_bias": compute_bias_metrics(resp),
        "cot_effect": compute_cot_effect(resp),
        "regime_agreement": compute_agreement(resp),
        "human_corr": compute_correlations(resp, human_rates)
        if not human_rates.empty
        else empty,
        "accuracy": _accuracy_table(resp, ["regime", "cot_condition"], graded=True),
        "choice": compute_choice_behavior(_prepare_choice_frame(resp)),
    }
    tables.update(_explorer_alignment_chain(resp, human_rates, stimuli))
    return tables


def _explorer_table(df: pd.DataFrame, name: str) -> None:
    """Show a recomputed table with a download button (or a note if empty)."""
    if df.empty:
        st.caption("No rows for the current subset.")
        return
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"{name}_subset.csv",
        mime="text/csv",
        key=f"dl_expl_{name}",
    )


def _locking_bias_by_regime(bias: pd.DataFrame) -> pd.DataFrame:
    """
    Mean locked-config commitment vs chance per regime (no-CoT) — the H1
    headline of ``nb04_findings_report`` §4 (cell 22).

    ``excess_over_chance`` > 0 means errors concentrate on the *locked
    configuration* option rather than being spread over the distractors: the
    signature of the locking-property bias, not mere item difficulty.
    """
    lc = bias[
        (bias["metric"] == "locked_config_commitment")
        & (bias["cot_condition"] == "no_cot")
    ]
    if lc.empty:
        return pd.DataFrame()
    grouped = (
        lc.groupby("regime")
        .agg(
            mean_rate=("rate", "mean"),
            mean_chance=("chance_rate", "mean"),
            mean_excess=("excess_over_chance", "mean"),
            models_sig=("p_value_greater", lambda s: int((s < 0.05).sum())),
            n_models=("model_id", "nunique"),
        )
        .reindex(REGIME_ORDER)
        .dropna(how="all")
        .reset_index()
    )
    grouped["regime"] = grouped["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    return grouped


def _choice_behavior_by_regime(choice: pd.DataFrame) -> pd.DataFrame:
    """
    Mean choice-behavior metrics per regime (no-CoT), including the normalised
    choice entropy — ``nb04_findings_report`` §3 (cell 15).

    ``balanced_acc`` = 0.50 marks a constant-reject responder (no validity
    discrimination); ``norm_entropy`` near 0 marks a degenerate predictor that
    almost always picks the same option.
    """
    nc = choice[choice["cot_condition"] == "no_cot"]
    cols = [
        "answer_rate",
        "acc_valid",
        "acc_invalid",
        "balanced_acc",
        "reject_share",
        "norm_entropy",
    ]
    if nc.empty:
        return pd.DataFrame()
    grouped = (
        nc.groupby("regime")[cols]
        .mean()
        .reindex(REGIME_ORDER)
        .dropna(how="all")
        .reset_index()
    )
    grouped["regime"] = grouped["regime"].map(lambda r: REGIME_LABELS.get(r, r))
    return grouped


def _headline_locking_gap(exp2_native: pd.DataFrame) -> tuple[int, int, float]:
    """
    Count models whose native-regime accuracy gap runs in the *human* direction
    (worse on locking than non-locking invalid items) — ``nb04`` §4 (cell 21).

    Returns ``(n_human_direction, n_models_with_gap, median_gap)``.
    """
    if exp2_native.empty or "locking_accuracy_gap" not in exp2_native.columns:
        return 0, 0, float("nan")
    native = exp2_native[exp2_native["is_native_regime"]]
    gap = native["locking_accuracy_gap"].dropna()
    if gap.empty:
        return 0, 0, float("nan")
    return int((gap < 0).sum()), int(len(gap)), float(gap.median())


def _dc_pmi_scalar(df: pd.DataFrame, mask, value_col: str, sig_col: str) -> tuple:
    """Mean ``value_col`` and count of ``sig_col`` < .05 over the masked rows."""
    sub = df[mask] if not df.empty else df
    if sub.empty or value_col not in sub.columns:
        return float("nan"), 0, 0
    n_sig = int((sub[sig_col] < 0.05).sum()) if sig_col in sub.columns else 0
    return float(sub[value_col].mean()), n_sig, int(len(sub))


def _explorer_metric_cards(
    tables: dict[str, pd.DataFrame], exp2_native: pd.DataFrame
) -> None:
    """Four headline metric cards mirroring the H1/H2/alignment story of nb04."""
    bias, cot, corr = tables["locking_bias"], tables["cot_effect"], tables["human_corr"]
    neg, n_gap, med_gap = _headline_locking_gap(exp2_native)
    excess, n_sig, _ = _dc_pmi_scalar(
        bias,
        (bias.get("metric") == "locked_config_commitment")
        & (bias.get("cot_condition") == "no_cot")
        & (bias.get("regime") == "dc_pmi"),
        "excess_over_chance",
        "p_value_greater",
    )
    cot_diff, n_mc, _ = _dc_pmi_scalar(
        cot,
        (cot.get("metric") == "locked_config_commitment")
        & (cot.get("regime") == "dc_pmi"),
        "rate_diff",
        "mcnemar_p_value",
    )
    best_r = float("nan")
    if not corr.empty:
        hc = corr[(corr["regime"] == "dc_pmi") & (corr["cot_condition"] == "no_cot")]
        best_r = float(hc["pearson_r"].max()) if not hc.empty else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Human-like locking gap",
        f"{neg} / {n_gap}" if n_gap else "—",
        f"median {med_gap:+.0%}" if n_gap else None,
        delta_color="off",
        help="Native-regime models scoring worse on locking than non-locking "
        "invalid items (Exp-2 overview; the H1 direction). nb04 §4.",
    )
    c2.metric(
        "Locked-config excess (DC-PMI)",
        f"{excess:+.1%}" if excess == excess else "—",
        f"{n_sig} sig" if excess == excess else None,
        delta_color="off",
        help="Mean excess over chance on locked-config commitment, no-CoT. "
        "> 0 = errors concentrate on the locked option. nb04 §4.",
    )
    c3.metric(
        "CoT effect on bias (DC-PMI)",
        f"{cot_diff:+.1%}" if cot_diff == cot_diff else "—",
        f"{n_mc} sig McNemar" if cot_diff == cot_diff else None,
        delta_color="inverse",
        help="Mean paired change in locked-config commitment, no-CoT → CoT. "
        "Negative = CoT reduces the bias. nb04 §6.",
    )
    c4.metric(
        "Best human alignment (DC-PMI)",
        f"r = {best_r:.2f}" if best_r == best_r else "—",
        delta_color="off",
        help="Highest item-level Pearson r with human accuracy, DC-PMI no-CoT. "
        "nb04 §5.",
    )


def _explorer_headline(
    tables: dict[str, pd.DataFrame],
    resp_all: pd.DataFrame,
    sel: list[str],
    stimuli: pd.DataFrame,
) -> None:
    """
    Highlighted key results, recomputed on the current subset, mirroring the
    headline numbers of ``nb04_findings_report`` (§3 choice behavior/entropy,
    §4 H1 locking bias, §5 human alignment, §6 H2 CoT effect).
    """
    st.markdown("### Key results")
    st.caption(
        "Headline numbers for the current subset, mirroring "
        "`nb04_findings_report` (§3–§6). Same compute functions as the pipeline; "
        "sign conventions match the notebook."
    )
    exp2_native = compute_exp2_overview(
        resp_all[resp_all["model_id"].isin(sel)], stimuli, cot_condition="no_cot"
    )
    _explorer_metric_cards(tables, exp2_native)

    left, right = st.columns(2)
    with left:
        st.markdown("**Locking bias — locked-config commitment (no-CoT)**")
        lb = _locking_bias_by_regime(tables["locking_bias"])
        if lb.empty:
            st.caption("No locking-bias rows for this subset.")
        else:
            st.dataframe(
                lb.style.format(
                    {
                        "mean_rate": "{:.1%}",
                        "mean_chance": "{:.1%}",
                        "mean_excess": "{:+.1%}",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption("`mean_excess` > 0 = errors concentrate on the locked option.")
    with right:
        st.markdown("**Choice behavior & entropy (no-CoT)**")
        cb = _choice_behavior_by_regime(tables["choice"])
        if cb.empty:
            st.caption("No choice-behavior rows for this subset.")
        else:
            st.dataframe(
                cb.style.format({c: "{:.3f}" for c in cb.columns if c != "regime"}),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "`balanced_acc` = 0.50 → constant-reject (no discrimination); "
                "`norm_entropy` → 0 → degenerate, near-constant choice."
            )
    st.divider()


# ─── Results Explorer: dynamic verdicts, glossary, and question panels ─────────
#
# The tab leads with the organizing result of nb05_supervisor_report: because the
# human signal here is a *bias*, a more competent model resists it and thereby
# looks *less* human. Every view recomputes on the current subset and carries a
# hedged verdict comparing the subset to the full-panel conclusion.


def _explorer_verdict(
    claim: str, *, diverges: bool, n_models: int, low_power: int = 6
) -> None:
    """
    Render a hedged, subset-vs-panel verdict line.

    Small subsets (``n_models`` < ``low_power``) are always flagged underpowered
    and never given a strong claim; otherwise ``diverges`` picks a caution note
    vs. a "consistent with the panel" caption. Wording stays conservative so a
    filtered subset never overclaims.
    """
    if n_models < low_power:
        st.caption(
            f"⚠ Small subset (n = {n_models} models): read as indicative only. {claim}"
        )
    elif diverges:
        st.warning(f"⚠ Diverges from the full panel. {claim}")
    else:
        st.caption(f"✓ Consistent with the full panel. {claim}")


def _explorer_glossary() -> None:
    """Plain-language definitions of the metrics used across the Explorer views."""
    with st.expander("Metric glossary — what each number means", expanded=False):
        st.markdown(
            "- **Balanced accuracy** = ½(acc on valid + acc on invalid). "
            "**0.50 = no discrimination** (a constant responder), regardless of the "
            "60/78 class imbalance. This is our *competence* axis.\n"
            "- **Reject share / normalised entropy** — fraction of answers on the "
            "reject option, and how spread the choices are (0 = always one option, "
            "1 = uniform). Raw-logprob sits near reject 0.97 / entropy 0.03 "
            "(constant-reject); that is why its accuracy is not a reasoning read-out.\n"
            "- **Direction** (Spearman ρ) — do the items the model finds hard match "
            "the items humans find hard? A *rank* correlation, so it cannot be forced "
            "by raw accuracy level.\n"
            "- **Level** (RMSE / mean signed gap) — is the model's *rate* near the "
            "paper-anchored human rate (Exp-2 invalid ≈ 25%)? A positive signed gap = "
            "the model beats the biased human (less human-like).\n"
            "- **Signature** (locked-config commitment) — when it errs, does it pick "
            "the *locked configuration* (the human 'going round in circles' lure)?\n"
            "- **Excess over chance** — commitment minus the family's uniform rate; "
            "> 0 means errors concentrate on the lure, not spread over distractors.\n"
            "- **Odds ratio (OR)** — from a mixed-effects logistic fit; OR < 1 on "
            "locking = the human direction. **McNemar** tests a paired change.\n"
            "- **Deconfounding** — competence and level share invalid-item accuracy "
            "by construction; the deconfounded ρ re-measures them on *disjoint* items, "
            "so a surviving correlation cannot be that artifact."
        )


# ── Plotly figure builders (each reads a recomputed frame, returns a styled fig) ──


def _fig_competence_alignment(
    model_table: pd.DataFrame, regime: str, component: str
) -> go.Figure | None:
    """Scatter: competence (x) vs one alignment sense (y), one dot per model."""
    sub = (
        model_table[model_table["regime"] == regime]
        .dropna(subset=["balanced_acc", component])
        .copy()
    )
    if sub.empty:
        return None
    sub["model"] = sub["model_id"].map(_short_model)
    sub["kind"] = sub["is_instruct"].map(lambda b: "instruct" if bool(b) else "base")
    fallback = (
        float(sub["n_params_b"].median()) if sub["n_params_b"].notna().any() else 8.0
    )
    sub["size_plot"] = sub["n_params_b"].fillna(fallback).clip(lower=0.5)
    fig = px.scatter(
        sub,
        x="balanced_acc",
        y=component,
        color="family",
        symbol="kind",
        size="size_plot",
        size_max=22,
        hover_name="model",
        hover_data={"n_params_b": True, "size_plot": False},
        trendline="ols",
        trendline_scope="overall",
        trendline_color_override=SYS_GRAY,
        labels={"balanced_acc": "Competence (balanced accuracy)", component: component},
    )
    fig.add_vline(x=0.5, line_dash="dot", line_color=HAIRLINE)
    return _style_fig(fig)


def _fig_three_senses(alignment: pd.DataFrame) -> tuple[go.Figure | None, pd.DataFrame]:
    """Faceted bars of the three human-likeness senses per regime (headline cell)."""
    head = alignment[
        (alignment["cot_condition"] == "no_cot")
        & (alignment["experiment"] == 2)
        & (alignment["inference_family"] == "circle_conclusion")
    ]
    if head.empty:
        return None, pd.DataFrame()
    senses = {
        "Direction (ρ ↑ human)": "spearman_rho",
        "Level (signed gap →0)": "mean_signed_gap",
        "Signature (commit ↑ human)": "locking_commitment_rate",
    }
    rows = [
        {
            "sense": label,
            "regime": REGIME_LABELS.get(regime, regime),
            "value": float(part[col].mean()),
        }
        for label, col in senses.items()
        for regime, part in head.groupby("regime")
    ]
    long = pd.DataFrame(rows)
    order = [REGIME_LABELS.get(r, r) for r in REGIME_ORDER]
    fig = px.bar(
        long,
        x="regime",
        y="value",
        color="regime",
        facet_col="sense",
        category_orders={"regime": order, "sense": list(senses)},
    )
    # The three senses live on different scales (ρ, signed gap, commitment rate),
    # so each facet gets its own y-axis: unmatch the ranges and show every
    # facet's tick labels (px hides all but the leftmost by default).
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(showlegend=False)
    return _style_fig(fig), long


def _fig_scaling_curve(
    model_table: pd.DataFrame, regime: str, metric: str
) -> go.Figure | None:
    """Line-per-family curve of a metric vs nominal size (log x)."""
    sub = (
        model_table[model_table["regime"] == regime]
        .dropna(subset=["n_params_b", metric])
        .copy()
    )
    if sub.empty:
        return None
    sub["model"] = sub["model_id"].map(_short_model)
    fig = px.line(
        sub.sort_values("n_params_b"),
        x="n_params_b",
        y=metric,
        color="family",
        markers=True,
        hover_name="model",
        log_x=True,
        labels={"n_params_b": "nominal size (B, log)", metric: metric},
    )
    return _style_fig(fig)


def _fig_paired_slopes(pairs: pd.DataFrame, metric_label: str) -> go.Figure | None:
    """Connected base→instruct slopes, one line per matched pair."""
    if pairs.empty:
        return None
    long = pairs.melt(
        id_vars=["pair", "delta"],
        value_vars=["base", "instruct"],
        var_name="stage",
        value_name="value",
    )
    long["change"] = np.where(
        long["delta"] > 0, "↑ under instruct", "↓/= under instruct"
    )
    fig = px.line(
        long,
        x="stage",
        y="value",
        line_group="pair",
        color="change",
        markers=True,
        hover_name="pair",
        category_orders={"stage": ["base", "instruct"]},
        color_discrete_map={
            "↑ under instruct": SYS_RED,
            "↓/= under instruct": SYS_GRAY,
        },
        labels={"value": metric_label, "stage": ""},
    )
    return _style_fig(fig)


def _fig_item_human_llm(item_df: pd.DataFrame) -> tuple[go.Figure | None, float]:
    """Scatter of panel-mean LLM accuracy vs human accuracy, per Exp-2 item."""
    if item_df.empty:
        return None, float("nan")
    from scipy.stats import spearmanr

    rho = float(spearmanr(item_df["human"], item_df["llm"]).statistic)
    plot = item_df.assign(
        kind=np.where(item_df["is_locking"], "locking-invalid", "other")
    )
    fig = px.scatter(
        plot,
        x="human",
        y="llm",
        color="kind",
        hover_name="item_id",
        color_discrete_map={"locking-invalid": SYS_RED, "other": SYS_GRAY},
        labels={"human": "human accuracy (Exp 2)", "llm": "panel-mean LLM accuracy"},
    )
    fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=HAIRLINE, dash="dot")
    )
    return _style_fig(fig), rho


def _fig_forest(forest_df: pd.DataFrame, title: str) -> go.Figure | None:
    """Horizontal OR ± CI forest (log x, reference line at OR = 1)."""
    d = forest_df.dropna(subset=["odds_ratio", "or_lo", "or_hi"])
    if d.empty:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["odds_ratio"],
            y=d["label"],
            mode="markers",
            error_x=dict(
                type="data",
                symmetric=False,
                array=d["or_hi"] - d["odds_ratio"],
                arrayminus=d["odds_ratio"] - d["or_lo"],
            ),
            marker=dict(color=ACCENT, size=9),
        )
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color=INK)
    fig.update_xaxes(type="log", title="odds ratio (log scale)")
    fig.update_layout(title=title, height=max(240, 34 * len(d)))
    return _style_fig(fig)


# ── subset frames for the cheap panels ──


def _commitment_pairs(items: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Per matched base→instruct pair: no-CoT locked-config commitment rate."""
    rate = (
        items[(items["cot_condition"] == "no_cot") & (items["regime"] == regime)]
        .groupby(["family", "generation", "n_params_b", "is_instruct"])[
            "locked_config_commitment"
        ]
        .mean()
        .reset_index(name="rate")
    )
    rows: list[dict] = []
    for (fam, gen, size), grp in rate.groupby(["family", "generation", "n_params_b"]):
        base = grp[~grp["is_instruct"].astype(bool)]["rate"]
        inst = grp[grp["is_instruct"].astype(bool)]["rate"]
        if len(base) == 1 and len(inst) == 1:
            rows.append(
                {
                    "pair": f"{fam}·{gen}·{size:g}B",
                    "base": float(base.iloc[0]),
                    "instruct": float(inst.iloc[0]),
                }
            )
    pairs = pd.DataFrame(rows)
    if not pairs.empty:
        pairs["delta"] = pairs["instruct"] - pairs["base"]
    return pairs


def _item_divergence_frame(
    resp: pd.DataFrame, humans: pd.DataFrame, regime: str, cot: str
) -> pd.DataFrame:
    """Panel-mean LLM per-item accuracy vs human accuracy on the Exp-2 items."""
    d = resp[(resp["regime"] == regime) & (resp["cot_condition"] == cot)].copy()
    if d.empty:
        return pd.DataFrame()
    d["is_correct"] = d["correct_bool"].map(
        lambda v: 1.0 if v is True or str(v) == "True" else 0.0
    )
    d = d[d["predicted_index"].notna()]
    llm = d.groupby("item_id")["is_correct"].mean().rename("llm")
    h2 = humans[humans["experiment"] == 2][["item_id", "accuracy", "is_locking"]]
    joined = h2.merge(llm, on="item_id", how="inner").rename(
        columns={"accuracy": "human"}
    )
    if joined.empty:
        return joined
    joined["is_locking"] = (
        joined["is_locking"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "1.0"})
    )
    return joined


@st.cache_data
def _explorer_commitment_items(
    keep_models: tuple[str, ...], panel_source: str = DEFAULT_SOURCE
) -> pd.DataFrame:
    """``src/26.build_commitment_items`` on the subset (cheap; drives panel D)."""
    resp = _explorer_canonical_responses(panel_source)
    resp = resp[resp["model_id"].isin(keep_models)]
    if resp.empty:
        return pd.DataFrame()
    mod = _load_pipeline_module("26_bias_moderators", "bias_moderators")
    return mod.build_commitment_items(resp)


# ── on-demand heavy (mixed-effects) fits ──


@st.cache_data(show_spinner="Fitting mixed-effects models on the subset…")
def _explorer_heavy_fits(
    keep_models: tuple[str, ...], panel_source: str = DEFAULT_SOURCE
) -> dict[str, object]:
    """
    Slow variational-GLM / mixed-model fits on the subset, run only on request.

    Wraps each source in try/except so a small or degenerate subset yields a
    friendly skip message rather than a traceback. ``src/28`` (confidence×locking)
    needs per-model raw logprob dirs and is not re-sliced here — its canonical
    table is shown for reference by the renderer. These fits take
    log-parameter-count as a covariate, so they are offered on the local panel
    only (the hosted tier publishes no sizes); ``panel_source`` is threaded for
    cache correctness regardless.
    """
    resp = _explorer_canonical_responses(panel_source)
    resp = resp[resp["model_id"].isin(keep_models)].copy()
    human = _load_human_per_item()
    stimuli = _load_stimuli()
    out: dict[str, object] = {}
    try:
        m06b = _load_pipeline_module(
            "06b_phase1_locking_contrast", "phase1_locking_contrast"
        )
        summary, _ = m06b.compute_locking_contrast(resp)
        out["locking_or"] = summary
    except Exception as exc:  # noqa: BLE001
        out["locking_or_error"] = f"{type(exc).__name__}: {exc}"
    try:
        m26 = _load_pipeline_module("26_bias_moderators", "bias_moderators")
        items = m26.build_commitment_items(resp)
        exp2 = compute_exp2_overview(resp, stimuli, cot_condition="no_cot")
        out["moderators_item"] = m26.fit_item_moderators(items)
        out["moderators_ols"] = m26.fit_model_ols(exp2)
        out["moderators_paired"] = m26.paired_base_instruct(items)
    except Exception as exc:  # noqa: BLE001
        out["moderators_error"] = f"{type(exc).__name__}: {exc}"
    try:
        features = (
            pd.read_csv(REASONING_FEATURES_PATH)
            if REASONING_FEATURES_PATH.exists()
            else pd.DataFrame()
        )
        if not features.empty and not human.empty:
            m27 = _load_pipeline_module("27_response_effort", "response_effort")
            frame = m27.build_effort_frame(features, resp, human)
            out["effort_within_item"] = m27.fit_within_item(
                frame, exclude_truncated=False
            )
    except Exception as exc:  # noqa: BLE001
        out["effort_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _forest_from(
    coef_df: pd.DataFrame, label_cols: list[str], log_ci: bool
) -> pd.DataFrame:
    """Assemble a forest frame (label, odds_ratio, or_lo, or_hi) from a fit table.

    ``log_ci`` picks the CI columns: ``coef_ci_*`` (log-odds, src/06b) exponentiated,
    vs. ``ci_*`` (already log-odds in src/26/27) exponentiated the same way.
    """
    lo_col, hi_col = (
        ("coef_ci_lower", "coef_ci_upper") if log_ci else ("ci_lower", "ci_upper")
    )
    d = coef_df.dropna(subset=["odds_ratio", lo_col, hi_col]).copy()
    if d.empty:
        return d
    d["or_lo"] = np.exp(d[lo_col])
    d["or_hi"] = np.exp(d[hi_col])
    d["label"] = d[label_cols].astype(str).agg(" · ".join, axis=1)
    return d[["label", "odds_ratio", "or_lo", "or_hi"]]


def _render_heavy_fits(fits: dict[str, object]) -> None:
    """Render the on-demand fit outputs as forest plots + tables (+ skip notes)."""
    lor = fits.get("locking_or")
    if isinstance(lor, pd.DataFrame) and not lor.empty and "odds_ratio" in lor:
        lor = lor.assign(
            cot_label=lor["cot_condition"].map(lambda c: COT_LABELS.get(c, c))
        )
        lor = lor.assign(
            regime_label=lor["regime"].map(lambda r: REGIME_LABELS.get(r, r))
        )
        forest = _forest_from(lor, ["regime_label", "cot_label"], log_ci=True)
        fig = _fig_forest(forest, "H1 locking odds ratio (OR < 1 = human bias)")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
    if fits.get("locking_or_error"):
        st.caption(f"Locking OR skipped — {fits['locking_or_error']}")

    mi = fits.get("moderators_item")
    if isinstance(mi, pd.DataFrame) and not mi.empty:
        key = mi[mi["term"].isin(["is_instruct_int", "log_n_params"])].copy()
        if not key.empty:
            key["regime_label"] = key["regime"].map(lambda r: REGIME_LABELS.get(r, r))
            forest = _forest_from(key, ["regime_label", "term"], log_ci=False)
            fig = _fig_forest(forest, "Bias moderators OR (locked-config commitment)")
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Item-GLM moderators (table27)**")
        st.dataframe(mi, hide_index=True, use_container_width=True)
    if fits.get("moderators_error"):
        st.caption(f"Moderators skipped — {fits['moderators_error']}")
    mp = fits.get("moderators_paired")
    if isinstance(mp, pd.DataFrame) and not mp.empty:
        st.markdown("**Paired base→instruct (Wilcoxon)**")
        st.dataframe(mp, hide_index=True, use_container_width=True)

    eff = fits.get("effort_within_item")
    if isinstance(eff, pd.DataFrame) and not eff.empty:
        st.markdown(
            "**Within-item: length ↔ correctness (table28; OR < 1 = longer→wrong)**"
        )
        st.dataframe(eff, hide_index=True, use_container_width=True)
    if fits.get("effort_error"):
        st.caption(f"Effort fit skipped — {fits['effort_error']}")

    t29 = _load_table("table29_confidence_locking.csv")
    if not t29.empty:
        st.markdown(
            "**Confidence × locking (table29 — canonical panel, not re-sliced)**"
        )
        st.caption(
            "Needs per-model raw logprob dirs; shown at panel level for reference."
        )
        st.dataframe(t29, hide_index=True, use_container_width=True)


# ── question panels ──


def _competence_verdict(
    diss: pd.DataFrame,
    diss_dec: pd.DataFrame,
    regime: str,
    component: str,
    n_models: int,
) -> None:
    """The dynamic verdict under the competence-vs-human-likeness scatter."""
    if component == "locking_commitment_rate":
        _explorer_verdict(
            "Signature view: y is the locked-config commitment itself (the H1 lure). "
            "Higher-competence models committing *more* is the nb05 tension — bigger "
            "is not less biased.",
            diverges=False,
            n_models=n_models,
        )
        return
    row = (
        diss[(diss["regime"] == regime) & (diss["component"] == component)]
        if not diss.empty
        else pd.DataFrame()
    )
    if row.empty:
        st.caption("Panel dissociation ρ is not defined for this cell.")
        return
    rho = float(row["panel_spearman_rho"].iloc[0])
    p = float(row["panel_spearman_p"].iloc[0])
    n = int(row["n_models"].iloc[0])
    claim = (
        f"Competence↔alignment: panel Spearman ρ = {rho:+.2f} (p = {p:.2g}, n = {n})."
    )
    if component == "spearman_rho":
        diverges = bool(p < 0.05 and abs(rho) >= 0.4)
        claim += (
            " Full panel ≈ 0: scale does not align models with the human item-ordering."
            if not diverges
            else " This subset shows a competence↔ordering link the full panel does not."
        )
    else:
        diverges = False
        claim += " Level shares variance with competence by construction."
        if isinstance(diss_dec, pd.DataFrame) and not diss_dec.empty:
            dr = diss_dec[diss_dec["regime"] == regime]
            if not dr.empty:
                claim += (
                    f" Deconfounded (disjoint items): ρ = "
                    f"{float(dr['panel_spearman_rho'].iloc[0]):+.2f} "
                    f"(p = {float(dr['panel_spearman_p'].iloc[0]):.2g})."
                )
    _explorer_verdict(claim, diverges=diverges, n_models=n_models)


def _panel_competence(tables: dict[str, pd.DataFrame], n_models: int) -> None:
    st.markdown("### Does competence buy human-likeness?")
    st.caption(
        "nb05 §1. Each dot is a model: x = competence (balanced accuracy), y = one "
        "sense of human-likeness. If competence bought human-likeness the cloud would "
        "trend up; on the full panel the *direction* sense is flat (ρ ≈ 0)."
    )
    mt = tables.get("model_table", pd.DataFrame())
    if mt.empty:
        st.info("No competence/alignment rows for this subset (needs the human join).")
        return
    regimes = [r for r in REGIME_ORDER if r in set(mt["regime"])]
    comp_opts = [
        ("spearman_rho", "Direction (item-ordering ρ)"),
        ("locking_commitment_rate", "Signature (locked-config commitment)"),
        ("mean_signed_gap", "Level (signed gap to human)"),
        ("rmse_to_human", "Level (RMSE to human)"),
    ]
    c1, c2 = st.columns(2)
    regime = c1.selectbox(
        "Scoring regime",
        regimes,
        index=regimes.index("verbalized_fc") if "verbalized_fc" in regimes else 0,
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="expl_ca_regime",
    )
    comp_label = c2.selectbox(
        "Human-likeness sense", [lbl for _, lbl in comp_opts], key="expl_ca_comp"
    )
    component = next(c for c, lbl in comp_opts if lbl == comp_label)
    fig = _fig_competence_alignment(mt, regime, component)
    if fig is None:
        st.info("Not enough models with both axes defined in this cell.")
        return
    st.plotly_chart(fig, use_container_width=True)
    _competence_verdict(
        tables.get("dissociation", pd.DataFrame()),
        tables.get("dissociation_deconfounded", pd.DataFrame()),
        regime,
        component,
        n_models,
    )


def _panel_three_senses(tables: dict[str, pd.DataFrame], n_models: int) -> None:
    st.markdown("### What does 'human-like' mean here?")
    st.caption(
        "nb05 §2. Three separable senses; a subset can score well on one and badly on "
        "another. DC-PMI is the regime that carries a real direction signal."
    )
    fig, long = _fig_three_senses(tables.get("alignment", pd.DataFrame()))
    if fig is None:
        st.info("No headline-cell alignment rows for this subset.")
        return
    st.plotly_chart(fig, use_container_width=True)
    direction = long[long["sense"].str.startswith("Direction")]
    if not direction.empty:
        best = direction.loc[direction["value"].idxmax()]
        claim = (
            f"Best item-ordering alignment here: {best['regime']} "
            f"(mean ρ = {best['value']:+.2f}). On the full panel DC-PMI leads; "
            "raw-logprob is degenerate (constant-reject)."
        )
        diverges = not str(best["regime"]).lower().startswith("dc")
        _explorer_verdict(claim, diverges=diverges, n_models=n_models)


def _panel_scaling(tables: dict[str, pd.DataFrame], n_models: int) -> None:
    st.markdown("### Does scale change the conclusion?")
    st.caption(
        "nb05 §3 / nb04 Q4. Competence tends to rise with size; human-likeness (the "
        "direction sense) tends to stay flat."
    )
    mt = tables.get("model_table", pd.DataFrame())
    if mt.empty:
        st.info("No per-model rows for this subset.")
        return
    regimes = [r for r in REGIME_ORDER if r in set(mt["regime"])]
    metric_opts = [
        ("balanced_acc", "Competence (balanced accuracy)"),
        ("locking_accuracy_gap", "Locking accuracy gap"),
        ("spearman_rho", "Direction alignment (ρ)"),
    ]
    c1, c2 = st.columns(2)
    regime = c1.selectbox(
        "Regime",
        regimes,
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="expl_scale_regime",
    )
    metric_label = c2.selectbox(
        "Metric", [lbl for _, lbl in metric_opts], key="expl_scale_metric"
    )
    metric = next(m for m, lbl in metric_opts if lbl == metric_label)
    fig = _fig_scaling_curve(mt, regime, metric)
    if fig is None:
        st.info("Not enough sized models in this cell.")
        return
    st.plotly_chart(fig, use_container_width=True)
    sub = mt[mt["regime"] == regime].dropna(subset=["n_params_b", metric])
    if sub["n_params_b"].nunique() >= 3:
        from scipy.stats import spearmanr

        rho = float(spearmanr(sub["n_params_b"], sub[metric]).statistic)
        claim = (
            f"Spearman(size, {metric}) = {rho:+.2f} across "
            f"{sub['model_id'].nunique()} sized models."
        )
        _explorer_verdict(claim, diverges=False, n_models=n_models)


def _panel_moderators_live(sel: list[str], n_models: int) -> None:
    st.markdown("### What shifts the bias? Instruction tuning")
    st.caption(
        "nb05 §5 / nb04 Q6. Each line is a matched base→instruct pair on the "
        "locked-config commitment rate (no-CoT). The full panel finds tuning "
        "*increases* the human-like lure."
    )
    items = _explorer_commitment_items(tuple(sorted(sel)))
    if items.empty:
        st.info("No locking-item commitments for this subset.")
        return
    regimes = [r for r in REGIME_ORDER if r in set(items["regime"])]
    regime = st.selectbox(
        "Regime",
        regimes,
        index=regimes.index("verbalized_fc") if "verbalized_fc" in regimes else 0,
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="expl_pair_regime",
    )
    pairs = _commitment_pairs(items, regime)
    fig = _fig_paired_slopes(pairs, "locked-config commitment")
    if fig is None:
        st.info("No complete base→instruct pairs in this subset / regime.")
        return
    st.plotly_chart(fig, use_container_width=True)
    up = int((pairs["delta"] > 0).sum())
    n_pairs = len(pairs)
    claim = (
        f"{up}/{n_pairs} pairs commit *more* under instruction tuning "
        f"(mean Δ = {pairs['delta'].mean():+.2f}). Panel: tuning increases the bias."
    )
    _explorer_verdict(claim, diverges=up < n_pairs / 2, n_models=n_pairs)


def _panel_item_divergence(resp_all: pd.DataFrame, sel: list[str]) -> None:
    st.markdown("##### Where do models and humans diverge? (item level)")
    st.caption(
        "nb04 §5 / Q7. Panel-mean LLM accuracy vs human accuracy per Exp-2 item; red = "
        "the locking-invalid items. Points far below the diagonal are items humans fail "
        "but models solve."
    )
    humans = _load_human_per_item()
    if humans.empty:
        st.caption("Human per-item rates not available.")
        return
    c1, c2 = st.columns(2)
    regime = c1.selectbox(
        "Regime",
        list(REGIME_ORDER),
        format_func=lambda r: REGIME_LABELS.get(r, r),
        key="expl_item_regime",
    )
    cot = c2.radio(
        "CoT",
        ["no_cot", "cot"],
        horizontal=True,
        key="expl_item_cot",
        format_func=lambda c: COT_LABELS.get(c, c),
    )
    item_df = _item_divergence_frame(
        resp_all[resp_all["model_id"].isin(sel)], humans, regime, cot
    )
    fig, rho = _fig_item_human_llm(item_df)
    if fig is None:
        st.caption("No overlapping items for this cell.")
        return
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Spearman ρ (LLM vs human item accuracy) = {rho:+.2f} over {len(item_df)} items."
    )


def _explorer_detailed_tables(
    tables: dict[str, pd.DataFrame],
    resp_all: pd.DataFrame,
    sel: list[str],
    stimuli: pd.DataFrame,
) -> None:
    """The existing per-model detail tables, kept below the question panels."""
    with st.expander("Detailed per-model tables (CSV download)", expanded=False):
        st.markdown("##### Accuracy by regime × CoT")
        acc = tables["accuracy"]
        if not acc.empty:
            st.dataframe(acc, hide_index=True, use_container_width=True)
            chart = acc.assign(
                cell=acc["regime"] + " · " + acc["cot_condition"]
            ).set_index("cell")["accuracy"]
            st.bar_chart(chart)

        st.markdown("##### Experiment-2 per-model overview (table21)")
        cot_choice = st.radio(
            "CoT condition",
            ["no_cot", "cot"],
            horizontal=True,
            key="expl_cot",
            format_func=lambda c: COT_LABELS.get(c, c),
        )
        exp2 = compute_exp2_overview(
            resp_all[resp_all["model_id"].isin(sel)], stimuli, cot_condition=cot_choice
        )
        _explorer_table(exp2, "table21_exp2_model_overview")

        st.markdown("##### Locking bias (table02)")
        _explorer_table(tables["locking_bias"], "table02_phase1_locking_bias")
        st.markdown("##### CoT effect (table04)")
        _explorer_table(tables["cot_effect"], "table04_phase2_cot_effect")
        st.markdown("##### Regime agreement (table03)")
        _explorer_table(tables["regime_agreement"], "table03_phase1_regime_agreement")
        st.markdown("##### Human–LLM correlation (table05)")
        _explorer_table(tables["human_corr"], "table05_human_llm_correlation")
        st.markdown("##### Choice behavior & entropy (table24)")
        _explorer_table(tables["choice"], "table24_choice_distribution")


def _panel_heavy(sel: list[str], n_models: int) -> None:
    st.markdown("### Model fits (mixed-effects) — on demand")
    st.caption(
        "Slow variational-GLM / mixed-model fits (nb04 §4/§7, nb05 §5): the H1 locking "
        "OR, the instruction-tuning & size moderators, and the within-item length "
        "effect. They recompute only when you ask, and skip gracefully on small or "
        "degenerate subsets."
    )
    if not st.button(
        "Recompute model fits for this subset (slow)", key="expl_heavy_btn"
    ):
        st.caption(
            "Not yet computed for this subset. The canonical panel-level fits remain "
            "in the Statistical Results tab."
        )
        return
    fits = _explorer_heavy_fits(tuple(sorted(sel)))
    _render_heavy_fits(fits)


def _tab_results_explorer(
    stimuli: pd.DataFrame, panel_source: str = DEFAULT_SOURCE
) -> None:
    is_frontier = panel_source == FRONTIER_SOURCE
    panel_label = PANEL_FRONTIER if is_frontier else PANEL_LOCAL
    st.subheader("Results Explorer — answer the nb04 / nb05 questions on any subset")
    if is_frontier:
        st.caption(
            "Re-slice the **frontier** (hosted-API) results by model, family, and "
            f"generation, and watch the conclusions move. Reads the `{panel_source}` "
            "bucket, kept strictly separate from the local panel. Same compute "
            "functions as the pipeline — these are ad-hoc re-slices, **not** the "
            "canonical published tables."
        )
    else:
        st.caption(
            "Re-slice the analyses by model, size, family, generation, and access, and "
            "watch the conclusions move. Same compute functions as the pipeline — these "
            "are ad-hoc re-slices, **not** the canonical published tables. Reads the "
            f"canonical `{panel_source}` bucket."
        )
    _explorer_glossary()
    resp_all = _explorer_canonical_responses(panel_source)
    if resp_all.empty:
        st.info(f"No Phase-1 responses loaded for the {panel_label} panel.")
        return
    present = sorted(resp_all["model_id"].dropna().unique())
    # A panel-specific widget key so switching the Panel toggle re-defaults the
    # picker to that panel's models instead of pruning a stale cross-panel value.
    sel = _model_subset_picker(present, "expl_fr" if is_frontier else "expl")
    if not sel:
        st.info("Select at least one model.")
        return
    n_models = len(sel)
    st.markdown(f"**{n_models} / {len(present)} models** in the current subset.")
    tables = _explorer_recompute(tuple(sorted(sel)), panel_source)

    if is_frontier:
        st.info(
            "**How to read this tab (frontier tier).** Each view below recomputes its "
            "metric on the hosted models you select above. The frontier tier is a "
            "**reduced** Results Explorer: the nb05 competence / three-senses / scaling "
            "/ instruction-tuning question-panels and the mixed-model fits are omitted "
            "here, because the hosted tier publishes no parameter counts (no scaling "
            "axis), exposes a single scoring regime (no DC-PMI / raw-logprob "
            "comparison), has no base variants (no instruction-tuning contrast), and "
            "the GLM fits take log-parameter-count as a covariate. Those live on the "
            "local panel (switch the **Panel** toggle). The key results, item-level "
            "divergence, and per-model tables below are self-contained subset "
            "read-outs, honest on either tier."
        )
        st.markdown("### H1 / H2 headline & item-level view")
        _explorer_headline(tables, resp_all, sel, stimuli)
        _panel_item_divergence(resp_all, sel)
        st.divider()
        _explorer_detailed_tables(tables, resp_all, sel, stimuli)
        return

    st.info(
        "**How to read this tab.** The *full panel* is every model in the canonical "
        "`raw-tok1024` bucket, the same set nb04 and nb05 were computed on; it is the "
        "reference the published conclusions rest on. Each view below recomputes its "
        "metric on the models you select above, then compares that subset to the full "
        "panel with a one-line verdict:\n\n"
        "- **✓ Consistent with the full panel**: the subset reproduces the panel's "
        "conclusion.\n"
        "- **⚠ Diverges from the full panel**: the subset flips the sign or the "
        "significance of the effect, so the conclusion does not hold on this slice.\n"
        "- **⚠ Small subset (n < 6 models)**: too few models to trust, read as "
        "indicative only.\n\n"
        "So the question is never only *what is the number* but *does the panel-level "
        "conclusion survive on this slice* (say, one family, or only the large models)."
    )

    _panel_competence(tables, n_models)
    st.divider()
    _panel_three_senses(tables, n_models)
    st.divider()
    _panel_scaling(tables, n_models)
    st.divider()
    _panel_moderators_live(sel, n_models)
    st.divider()

    st.markdown("### H1 / H2 headline & item-level view")
    _explorer_headline(tables, resp_all, sel, stimuli)
    _panel_item_divergence(resp_all, sel)
    st.divider()
    _explorer_detailed_tables(tables, resp_all, sel, stimuli)
    st.divider()
    _panel_heavy(sel, n_models)


# ─── main ────────────────────────────────────────────────────────────────────


# ─── Tab: Reasoning & Effort (surface the think / native-effort data) ─────────
#
# The only *results* view over src/16's reasoning features (the Reasoning Audit
# is parser validation, not analysis). Panel-scoped like the rest: effort is not
# one axis across panels — frontier think/native carry provider reasoning-token
# counts, local backends return only whole-generation token ids, so local effort
# is generation length. See docs/methodology_decisions.md (2026-07-20, M-c).

# Marker-density columns shown in the feature-signature table (all length-
# normalised per 1000 words, so `think` (long) and `cot` (short) compare fairly).
_SIGNATURE_DENSITY_COLS: tuple[str, ...] = (
    "necessity_negation_per_1k",
    "necessity_affirmation_per_1k",
    "self_correction_per_1k",
    "counterexample_markers_per_1k",
    "possibility_markers_per_1k",
)
_SIGNATURE_LABELS: dict[str, str] = {
    "necessity_negation_per_1k": "Necessity− /1k",
    "necessity_affirmation_per_1k": "Necessity+ /1k",
    "self_correction_per_1k": "Self-corr. /1k",
    "counterexample_markers_per_1k": "Counterex. /1k",
    "possibility_markers_per_1k": "Possibility /1k",
    "commit_rate": "Commit rate",
    "truncation_rate": "Truncated",
    "degenerate_rate": "Degenerate",
    "stub_rate": "Empty/stub",
}


def _as01(series: pd.Series) -> pd.Series:
    """Coerce a bool / 0-1 / ``"True"``-``"False"`` column to float for rate means."""
    # .map (not .replace) to avoid the pandas 2.x replace-downcast FutureWarning;
    # every value a rate column can hold is covered, so no cell becomes spurious NaN.
    return pd.to_numeric(
        series.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 0: 0.0, 1: 1.0}),
        errors="coerce",
    )


def _safe_stat(series: pd.Series, statistic: str) -> float:
    """``series.mean()``/``.median()`` over non-null values; NaN for an empty slice.

    Guards the all-NaN groups (e.g. reasoning tokens absent for a No-CoT arm) that
    would otherwise trip a numpy empty-slice RuntimeWarning.
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.mean() if statistic == "mean" else values.median())


def _invalid_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of invalid inferences, tolerant of string or bool encodings."""
    validity = df["validity"]
    if validity.dtype == bool:
        return ~validity
    return validity.astype(str).str.lower().eq("invalid")


def _effort_metric(panel_source: str) -> tuple[str, str]:
    """
    The (column, axis-label) for reasoning effort in the given panel.

    Frontier think/native arms carry a provider-reported reasoning-token count;
    local backends do not (they return only whole-generation token ids), so the
    honest local proxy is generation word length. The two are different
    quantities and must never share an axis — hence the panel switch.
    """
    if panel_source == FRONTIER_SOURCE:
        return "n_reasoning_tokens", "Reasoning tokens (provider-reported)"
    return "reasoning_word_len", "Reasoning length (words)"


@st.cache_data
def _load_reasoning_effort(panel_source: str) -> pd.DataFrame:
    """
    Per-panel reasoning features for the Reasoning & Effort tab.

    Local panel → ``reasoning_features.csv``. Frontier panel →
    ``reasoning_features_frontier.csv`` **plus**
    ``reasoning_features_native_effort.csv``. The native file is included here,
    unlike the Reasoning Audit, because the effort / accuracy / truncation views
    use its honest token counts and ``finish_reason``; the lexical-signature and
    locking views drop the native arm (``cot_condition == "native_effort"``)
    because its "trace" is a provider summary the src/16 lexicons cannot score.
    """
    if panel_source == FRONTIER_SOURCE:
        specs = [
            (REASONING_FEATURES_FRONTIER_PATH, "frontier"),
            (REASONING_FEATURES_NATIVE_EFFORT_PATH, "native_effort"),
        ]
    else:
        specs = [(REASONING_FEATURES_PATH, "local")]
    frames: list[pd.DataFrame] = []
    for path, source in specs:
        if path.exists():
            frame = pd.read_csv(path, encoding="utf-8")
            if not frame.empty:
                frame["source"] = source
                frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def _load_effort_accuracy(panel_source: str) -> pd.DataFrame:
    """
    Per-item verbalized-FC accuracy rows for the panel, incl. the native arm.

    Reuses the panel's rows from :func:`_load_responses` and, for the frontier
    panel, appends the native-effort responses (a separate file not in
    ``SOURCES``). Accuracy is a secondary read-out for the native arm (its
    registered DV is effort), shown descriptively.
    """
    responses = _load_responses()
    if "source" in responses.columns:
        panel = responses[responses["source"] == panel_source].copy()
    else:
        panel = responses.copy()
    frames = [panel]
    if panel_source == FRONTIER_SOURCE and RESPONSES_NATIVE_EFFORT.exists():
        native = pd.read_csv(RESPONSES_NATIVE_EFFORT, encoding="utf-8")
        native["source"] = "native_effort"
        for col in ("correct_bool", "is_locking"):
            if col in native.columns:
                native[col] = native[col].map(
                    {True: True, False: False, "True": True, "False": False}
                )
        frames.append(native)
    out = pd.concat(frames, ignore_index=True)
    return out[out["regime"] == "verbalized_fc"].reset_index(drop=True)


def _reasoning_agg(features: pd.DataFrame, effort_col: str) -> pd.DataFrame:
    """
    Aggregate reasoning features to one row per ``(model_id, cot_condition)``.

    Returns ``n_items``, ``effort_median`` (median of ``effort_col``), the
    commit / truncation / degeneration / stub rates, and the mean of each
    marker-density column present. Item-level; each generation counts once.
    """
    if features.empty:
        return pd.DataFrame()
    work = features.copy()
    for col in ("committed", "truncated", "degenerate_repetition", "empty_or_stub"):
        if col in work.columns:
            work[col] = _as01(work[col])
    density_cols = [c for c in _SIGNATURE_DENSITY_COLS if c in work.columns]
    empty = pd.Series(dtype=float)
    rows: list[dict] = []
    for (model_id, cot), sub in work.groupby(["model_id", "cot_condition"]):
        record = {"model_id": model_id, "cot_condition": cot, "n_items": int(len(sub))}
        record["effort_median"] = _safe_stat(sub.get(effort_col, empty), "median")
        record["commit_rate"] = _safe_stat(sub.get("committed", empty), "mean")
        record["truncation_rate"] = _safe_stat(sub.get("truncated", empty), "mean")
        record["degenerate_rate"] = _safe_stat(
            sub.get("degenerate_repetition", empty), "mean"
        )
        record["stub_rate"] = _safe_stat(sub.get("empty_or_stub", empty), "mean")
        for col in density_cols:
            record[col] = _safe_stat(sub[col], "mean")
        rows.append(record)
    return pd.DataFrame(rows)


def _rze_cot_ladder(
    acc_resp: pd.DataFrame, sel_models: list[str], family_of: dict[str, str]
) -> None:
    """CoT accuracy ladder (H2): no_cot → cot → think, one line per model."""
    st.markdown(
        "**H2 — CoT ladder.** Accuracy across the reasoning ladder "
        "(No-CoT → CoT → native `<think>`), one line per model. A *translation* "
        "account predicts the ladder reshuffles which items are right rather than "
        "uniformly lifting accuracy; watch whether small and large models move "
        "differently. The native-effort arm is a separate manipulation — see the "
        "Effort tab."
    )
    rungs = ["no_cot", "cot", "think"]
    sub = acc_resp[
        acc_resp["model_id"].isin(sel_models) & acc_resp["cot_condition"].isin(rungs)
    ]
    acc = _accuracy_table(sub, ["model_id", "cot_condition"], graded=True)
    if acc.empty:
        st.info("No accuracy rows for the current selection.")
        return
    acc["Model"] = acc["model_id"].map(_short_model)
    acc["Family"] = acc["model_id"].map(lambda m: family_of.get(m, "other"))
    acc["cot_label"] = acc["cot_condition"].map(lambda c: COT_LABELS.get(c, c))
    fig = px.line(
        acc.sort_values("cot_condition"),
        x="cot_label",
        y="accuracy",
        color="Family",
        line_group="Model",
        markers=True,
        hover_name="Model",
        category_orders={"cot_label": [COT_LABELS[c] for c in rungs]},
        labels={"cot_label": "Reasoning condition", "accuracy": "Accuracy"},
        height=460,
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    _style_fig(fig)
    st.plotly_chart(fig, use_container_width=True)


def _rze_effort_accuracy(
    effort_agg: pd.DataFrame,
    acc_resp: pd.DataFrame,
    sel_models: list[str],
    family_of: dict[str, str],
    effort_label: str,
    panel_source: str,
) -> None:
    """Scatter of per-(model, condition) reasoning effort vs accuracy."""
    st.markdown("**Reasoning effort vs accuracy.** One point per model × condition.")
    acc = _accuracy_table(
        acc_resp[acc_resp["model_id"].isin(sel_models)],
        ["model_id", "cot_condition"],
        graded=True,
    )
    merged = (
        effort_agg[effort_agg["model_id"].isin(sel_models)]
        .merge(
            acc[["model_id", "cot_condition", "accuracy"]],
            on=["model_id", "cot_condition"],
            how="inner",
        )
        .dropna(subset=["effort_median", "accuracy"])
    )
    merged = merged[merged["effort_median"] > 0]
    if merged.empty:
        st.info(
            "No (effort, accuracy) points for this selection. Frontier No-CoT / "
            "CoT arms carry no reasoning-token count, so only the think and "
            "native-effort arms appear on the frontier panel."
        )
        return
    merged["Model"] = merged["model_id"].map(_short_model)
    merged["Family"] = merged["model_id"].map(lambda m: family_of.get(m, "other"))
    merged["Condition"] = merged["cot_condition"].map(lambda c: COT_LABELS.get(c, c))
    fig = px.scatter(
        merged,
        x="effort_median",
        y="accuracy",
        color="Family",
        symbol="Condition",
        hover_name="Model",
        hover_data={"n_items": True, "effort_median": ":.0f", "Family": False},
        labels={"effort_median": effort_label, "accuracy": "Accuracy"},
        height=460,
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    _style_fig(fig, xgrid=True)
    st.plotly_chart(fig, use_container_width=True)
    if panel_source == FRONTIER_SOURCE:
        st.caption(
            "Effort = provider-reported reasoning tokens (median per item). "
            "Gemini reports no reasoning-token count and so is absent here. For "
            "the no-trace models (Claude/GPT native-effort) this is the only "
            "window onto their reasoning, since the trace itself is not returned."
        )
    else:
        st.caption(
            "Effort = median reasoning length in words (local backends do not "
            "report a separate reasoning-token count). Not comparable to the "
            "frontier panel's provider token axis."
        )


def _gradient_table(
    disp: pd.DataFrame, pct_cols: list[str], dens_cols: list[str], red_cols: list[str]
) -> "pd.io.formats.style.Styler":
    """Styler: percentages + green density gradients + red 'worse-is-darker' cols."""
    fmt = {c: "{:.0%}" for c in pct_cols} | {c: "{:.1f}" for c in dens_cols}
    styler = disp.style.format(fmt)
    if dens_cols:
        styler = styler.background_gradient(cmap="Greens", subset=dens_cols)
    green_pct = [c for c in pct_cols if c not in red_cols]
    if green_pct:
        styler = styler.background_gradient(cmap="Blues", subset=green_pct)
    if red_cols:
        styler = styler.background_gradient(
            cmap="Reds", subset=red_cols, vmin=0.0, vmax=1.0
        )
    return styler


def _rze_feature_signature(features: pd.DataFrame, sel_models: list[str]) -> None:
    """Gradient information table of per-model reasoning-move densities + rates."""
    st.markdown(
        "**Reasoning-feature signature.** Length-normalised densities of the "
        "frozen-lexicon reasoning moves (see `src/16`), plus commit / truncation "
        "/ degeneration rates. Densities are descriptive, not value judgments; "
        "high `Necessity−` on invalid items is the counterexample-seeking move, "
        "high `Necessity+` is committing. The native-effort arm is excluded — its "
        "trace is a provider summary the lexicons cannot score."
    )
    trace = features[
        (features["cot_condition"] != "native_effort")
        & features["model_id"].isin(sel_models)
    ]
    if trace.empty:
        st.info("No trace-bearing generations for this selection.")
        return
    cot = _cot_radio(sorted(trace["cot_condition"].unique()), key="rze_sig_cot")
    agg = _reasoning_agg(trace[trace["cot_condition"] == cot], "reasoning_word_len")
    if agg.empty:
        st.info("No rows for this condition.")
        return
    dens = [c for c in _SIGNATURE_DENSITY_COLS if c in agg.columns]
    cols = [
        "model_id",
        "n_items",
        *dens,
        "commit_rate",
        "truncation_rate",
        "degenerate_rate",
    ]
    agg = agg.sort_values("necessity_negation_per_1k", ascending=False)
    disp = agg[cols].rename(columns={"model_id": "Model", **_SIGNATURE_LABELS})
    disp["Model"] = disp["Model"].map(_short_model)
    dens_labels = [_SIGNATURE_LABELS[c] for c in dens]
    styler = _gradient_table(
        disp,
        pct_cols=["Commit rate", "Truncated", "Degenerate"],
        dens_cols=dens_labels,
        red_cols=["Truncated", "Degenerate"],
    )
    st.dataframe(styler, hide_index=True, use_container_width=True)
    st.download_button(
        "Download signature CSV",
        data=agg.to_csv(index=False).encode("utf-8"),
        file_name=f"reasoning_signature_{cot}.csv",
        mime="text/csv",
        key="rze_sig_download",
    )


def _rze_locking_signature(
    features: pd.DataFrame, acc_resp: pd.DataFrame, sel_models: list[str]
) -> None:
    """H1 in the trace: necessity affirmation vs negation on invalid locking items."""
    st.markdown(
        "**H1 — Locking signature in the trace.** On the invalid *locking* circle "
        'items, `Necessity+` ("the circles **must** intersect") is the surface '
        'trace of committing to the lure; `Necessity−` ("not necessarily") is '
        "resisting it. Models toward the upper-left commit more; colour shows "
        "whether that costs accuracy on those very items."
    )
    trace = features[
        features["cot_condition"].isin(["cot", "think"])
        & features["model_id"].isin(sel_models)
    ]
    lock = trace[_invalid_mask(trace) & trace["is_locking"].eq(True)]
    if lock.empty:
        st.info("No invalid-locking trace rows for this selection.")
        return
    cot = _cot_radio(sorted(lock["cot_condition"].unique()), key="rze_lock_cot")
    lock = lock[lock["cot_condition"] == cot]
    grp = (
        lock.groupby("model_id")
        .agg(
            negate=("necessity_negation_per_1k", "mean"),
            affirm=("necessity_affirmation_per_1k", "mean"),
            n_items=("item_id", "nunique"),
        )
        .reset_index()
    )
    acc_items = acc_resp[
        _invalid_mask(acc_resp)
        & acc_resp["is_locking"].eq(True)
        & (acc_resp["cot_condition"] == cot)
    ]
    acc = _accuracy_table(acc_items, ["model_id"], graded=True)[
        ["model_id", "accuracy"]
    ]
    grp = grp.merge(acc, on="model_id", how="left")
    grp["Model"] = grp["model_id"].map(_short_model)
    fig = px.scatter(
        grp,
        x="negate",
        y="affirm",
        color="accuracy",
        hover_name="Model",
        hover_data={"n_items": True},
        color_continuous_scale=[[0.0, SYS_RED], [0.5, SYS_AMBER], [1.0, SYS_GREEN]],
        range_color=[0.0, 1.0],
        labels={
            "negate": "Necessity− /1k (resist)",
            "affirm": "Necessity+ /1k (commit)",
            "accuracy": "Acc. on these items",
        },
        height=440,
    )
    _style_fig(fig, xgrid=True)
    st.plotly_chart(fig, use_container_width=True)
    show = grp.sort_values("affirm", ascending=False)[
        ["Model", "negate", "affirm", "accuracy", "n_items"]
    ]
    st.dataframe(
        show.style.format(
            {"negate": "{:.1f}", "affirm": "{:.1f}", "accuracy": "{:.0%}"}
        ),
        hide_index=True,
        use_container_width=True,
    )


def _rze_truncation(effort_agg: pd.DataFrame, sel_models: list[str]) -> None:
    """Truncation / degeneration monitor by model × condition (all arms)."""
    st.markdown(
        "**Truncation & degeneration.** The share of generations cut off at the "
        "token cap (`Truncated`), stuck in a repetition loop (`Degenerate`), or "
        "empty/stub. A QC view: once the larger-`max_token` local reruns land, "
        "`Truncated` should fall for the models that were hitting the cap."
    )
    agg = effort_agg[effort_agg["model_id"].isin(sel_models)].copy()
    if agg.empty:
        st.info("No rows for this selection.")
        return
    agg["Model"] = agg["model_id"].map(_short_model)
    agg["Condition"] = agg["cot_condition"].map(lambda c: COT_LABELS.get(c, c))
    agg = agg.sort_values(["truncation_rate", "degenerate_rate"], ascending=False)
    disp = agg[
        [
            "Model",
            "Condition",
            "n_items",
            "truncation_rate",
            "degenerate_rate",
            "stub_rate",
        ]
    ].rename(columns=_SIGNATURE_LABELS)
    styler = disp.style.format(
        {"Truncated": "{:.0%}", "Degenerate": "{:.0%}", "Empty/stub": "{:.0%}"}
    ).background_gradient(
        cmap="Reds",
        subset=["Truncated", "Degenerate", "Empty/stub"],
        vmin=0.0,
        vmax=1.0,
    )
    st.dataframe(styler, hide_index=True, use_container_width=True)


def _tab_reasoning_effort(panel_source: str) -> None:
    """Reasoning & Effort: five sub-views over the src/16 features + accuracy."""
    st.subheader("Reasoning & Effort")
    _frontier_caption(panel_source)
    features = _load_reasoning_effort(panel_source)
    acc_resp = _load_effort_accuracy(panel_source)
    if features.empty:
        st.info(
            "No reasoning-feature table for this panel — run "
            "`python -m src.16_extract_reasoning_features` (and its frontier / "
            "native-effort variants)."
        )
        return
    family_of = dict(
        zip(load_model_metadata()["model_id"], load_model_metadata()["family"])
    )
    available = sorted(features["model_id"].dropna().unique())
    with st.expander("Filters & scope", expanded=False):
        sel_models = _model_subset_picker(available, "rzneff")
    if not sel_models:
        st.info("No models selected.")
        return
    effort_col, effort_label = _effort_metric(panel_source)
    effort_agg = _reasoning_agg(
        features[features["model_id"].isin(sel_models)], effort_col
    )
    t_ladder, t_effort, t_sig, t_lock, t_trunc = st.tabs(
        [
            "CoT ladder (H2)",
            "Effort vs accuracy",
            "Feature signature",
            "Locking signature (H1)",
            "Truncation & degeneration",
        ]
    )
    with t_ladder:
        _rze_cot_ladder(acc_resp, sel_models, family_of)
    with t_effort:
        _rze_effort_accuracy(
            effort_agg, acc_resp, sel_models, family_of, effort_label, panel_source
        )
    with t_sig:
        _rze_feature_signature(features, sel_models)
    with t_lock:
        _rze_locking_signature(features, acc_resp, sel_models)
    with t_trunc:
        _rze_truncation(effort_agg, sel_models)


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
    n_human = (
        int(src_counts.isin(["human_confirmed", "human_corrected"]).sum())
        if src_counts is not None
        else 0
    )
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
            _pill(
                "Dependent variable: automatic parser (no human overlay yet)", SYS_GRAY
            ),
            unsafe_allow_html=True,
        )

    filtered = _sidebar_filters(responses)

    # Public/hosted view: the supervisor-selected tabs. The Results Explorer is
    # included: it re-slices the Phase-1 analyses on any model subset, following
    # the Panel toggle (full re-slice on the local panel, a reduced view on the
    # frontier panel; its slow mixed-model fits stay button-gated, so tab load is
    # cheap). The parser/labelling workflows (Parse Audit, Reasoning Audit,
    # Reasoning Taxonomy, Item Browser) and the Figures gallery remain
    # local-only: they are the dashboard's only write paths.
    if public:
        # `filtered` already follows the Panel toggle (the sidebar cascade
        # applied it). Re-derive the same pin here for the tabs that bypass the
        # cascade and take the unfiltered table.
        panel_source = _panel_source(responses)
        resp_panel = responses
        resp_local = responses
        if "source" in responses.columns:
            resp_panel = responses[responses["source"] == panel_source]
            resp_local = responses[responses["source"] == DEFAULT_SOURCE]
        (
            tab_overview,
            tab_mo,
            tab_choice,
            tab_rze,
            tab_stats,
            tab_expl,
            tab_raw,
            tab_vis,
        ) = st.tabs(
            [
                "Overview",
                "Model Overview (Exp 2)",
                "Choice dist. (Exp 2)",
                "Reasoning & Effort",
                "Statistical Results",
                "Results Explorer",
                "Raw Inspector",
                "Vision (Exp 4)",
            ]
        )
        with tab_overview:
            _tab_overview(filtered, human_agg)
        with tab_mo:
            _tab_model_overview(filtered, stimuli)
        with tab_choice:
            _tab_exp2_choice(panel_source)
        with tab_rze:
            _tab_reasoning_effort(panel_source)
        with tab_stats:
            # P2: pinned to the local bucket regardless of the Panel toggle.
            # Every fit here is GLM-backed and takes log-parameter-count as a
            # covariate; frontier rows carry n_params_b=NaN, so the models
            # would either drop every hosted row or fit a covariate that does
            # not exist. A frontier GLM needs its own specification, not this
            # one pointed at other data.
            if panel_source != DEFAULT_SOURCE:
                st.info(
                    "Statistical Results are pinned to the **local** panel. The "
                    "fits take parameter count as a covariate, which hosted "
                    "models do not publish; the frontier tier needs its own "
                    "model specification rather than this one re-pointed."
                )
            _tab_statistics(resp_local, stimuli)
        with tab_expl:
            # Follows the Panel toggle: the local panel gets the full re-slice, the
            # frontier panel a reduced view (no size/regime/tuning question-panels).
            _tab_results_explorer(stimuli, panel_source)
        with tab_raw:
            _tab_raw(resp_panel)
        with tab_vis:
            _tab_vision()
        return

    (
        tab1,
        tab_mo,
        tab_choice,
        tab_rze,
        tab2,
        tab_rzn,
        tab_tax,
        tab3,
        tab4,
        tab_expl,
        tab5,
        tab6,
        tab7,
    ) = st.tabs(
        [
            "Overview",
            "Model Overview (Exp 2)",
            "Choice dist. (Exp 2)",
            "Reasoning & Effort",
            "Parse Audit",
            "Reasoning Audit",
            "Reasoning Taxonomy",
            "Item Browser",
            "Statistical Results",
            "Results Explorer",
            "Figures",
            "Raw Inspector",
            "Vision (Exp 4)",
        ]
    )
    with tab1:
        _tab_overview(filtered, human_agg)
    with tab_mo:
        _tab_model_overview(filtered, stimuli)
    with tab_choice:
        _tab_exp2_choice(_choice_tab_source(filtered))
    with tab_rze:
        _tab_reasoning_effort(_choice_tab_source(filtered))
    with tab2:
        _tab_parse_audit(filtered, stimuli)
    with tab_rzn:
        _tab_reasoning_audit(stimuli)
    with tab_tax:
        _tab_reasoning_taxonomy(stimuli)
    with tab3:
        _tab_item_browser(filtered, stimuli)
    with tab4:
        _tab_statistics(responses, stimuli)
    with tab_expl:
        _tab_results_explorer(stimuli, _choice_tab_source(filtered))
    with tab5:
        _tab_figures()
    with tab6:
        _tab_raw(responses)
    with tab7:
        _tab_vision()


if __name__ == "__main__":
    main()
