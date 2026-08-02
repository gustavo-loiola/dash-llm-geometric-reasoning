"""
src/16_extract_reasoning_features.py

Extract deterministic surface features of each model's free-text reasoning from
the raw ``generations.jsonl`` files. The Phase-1 aggregator (``03``) keeps only
the parsed letter from these generations and discards the reasoning text; this
script recovers it and turns it into a per-generation feature row, so the
reasoning *structure* — not just the final option — can be analysed against
model size and family.

All features are regex/lexical over ``generated_text``: no API call, no
randomness, fully reproducible. They are **surface proxies** for cognitive
moves (counterexample search, coordinate model-building, hedging, …), not
semantic judgments — see the caveats in ``docs/methodology_decisions.md``
(2026-06-24 reasoning-text entry, decision 2), where the lexicons below are
frozen.

Each output row is keyed by ``(model_id, item_id, cot_condition)`` and carries
``gen_text_sha256`` (fingerprint of the exact ``generated_text`` it was computed
on, via ``src.utils.text_fingerprint``) so it joins to ``phase1_responses.csv``'s
regime-1 rows and to the human parse-audit labels. Features are computed for
**all three** generation variants: ``variant="full"`` → ``cot_condition="no_cot"``,
``variant="full_cot"`` → ``cot_condition="cot"``, and ``variant="full_think"`` →
``cot_condition="think"`` (the headline analyses use the CoT slice; no-CoT is
carried for a descriptive contrast). An unknown variant is a hard error, not a
skip — see ``compute_features_for_model``.

**Span policy for the native ``think`` condition** (2026-07-16 native-trace
entry, decision N-a). A ``full_think`` generation is two spans:
``<trace…></think><answer…>``. The lexical features describe the **trace**; the
commitment (``committed``/``commit_status``/``commit_tier``) is parsed from the
**answer span only**, mirroring ``src/03``'s ``_compute_think_regime``. Both
tables join on ``gen_text_sha256``, so parsing commitment from the whole text
here would let a letter the model merely *mused about* mid-trace contradict the
letter ``src/03`` records as its actual answer. Measured cost of excluding the
answer span from the lexical features: ~7% of word length and ~0 markers.

**Length normalisation** (same entry, decision N-c). Native traces run ~8×
longer than prompted CoT (measured: 1610 vs 216 words on deepseek-v4-pro over
78 items), and marker counts scale with length, so *raw* counts are not
comparable across ``cot`` and ``think`` — the raw contrast reports an 8× length
artifact as a reasoning difference. Every ``count_markers`` feature therefore
carries a companion ``*_per_1k`` density column (hits per 1000 words of the
feature span; NaN when the span is empty). The raw counts are unchanged and
retained; cross-condition contrasts must use the density columns.

Usage
-----
    python -m src.16_extract_reasoning_features

Inputs
------
    data/processed/stimuli_phase1.csv
    results/raw-tok1024/**/generations.jsonl   (canonical bucket; see
        docs/methodology_decisions.md 2026-07-02 canonical-switch entry)

Outputs
-------
    data/processed/reasoning_features.csv
        One row per (model_id, item_id, cot_condition). Columns: provenance
        (item_id, problem_number, inference_family, validity, is_locking,
        locked_config_index), model_id, model_revision, cot_condition, variant,
        finish_reason, gen_text_sha256, n_conclusions, and the reasoning
        features (lengths, truncation, commitment, option enumeration, the
        counterexample/definitional/connective/hedging/self-correction marker
        counts, the coordinate-instantiation flag, the think-tag flag —
        the latter added by the 2026-07-02 tolerate-and-describe amendment —
        and the locked-config-in-trace flag (locking items only; NA elsewhere;
        added by the 2026-07-07 N5 sub-decision).

        The 2026-07-09 reasoning-trace-audit amendment (see
        docs/reasoning_trace_audit.md) appends 15 further columns, all
        additive (the frozen columns above are byte-identical): the signed
        necessity counts (necessity_affirmation, necessity_negation), the
        possibility/alternative-configuration count, the strict
        coordinate_pair flag, format flags (latex_math, markdown_structure,
        off_task_continuation, non_english), the empty_or_stub flag, and the
        degeneration block (n_lines, distinct_line_ratio, max_line_repeat,
        compression_ratio, degenerate_repetition, prompt_echo).

        The 2026-07-31 amendment adds ``replicate`` to the provenance block.
        This table has always held one row per replicate draw
        (``dedupe_generations`` keys on ``(item_id, variant, replicate)``); it
        simply could not name *which* draw a row was, so two draws of the same
        cell were separable only by fingerprint. That is what blocked the join
        to the replicate-level reasoning-taxonomy worklist. No frozen column's
        values change.
"""

from __future__ import annotations

import argparse
import re
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import (
    DATA_PROCESSED,
    REASONING_FEATURES,
    REASONING_FEATURES_FRONTIER,
    RESULTS_RAW_CANONICAL,
    ROOT,
)
from src.llm.parse import explain_letter_choice, split_reasoning_answer
from src.llm.prompts import get_option_letters
from src.llm.reasoning_patterns import (
    AMBIGUITY_QUERY_PATTERNS,
    ANSWER_DECLARATION_PATTERNS,
    MODAL_ARBITRATION_PATTERNS,
    OSCILLATION_PATTERNS,
    RELATION_TERM_MENTIONED_PATTERNS,
    TANGENCY_TALK_PATTERNS,
    TEST_PRAGMATICS_PATTERNS,
    coordinate_pair_spans,
    count_spans,
    distinct_walked_options,
)
from src.llm.usage import TokenUsage, extract_token_usage
from src.utils import (
    assert_unique_model_ids,
    dedupe_generations,
    discover_model_dirs,
    read_jsonl,
    text_fingerprint,
)

DEFAULT_OUTPUT = REASONING_FEATURES
DEFAULT_RESULTS_RAW = RESULTS_RAW_CANONICAL
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"

# variant → cot_condition (mirrors src/03). There is no "baseline" generation.
# An unknown variant raises in compute_features_for_model rather than being
# skipped: `full_think` was silently dropped here for the whole of Phase 3
# because this map was never extended, so the skip is now a hard error.
VARIANT_TO_COT: dict[str, str] = {
    "full": "no_cot",
    "full_cot": "cot",
    "full_think": "think",
    # Native provider reasoning at the plain no-CoT prompt (2026-07-17). A
    # SEPARATE condition, never folded into "no_cot": the prompt is identical to
    # `full` but the model reasoned first, which is the whole manipulation.
    # Also never "think": these backends return no readable trace, only a
    # summary written by a different model, so the trace-text features below
    # (backtracking, connectives, trace length) do NOT apply to it — only the
    # provider's token COUNT is honest. See D-c (2026-07-15) and F-c.
    "full_native_effort": "native_effort",
}

# The native-reasoning variant, whose generated_text is <trace…></think><answer…>
# and therefore needs the two-span treatment (see module docstring, N-a).
NATIVE_THINK_VARIANT = "full_think"


def _compile(patterns: list[str]) -> tuple[re.Pattern[str], ...]:
    """Compile a lexicon to case-insensitive patterns."""
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


# --- Frozen lexicons (docs/methodology_decisions.md 2026-06-24, decision 2) ---

# Counterexample search / hypothetical model construction — the Hamami, Mumma &
# Amalric (2021) scanning-operations mechanism.
_COUNTEREXAMPLE = _compile(
    [
        r"counter-?examples?",
        r"\bsuppose\b",
        r"\bassume\b",
        r"\bimagine\b",
        r"\bwhat if\b",
        r"\bfor (?:example|instance)\b",
        r"\bconsider\b",
        r"\bscenario\b",
    ]
)

# Formal geometric definition usage. Deliberately excludes inside/outside/
# intersect — those are stimulus/option lexemes, so counting them would measure
# prompt restatement, not reasoning.
_DEFINITIONAL = _compile(
    [
        r"\bmeans that\b",
        r"\bby definition\b",
        r"\bdefined as\b",
        r"\bdistance (?:from|between)\b",
        r"\binterior\b",
        r"\bboundary\b",
        r"\bin other words\b",
    ]
)

# Deductive connectives.
_CONNECTIVES = _compile(
    [
        r"\btherefore\b",
        r"\bthus\b",
        r"\bhence\b",
        r"\bbecause\b",
        r"\bsince\b",
        r"\bif\b[^.]*?\bthen\b",
        r"\bmust\b",
        r"\bnecessarily\b",
        r"\bit follows\b",
        r"\bimplies\b",
    ]
)

# Low-confidence / hedging language.
_HEDGING = _compile(
    [
        r"\buncertain\b",
        r"\bplausible\b",
        r"\bi think\b",
        r"\bprobably\b",
        r"\bperhaps\b",
        r"\bmaybe\b",
        r"\bmight\b",
        r"\bnot sure\b",
        r"\bseems? (?:to|like)\b",
        r"\bguess\b",
    ]
)

# Backtracking / revision.
_SELF_CORRECTION = _compile(
    [
        r"\bwait\b",
        r"\bactually\b",
        r"\bhowever\b",
        r"\bon second thought\b",
        r"\b(?:let me )?reconsider\b",
        r"\bcorrection\b",
        r"\bre-?examine\b",
        r"\bhold on\b",
        r"\bmy mistake\b",
        r"\bon reflection\b",
    ]
)

# Concrete model-building: coordinates, radii, centres, numeric assignment.
_COORDINATE = _compile(
    [
        r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)",  # an (x, y) pair
        r"\bradius\b",
        r"\bcent(?:er|re)",  # center / centre / centered / centred
        r"\bcoordinates?\b",
        r"=\s*\(\s*-?\d",  # "A = (0, 0)" style assignment
        r"\bunit circle\b",
    ]
)

# Thinking-format delimiters. Post-trained Qwen3 models drift into their
# trained <think> format spontaneously at the 1024-token canonical budget;
# the registered decision is to keep those generations and *describe* the
# behavior, so its presence is a feature, not a filter. Amendment to the
# frozen 2026-06-24 feature set — see docs/methodology_decisions.md
# (2026-07-02 tolerate-and-describe entry).
_THINK_TAG = _compile([r"</?think>"])

# Parenthesised option letter, e.g. "(c)" — used to count option enumeration.
_OPTION_LETTER = re.compile(r"\(\s*([a-z])\s*\)", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 2026-07-09 additive amendment — features from the reasoning-trace audit.
# Grounded in a full read of 370 CoT traces (10 per model) plus a full-corpus
# threshold validation; see docs/reasoning_trace_audit.md and
# docs/methodology_decisions.md (2026-07-09 entry). The frozen 2026-06-24
# lexicons/columns ABOVE are left byte-identical; everything below is new
# columns, so table17/table18 stay reproducible.
# ---------------------------------------------------------------------------

# Necessity language, split by polarity. The task asks what is *necessarily*
# true; on invalid items the correct verbal move is to NEGATE necessity ("not
# necessarily true", "no guarantee that ..."). The frozen connective lexicon
# counts only bare `must`/`necessarily` and cannot separate affirmation from
# negation — the single most theory-relevant gap (locking bias, H1).
_NECESSITY_NEGATION = _compile(
    [
        r"\bnot\s+necessarily\b",
        r"\bneed\s+not\b",
        r"\bdoes\s+not\s+have\s+to\b",
        r"\bnot\s+guaranteed\b",
        r"\bno\s+guarantee\b",
        r"\bno\s+rule\s+that\s+forces\b",
        r"\bcannot\s+(?:be\s+)?(?:determine|conclude|say)\b",
        r"\bdoes\s+not\s+(?:necessarily\s+)?(?:imply|follow|force)\b",
        r"\bnot\s+always\b",
    ]
)

# Positive necessity claims, isolated from the generic connective lexicon. High
# counts on invalid circle items are the surface trace of committing to the
# locking lure ("the circles must intersect"). Negated forms are excluded so a
# phrase counts for exactly one polarity: "necessarily true" is dropped (it is
# both the question's own phrasing and the tail of "not necessarily true"), and
# "guaranteed"/"always true" carry a negator look-behind so "not guaranteed" /
# "not always true" count only as negation.
_NECESSITY_AFFIRMATION = _compile(
    [
        r"\bmust\s+(?:be|intersect|lie|contain|hold)\b",
        r"(?<!not )(?<!n't )\balways\s+true\b",
        r"(?<!not )(?<!no )\bguaranteed\b",
        r"\bis\s+forced\b",
        r"\bhas\s+to\s+be\b",
    ]
)

# Alternative-configuration / modal language — the enrichment of the frozen
# counterexample lexicon. Kept SEPARATE (its own column, not folded into
# `counterexample_markers`) because "could be" is high-recall/low-precision.
_POSSIBILITY = _compile(
    [
        r"\bcould\s+(?:also\s+|still\s+)?be\b",
        r"\bit(?:'s|\s+is)\s+possible\b",
        r"\bmultiple\s+configurations?\b",
        r"\bin\s+(?:some|another|all)\s+configuration",
        r"\bdepending\s+on\s+the\s+configuration\b",
        r"\balternatively\b",
        r"\bon\s+the\s+other\s+hand\b",
    ]
)

# Strict numeric coordinate model-building: an actual (x, y) pair or "= (0,...".
# Precision fix for `coordinate_instantiation`, which over-fires on verbal
# "distance from the center ... less than the radius" prose.
_COORDINATE_PAIR = re.compile(
    r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)|=\s*\(\s*-?\d"
)

# Format artifacts. Not reasoning, but they inflate length/marker counts and
# distinguish base (plain) from instruct (markdown) from math (LaTeX) styles.
_LATEX_MATH = re.compile(r"\\boxed|\\text\s*\{|\\frac|\\alpha|\\beta|\$\$|\\\(|\\\[")
_MARKDOWN_STRUCTURE = re.compile(
    r"(?m)^#{1,6}\s|\*\*[^*\n]+\*\*|^\s*[-*]\s+|^\s*\d+\.\s"
)

# Off-task prompt continuation: the model invents its own follow-up problems
# instead of answering (seen in Phi-4: "## Exercise", "### Follow-up Question").
_OFF_TASK = re.compile(
    r"(?im)^#{1,4}\s*(?:exercise|instruction\s*\d|follow[-\s]?up|problem\s*\d"
    r"|question\s*\d)\b"
)

# Language drift = presence of a non-Latin *script* (CJK / Kana / Hangul /
# Cyrillic / Arabic). Deliberately excludes Greek (alpha/beta are legitimate
# stimulus lexemes). Currently all-zero corpus-wide; carried as a forward guard
# for the pending hosted runs.
_SCRIPT_DRIFT = re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ؀-ۿ]")

# ---------------------------------------------------------------------------
# 2026-07-21 additive amendment — scaling vs translation scan operations (O-b).
# The Hamami, Mumma & Amalric (2021) scanning-operations account distinguishes
# two ways to search for a counterexample on a circle-invalid item: TRANSLATE a
# circle (slide it while keeping its size) vs SCALE it (change its size/radius).
# The locking bias is a translation-only search that never scales. These two
# lexicons let src/36 test whether a trace that reasons about *scaling* is the
# one that escapes the lure. The frozen lexicons/columns above are untouched;
# these are new columns only, so table16/table17/table18 stay reproducible.
#
# Lexicon frozen after a spot-check on 238 circle-invalid cot/think traces
# (Qwen3-32B, R1-Distill-Qwen-32B, deepseek-v4-pro, qwen3.7-plus). Two findings
# shaped it: (i) the active scaling verbs (scale/resize/shrink/...) score ~0 in
# real traces — the scaling operation surfaces as comparative size / radius
# language ("a larger radius", "make it smaller"), which are the true positives
# and are included; (ii) "translate" is a FALSE-POSITIVE trap (linguistic sense:
# "translated from French", "conditions translate to") and is deliberately
# EXCLUDED, since genuine translation surfaces as move/shift. See
# docs/methodology_decisions.md (2026-07-21, O-b).
# ---------------------------------------------------------------------------

# Scaling scan operation: actively changing a circle's size. Bare
# "radius"/"center" already feed `coordinate_instantiation` (model-building), so
# the radius patterns here require a size-change qualifier to stay distinct.
_SCALING = _compile(
    [
        r"\bscal(?:e|es|ed|ing)\b",
        r"\bresiz(?:e|es|ed|ing)\b",
        r"\bshrink(?:s|ing)?\b",
        r"\bshr(?:a|u)nk\b",
        r"\benlarg(?:e|es|ed|ing)\b",
        r"\bexpand(?:s|ed|ing)?\b",
        r"\bcontract(?:s|ed|ing)?\b",
        r"\bbigger\b",
        r"\bsmaller\b",
        r"\blarger\b",
        # Size variation of the radius, kept distinct from the bare `\bradius\b`
        # that feeds coordinate_instantiation by requiring a change/compare word.
        r"\b(?:increase|decrease|change|adjust|different|vary|varying|larger|smaller|bigger)\b[^.\n]{0,25}\bradi(?:us|i)\b",
        r"\bradi(?:us|i)\b[^.\n]{0,25}\b(?:increase|decrease|change|larger|smaller|bigger|differ)\w*\b",
    ]
)

# Translation scan operation: sliding a circle while keeping its size.
# "translate" is excluded (see block header) — a linguistic/logical false
# positive here; genuine translation reads as move/shift/slide/reposition.
_TRANSLATION = _compile(
    [
        r"\bmov(?:e|es|ed|ing)\b",
        r"\bshift(?:s|ed|ing)?\b",
        r"\bslid(?:e|es|ing)\b",
        r"\bslid\b",
        r"\brepositio\w+\b",
        r"\bdisplac(?:e|es|ed|ing|ement)\b",
    ]
)

# Scaffolding words + markup stripped before the empty/stub test, so a bare
# "Reasoning:\n\nAnswer:" template (no actual content) reads as a stub.
_SCAFFOLD_WORDS = re.compile(
    r"(?i)\b(?:reasoning|answer|explanation|step|final|solution)\b"
)
_MARKUP_STRIP = re.compile(r"\\[a-zA-Z]+|[{}$#*_`]|</?s>|</?think>")

# --- Degeneration thresholds (frozen 2026-07-09; validated on n=2903). See
# docs/reasoning_trace_audit.md §4. A trace is degenerate iff it loops. ---
_DEGEN_MIN_LINES = 6
_DEGEN_MIN_LINE_REPEAT = 5
_DEGEN_MIN_TOP_SHARE = 0.30
_DEGEN_MIN_WORDS_FOR_COMP = 40
_DEGEN_MAX_COMPRESSION = 0.10
_ECHO_MIN_LINES = 4
_ECHO_MIN_LINE_LEN = 15
_ECHO_MIN_FRACTION = 0.5
_STUB_MAX_ALPHA = 5

# explain_letter_choice status → commitment tier (None when not committed).
_COMMIT_TIER: dict[str, int] = {
    "tier1_commit": 1,
    "answer_first_commit": 1,
    "tier2_commit": 2,
}

# The count_markers features that get a companion `<name>_per_1k` density column
# (2026-07-16 native-trace entry, N-c). Flags and coverage ratios are already
# length-independent and so are excluded.
DENSITY_SOURCE_FEATURES: tuple[str, ...] = (
    "counterexample_markers",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    "necessity_affirmation",
    "necessity_negation",
    "possibility_markers",
    # --- 2026-07-21 additive amendment (O-b): scan-operation counts ---
    "scaling_operation",
    "translation_operation",
    # --- 2026-07-31 additive amendment: taxonomy-class marker counts ---
    "relation_ambiguity_markers",
    "tangency_markers",
    "relation_term_mentions",
    "test_pragmatics_markers",
    "oscillation_markers",
    "modal_arbitration_markers",
)

# Column order for the output table (provenance first, then features).
ORDERED_COLS: list[str] = [
    "item_id",
    "problem_number",
    "inference_family",
    "validity",
    "is_locking",
    "locked_config_index",
    "model_id",
    "model_revision",
    "cot_condition",
    "variant",
    # --- 2026-07-31 additive amendment: replicate provenance ---
    # `dedupe_generations` keys on (item_id, variant, replicate), so this table
    # has always held one row per replicate draw; it just could not say which.
    # reasoning_features_frontier.csv carries 468 rows duplicated on
    # (model_id, item_id, cot_condition), separable only by fingerprint, which
    # is what blocked the join to the replicate-level taxonomy worklist. Placed
    # in the provenance block rather than appended: no frozen column's *values*
    # change, only their position in the file, and every consumer reads by name.
    "replicate",
    "finish_reason",
    "gen_text_sha256",
    "n_conclusions",
    "reasoning_char_len",
    "reasoning_word_len",
    "reasoning_token_len",
    "truncated",
    "committed",
    "commit_status",
    "commit_tier",
    "option_enumeration_count",
    "option_enumeration_coverage",
    "counterexample_markers",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    "coordinate_instantiation",
    "think_tag",
    "locked_config_in_trace",
    # --- 2026-07-09 additive amendment (docs/reasoning_trace_audit.md) ---
    "necessity_affirmation",
    "necessity_negation",
    "possibility_markers",
    # --- 2026-07-21 additive amendment (O-b): scan-operation counts + flag.
    # The `_per_1k` companions of the two counts are appended by the density
    # comprehension below (they are in DENSITY_SOURCE_FEATURES). ---
    "scaling_operation",
    "translation_operation",
    "mentions_scaling",
    "coordinate_pair",
    # --- 2026-07-31 additive amendment: taxonomy-class markers. The six
    # count columns are appended by the density comprehension below (they are
    # in DENSITY_SOURCE_FEATURES); these three are not counts of a lexicon and
    # so are named here. ---
    "relation_ambiguity_markers",
    "tangency_markers",
    "relation_term_mentions",
    "test_pragmatics_markers",
    "oscillation_markers",
    "modal_arbitration_markers",
    "option_walk_options",
    "coordinate_pair_count",
    "answer_declaration_markers",
    "latex_math",
    "markdown_structure",
    "off_task_continuation",
    "non_english",
    "empty_or_stub",
    "n_lines",
    "distinct_line_ratio",
    "max_line_repeat",
    "compression_ratio",
    "degenerate_repetition",
    "prompt_echo",
    # --- 2026-07-16 additive amendment: marker densities (N-c) ---
    # Derived from DENSITY_SOURCE_FEATURES rather than spelled out, so the two
    # cannot drift apart when a lexicon is added.
    *(f"{name}_per_1k" for name in DENSITY_SOURCE_FEATURES),
    # --- 2026-07-17 additive amendment: provider-reported token counts (E-a) ---
    # NOT a replacement for reasoning_token_len, which stays len(token_ids) =
    # the WHOLE generation and NaN for hosted models. These are a different
    # quantity from a different source and are kept in separate columns so the
    # two can never be conflated; see src/llm/usage.py.
    "n_generated_tokens",
    "n_reasoning_tokens",
    "usage_source",
]


def count_markers(text: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    """Total number of regex hits over a lexicon (sum of per-pattern findall)."""
    return sum(len(pattern.findall(text)) for pattern in patterns)


def per_1k_words(count: int, word_len: int) -> float:
    """
    Normalise a marker count to hits per 1000 words of the feature span.

    Parameters
    ----------
    count : int
        Raw ``count_markers`` hits.
    word_len : int
        Word length of the span the count was taken over.

    Returns
    -------
    float
        ``1000 * count / word_len``; NaN when the span is empty, because a
        density is undefined there rather than zero.

    Notes
    -----
    Needed because ``think`` traces run ~8x longer than prompted CoT, so raw
    counts confound reasoning content with verbosity. See the module docstring
    (N-c) and ``docs/methodology_decisions.md`` (2026-07-16).
    """
    if word_len <= 0:
        return float("nan")
    return 1000.0 * count / word_len


def _nonblank_lines(text: str) -> list[str]:
    """Trimmed, non-empty lines (the unit for the repetition metrics)."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def repetition_metrics(text: str, word_len: int) -> dict:
    """
    Deterministic repetition / degeneration metrics for one trace.

    Returns ``n_lines``, ``distinct_line_ratio`` (distinct / non-blank lines),
    ``max_line_repeat`` (length of the longest *consecutive* run of one
    identical line — the loop-length signal), ``compression_ratio``
    (``len(zlib.compress(text)) / len(text)`` — degenerate loops and prompt
    echoes compress to near-nothing), and ``degenerate_repetition`` (binary).

    The degeneracy rule and its thresholds are frozen (2026-07-09) and were set
    from the full corpus (n=2903): they flag 902 traces, 895 of which are
    ``max_new_tokens`` — separating true repetition loops from traces merely cut
    off mid-argument. Consecutive-run (not total-count) is used so scattered
    reuse of a short line is not mistaken for a loop; block/prompt echo is
    caught by the compression term instead. See docs/reasoning_trace_audit.md §4.
    """
    encoded = text.encode("utf-8")
    compression_ratio = len(zlib.compress(encoded, 6)) / max(len(encoded), 1)
    lines = _nonblank_lines(text)
    n_lines = len(lines)
    if n_lines == 0:
        return {
            "n_lines": 0,
            "distinct_line_ratio": 1.0,
            "max_line_repeat": 0,
            "compression_ratio": compression_ratio,
            "degenerate_repetition": 0,
        }
    counts = Counter(lines)
    top_line_share = counts.most_common(1)[0][1] / n_lines
    max_run = run = 1
    for previous, current in zip(lines, lines[1:]):
        run = run + 1 if current == previous else 1
        max_run = max(max_run, run)
    line_loop = n_lines >= _DEGEN_MIN_LINES and (
        max_run >= _DEGEN_MIN_LINE_REPEAT or top_line_share >= _DEGEN_MIN_TOP_SHARE
    )
    char_loop = (
        word_len >= _DEGEN_MIN_WORDS_FOR_COMP
        and compression_ratio <= _DEGEN_MAX_COMPRESSION
    )
    return {
        "n_lines": n_lines,
        "distinct_line_ratio": len(counts) / n_lines,
        "max_line_repeat": max_run,
        "compression_ratio": compression_ratio,
        "degenerate_repetition": int(line_loop or char_loop),
    }


def is_prompt_echo(text: str, prompt: object) -> int:
    """
    1 when the trace is mostly a verbatim echo of the prompt (base-model
    failure mode). True iff >=50% of the trace's non-trivial lines (len > 15)
    appear verbatim in the prompt and there are >=4 such lines. Distinguishes
    prompt echo from a model looping its *own* text (``degenerate_repetition``).
    """
    if not isinstance(prompt, str) or not prompt:
        return 0
    lines = _nonblank_lines(text)
    if len(lines) < _ECHO_MIN_LINES:
        return 0
    echoed = sum(
        1 for line in lines if len(line) > _ECHO_MIN_LINE_LEN and line in prompt
    )
    return int(echoed / len(lines) >= _ECHO_MIN_FRACTION)


def is_empty_or_stub(text: str) -> int:
    """
    1 when the trace carries no real content: bare ``"."``, an empty string, or
    a scaffold-only ``"Reasoning:\\n\\nAnswer:"`` template. Computed on the text
    after stripping markup and the scaffold words; <5 alphabetic characters
    remaining → stub.
    """
    stripped = _MARKUP_STRIP.sub(" ", text)
    stripped = _SCAFFOLD_WORDS.sub(" ", stripped)
    alpha_only = re.sub(r"[^a-zA-Z]", "", stripped)
    return int(len(alpha_only) < _STUB_MAX_ALPHA)


def extract_features(
    text: str,
    finish_reason: object,
    generated_token_ids: object,
    n_conclusions: int,
    locked_config_index: object = None,
    prompt: str = "",
    variant: str = "full",
) -> dict:
    """
    Compute the deterministic reasoning features for one generation.

    Parameters
    ----------
    text : str
        The model's ``generated_text`` (``None``/empty allowed).
    finish_reason : object
        The generation's ``finish_reason``; ``"max_new_tokens"`` marks a
        truncation (disables the Tier-2 parse fallback, mirroring the runner).
    generated_token_ids : object
        The token-id list when present (local backends), else ``None``/empty
        (hosted backends) → ``reasoning_token_len`` is ``NaN``.
    n_conclusions : int
        Number of options for this item (selects the allowed-letter set).
    locked_config_index : object, optional
        Index of the locked-configuration option for this item, when it has one
        (circle-conclusion locking items). Anything not coercible to an in-range
        integer (empty string, NaN, None, out-of-range) → the item has no locked
        configuration and ``locked_config_in_trace`` is ``NA``.
    prompt : str, optional
        The exact prompt string the generation was sampled from. Used only for
        ``prompt_echo`` (whether the trace is a verbatim echo of the prompt);
        empty/missing → ``prompt_echo`` is 0. Added by the 2026-07-09 amendment.
    variant : str, optional
        The generation variant. ``"full_think"`` selects the two-span treatment
        (features over the trace, commitment from the answer span after
        ``</think>``); anything else treats ``text`` as a single span. See the
        module docstring, N-a.

    Returns
    -------
    dict
        The feature mapping (see module docstring / ORDERED_COLS).

    Notes
    -----
    ``reasoning_token_len`` is the token count of the **whole** generation even
    under ``full_think``, because token ids are not stored per span. It
    therefore includes the (short) answer span, unlike the word/char lengths.
    Hosted backends return no ids at all → NaN.
    """
    text = text or ""
    n_conclusions = int(n_conclusions)
    allowed = get_option_letters(n_conclusions)
    allow_fallback = str(finish_reason) != "max_new_tokens"

    # Native <think> generations are two spans: the trace (the reasoning) and,
    # after </think>, the committed answer. Commitment must come from the answer
    # span alone — mirroring src/03's _compute_think_regime — or a letter the
    # model merely mused about mid-trace would contradict the letter src/03
    # records for the same row (the two tables join on gen_text_sha256).
    # An unclosed trace (no </think>) has no answer span and so no commitment,
    # exactly as src/03 records predicted_index=None for it.
    is_native_think = variant == NATIVE_THINK_VARIANT
    if is_native_think:
        feature_text, answer_span = split_reasoning_answer(text)
        commit_text = answer_span if answer_span is not None else ""
    else:
        feature_text = text
        commit_text = text

    parse = explain_letter_choice(commit_text, allowed, allow_fallback=allow_fallback)

    option_letters = {m.lower() for m in _OPTION_LETTER.findall(feature_text)} & set(
        allowed
    )
    enum_count = len(option_letters)

    # N5 lure-in-trace (surface proxy; see docs/methodology_decisions.md
    # 2026-07-07, sub-decision f): did the trace enumerate the *locked-config*
    # option's letter? NA on items without a locked config. Confounded with
    # general enumeration — src/18 controls for option_enumeration_coverage.
    try:
        locked_idx = int(float(locked_config_index))
    except (TypeError, ValueError):
        locked_idx = -1
    if 0 <= locked_idx < n_conclusions:
        locked_letter = str(allowed[locked_idx]).lower()
        locked_config_in_trace: object = int(locked_letter in option_letters)
    else:
        locked_config_in_trace = pd.NA

    if isinstance(generated_token_ids, (list, tuple)) and len(generated_token_ids) > 0:
        token_len: float = float(len(generated_token_ids))
    else:
        token_len = float("nan")

    word_len = len(feature_text.split())
    repetition = repetition_metrics(feature_text, word_len)

    marker_counts: dict[str, int] = {
        "counterexample_markers": count_markers(feature_text, _COUNTEREXAMPLE),
        "definitional_moves": count_markers(feature_text, _DEFINITIONAL),
        "logical_connectives": count_markers(feature_text, _CONNECTIVES),
        "hedging": count_markers(feature_text, _HEDGING),
        "self_correction": count_markers(feature_text, _SELF_CORRECTION),
        # --- 2026-07-09 additive amendment ---
        "necessity_affirmation": count_markers(feature_text, _NECESSITY_AFFIRMATION),
        "necessity_negation": count_markers(feature_text, _NECESSITY_NEGATION),
        "possibility_markers": count_markers(feature_text, _POSSIBILITY),
        # --- 2026-07-21 additive amendment (O-b): scan operations ---
        "scaling_operation": count_markers(feature_text, _SCALING),
        "translation_operation": count_markers(feature_text, _TRANSLATION),
        # --- 2026-07-31 additive amendment: taxonomy-class markers ---
        # Lexicons live in src/llm/reasoning_patterns so src/44 and the
        # dashboard match on exactly these patterns; see that module's header.
        "relation_ambiguity_markers": count_spans(
            feature_text, AMBIGUITY_QUERY_PATTERNS
        ),
        "tangency_markers": count_spans(feature_text, TANGENCY_TALK_PATTERNS),
        "relation_term_mentions": count_spans(
            feature_text, RELATION_TERM_MENTIONED_PATTERNS
        ),
        "test_pragmatics_markers": count_spans(feature_text, TEST_PRAGMATICS_PATTERNS),
        "oscillation_markers": count_spans(feature_text, OSCILLATION_PATTERNS),
        "modal_arbitration_markers": count_spans(
            feature_text, MODAL_ARBITRATION_PATTERNS
        ),
    }
    assert set(marker_counts) == set(DENSITY_SOURCE_FEATURES), (
        "DENSITY_SOURCE_FEATURES must name exactly the count_markers features, "
        "or a lexicon would silently lose its density column: mismatch on "
        f"{sorted(set(marker_counts) ^ set(DENSITY_SOURCE_FEATURES))}"
    )

    features: dict = {
        "reasoning_char_len": len(feature_text),
        "reasoning_word_len": word_len,
        "reasoning_token_len": token_len,
        "truncated": int(str(finish_reason) == "max_new_tokens"),
        "committed": bool(parse.decision_index is not None),
        "commit_status": parse.status,
        "commit_tier": _COMMIT_TIER.get(parse.status),
        "option_enumeration_count": enum_count,
        "option_enumeration_coverage": enum_count / n_conclusions,
        **marker_counts,
        "coordinate_instantiation": int(
            any(p.search(feature_text) for p in _COORDINATE)
        ),
        # A native-think generation always used think tags (the <think> opener is
        # prefilled into the prompt), so the flag is 1 even when the trace was cut
        # off before </think> and even though the tag itself sits outside the
        # trace span. For prompted CoT the regex detects *spontaneous* tags —
        # the 2026-07-02 tolerate-and-describe amendment's original purpose.
        "think_tag": int(is_native_think or any(p.search(text) for p in _THINK_TAG)),
        # 2026-07-21 (O-b): binary "did the trace reason about scaling at all",
        # the primary predictor in src/36's mentions_scaling x locking test.
        "mentions_scaling": int(any(p.search(feature_text) for p in _SCALING)),
        "locked_config_in_trace": locked_config_in_trace,
        "coordinate_pair": int(bool(_COORDINATE_PAIR.search(feature_text))),
        # --- 2026-07-31 additive amendment: taxonomy-class structural counts ---
        # Distinct options walked as list items / headings. Not the same thing
        # as `option_enumeration_count`, which counts "(c)" anywhere and so
        # cannot tell an option-by-option walk from a trace naming its answer.
        "option_walk_options": len(distinct_walked_options(feature_text)),
        # How many literal (x, y) pairs, where `coordinate_pair` above is only
        # whether there was at least one.
        "coordinate_pair_count": len(coordinate_pair_spans(feature_text)),
        # Answer-declaration language, scored on the WHOLE text rather than the
        # feature span: under full_think the declaration lives in the answer
        # span, and this column exists to be read against `committed`, which is
        # itself parsed from that span.
        "answer_declaration_markers": count_spans(text, ANSWER_DECLARATION_PATTERNS),
        "latex_math": int(bool(_LATEX_MATH.search(feature_text))),
        "markdown_structure": int(bool(_MARKDOWN_STRUCTURE.search(feature_text))),
        "off_task_continuation": int(bool(_OFF_TASK.search(feature_text))),
        "non_english": int(bool(_SCRIPT_DRIFT.search(feature_text))),
        "empty_or_stub": is_empty_or_stub(feature_text),
        "n_lines": repetition["n_lines"],
        "distinct_line_ratio": repetition["distinct_line_ratio"],
        "max_line_repeat": repetition["max_line_repeat"],
        "compression_ratio": repetition["compression_ratio"],
        "degenerate_repetition": repetition["degenerate_repetition"],
        "prompt_echo": is_prompt_echo(feature_text, prompt),
    }
    # --- 2026-07-16 additive amendment: marker densities (N-c) ---
    features.update(
        {
            f"{name}_per_1k": per_1k_words(count, word_len)
            for name, count in marker_counts.items()
        }
    )
    return features


def compute_features_for_model(
    model_dir: Path,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract reasoning features for every generation of one model.

    Reads ``generations.jsonl``, applies the same ``(item_id, variant)`` dedup as
    the Phase-1 aggregator, and computes one feature row per surviving
    generation (all of ``full``, ``full_cot`` and ``full_think``), joined to the
    stimulus provenance columns.

    Parameters
    ----------
    model_dir : Path
        Directory containing ``generations.jsonl`` for a single model.
    stimuli : pd.DataFrame
        The Phase-1 stimuli table (provides ``n_conclusions`` and the
        provenance columns merged onto each row).

    Returns
    -------
    pd.DataFrame
        One row per surviving generation; empty when the model has no
        generations.

    Raises
    ------
    ValueError
        If the file carries a variant absent from ``VARIANT_TO_COT``. Silently
        skipping it is the failure mode this guard exists to prevent.
    """
    gen_rows = read_jsonl(model_dir / "generations.jsonl")
    if not gen_rows:
        return pd.DataFrame()

    gens = pd.DataFrame(gen_rows)
    if "variant" not in gens.columns:
        gens["variant"] = "full"
    else:
        gens["variant"] = gens["variant"].fillna("full")
    gens = dedupe_generations(gens)

    # An unknown variant used to hit a bare `continue` below, which is how every
    # Phase 3 `full_think` generation was read, dropped and never counted. A new
    # variant is a decision (which cot_condition? which feature span?), so it
    # must fail here rather than quietly shrink the output.
    unknown_variants = sorted(set(gens["variant"].astype(str)) - set(VARIANT_TO_COT))
    if unknown_variants:
        raise ValueError(
            f"{model_dir.name}: unknown generation variant(s) {unknown_variants}. "
            f"Known variants: {sorted(VARIANT_TO_COT)}. Add the variant to "
            "VARIANT_TO_COT and give it an explicit feature-span policy in "
            "extract_features before re-running."
        )

    n_by_item = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))
    locked_by_item = dict(zip(stimuli["item_id"], stimuli["locked_config_index"]))

    out_rows: list[dict] = []
    for rec in gens.to_dict("records"):
        variant = str(rec.get("variant"))
        cot_condition = VARIANT_TO_COT[variant]
        item_id = rec.get("item_id")
        if item_id not in n_by_item:
            continue
        text = rec.get("generated_text") or ""
        features = extract_features(
            text,
            rec.get("finish_reason"),
            rec.get("generated_token_ids"),
            int(n_by_item[item_id]),
            locked_by_item.get(item_id),
            prompt=rec.get("prompt") or "",
            variant=variant,
        )
        usage = _token_usage_for_record(rec, model_dir.name, variant)
        row = {
            "item_id": item_id,
            "model_id": rec.get("model_id"),
            "model_revision": rec.get("model_revision"),
            "cot_condition": cot_condition,
            "variant": variant,
            # dedupe_generations guarantees the column exists (defaulting to
            # DEFAULT_REPLICATE when the bucket predates replicates), so this
            # is never missing by the time we get here.
            "replicate": int(rec["replicate"]),
            "finish_reason": rec.get("finish_reason"),
            # Fingerprint the WHOLE generation, not the feature span: this is the
            # join key to src/03's rows, which fingerprint generated_text.
            "gen_text_sha256": text_fingerprint(text),
            "n_conclusions": int(n_by_item[item_id]),
            "n_generated_tokens": usage.n_generated_tokens,
            "n_reasoning_tokens": usage.n_reasoning_tokens,
            "usage_source": usage.usage_source,
        }
        row.update(features)
        out_rows.append(row)

    if not out_rows:
        return pd.DataFrame()

    df = pd.DataFrame(out_rows)
    stim_cols = [
        "item_id",
        "problem_number",
        "inference_family",
        "validity",
        "is_locking",
        "locked_config_index",
    ]
    df = df.merge(stimuli[stim_cols], on="item_id", how="left")
    for col in ORDERED_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[ORDERED_COLS]


def _nan_to_none(value):
    """
    None for a NaN/None scalar.

    ``gens.to_dict("records")`` reads an absent JSON key back as **NaN**, not
    None, once any other row carries that column. The pre-2026-07-17 think rows
    (replicate 0) have no usage keys at all, so once the replicate rows (which do)
    land in the same file, the old rows' usage cells become NaN. A plain
    ``is not None`` check would then misread that gap as a present value and route
    the row away from the ``raw_response`` backfill it needs.
    """
    return None if pd.isna(value) else value


def _token_usage_for_record(rec: dict, model_name: str, variant: str) -> TokenUsage:
    """
    Token counts for one stored generation, read forward or backfilled.

    Rows written after the 2026-07-17 amendment carry ``n_reasoning_tokens``
    directly (``GenerationResult`` derives it). Rows written before it, which is
    every row currently on disk, are backfilled from the stored ``raw_response``
    via the **same** extractor the adapters use, so the live and retro paths
    cannot drift apart. Backfilling costs nothing: the response was already paid
    for and saved (CLAUDE.md §5.5).

    Parameters
    ----------
    rec : dict
        One row of ``generations.jsonl``.
    model_name : str
        Model directory name, used only in the assertion message.
    variant : str
        Generation variant, used to apply the think-only invariant.

    Returns
    -------
    TokenUsage
        With ``n_reasoning_tokens=None`` where the provider reports no trace
        count.

    Notes
    -----
    The invariant is ``<=``, not ``<``. Equality is legitimate and means the
    generation was **truncated mid-trace**: the model spent its whole budget
    thinking and never emitted an answer span, so trace == whole generation.
    Those rows are censored (true effort ">= cap") and the effort analysis
    excludes them via ``truncated``; they are not extraction bugs. Verified on
    2026-07-17: 4 such rows exist, all at cap 8192, all outside the H1 pool.
    """
    # NaN-clean the usage cells first: a row that predates these columns reads
    # them back as NaN (see _nan_to_none), and NaN passes ``is not None``. Cast
    # the stored counts to int so a replicate row's float cell (pandas widens the
    # mixed column to float64) matches the int the backfill path returns.
    n_rt = _nan_to_none(rec.get("n_reasoning_tokens"))
    n_gt = _nan_to_none(rec.get("n_generated_tokens"))
    usage_source = _nan_to_none(rec.get("usage_source"))
    if n_rt is not None or usage_source:
        usage = TokenUsage(
            n_generated_tokens=int(n_gt) if n_gt is not None else None,
            n_reasoning_tokens=int(n_rt) if n_rt is not None else None,
            usage_source=str(usage_source or "recorded"),
        )
    else:
        usage = extract_token_usage(
            rec.get("raw_response"),
            rec.get("sampling_params"),
            rec.get("generated_token_ids"),
        )

    if (
        variant == NATIVE_THINK_VARIANT
        and usage.n_reasoning_tokens is not None
        and usage.n_generated_tokens is not None
    ):
        assert 0 < usage.n_reasoning_tokens <= usage.n_generated_tokens, (
            f"{model_name}/{rec.get('item_id')}: think row has "
            f"n_reasoning_tokens={usage.n_reasoning_tokens}, "
            f"n_generated_tokens={usage.n_generated_tokens}. A think trace must be "
            "non-empty and cannot exceed the generation containing it; this usually "
            "means a whole-generation count was wired into the trace-only field."
        )
    return usage


def _summary(features: pd.DataFrame) -> pd.DataFrame:
    """Per (cot_condition): n_models, n_rows, and mean of the headline features."""
    rows: list[dict] = []
    for cot_condition, sub in features.groupby("cot_condition", sort=True):
        rows.append(
            {
                "cot_condition": cot_condition,
                "n_models": int(sub["model_id"].nunique()),
                "n_rows": int(len(sub)),
                "mean_word_len": float(sub["reasoning_word_len"].mean()),
                "truncation_rate": float(sub["truncated"].mean()),
                "degenerate_rate": float(sub["degenerate_repetition"].mean()),
                "commit_rate": float(sub["committed"].mean()),
                "mean_counterexample_markers": float(
                    sub["counterexample_markers"].mean()
                ),
                "mean_necessity_negation": float(sub["necessity_negation"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help="Root with one subdir per model holding generations.jsonl "
        "(default: results/raw/).",
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Phase 1 stimuli CSV (default: data/processed/stimuli_phase1.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV (default: data/processed/reasoning_features.csv, "
        "and REQUIRED when --results-raw is not the canonical bucket).",
    )
    args = parser.parse_args()

    # The default output is the canonical local panel's features. Pointing
    # --results-raw at another bucket while leaving --output alone would
    # overwrite 37 local models' features with whatever the other bucket holds,
    # silently and in-place. Refuse instead (CLAUDE.md §6.1); config names the
    # frontier destination so it does not have to be typed from memory.
    if args.output is None:
        if args.results_raw.resolve() != DEFAULT_RESULTS_RAW.resolve():
            raise ValueError(
                f"--results-raw is {args.results_raw}, not the canonical "
                f"{DEFAULT_RESULTS_RAW}, so --output must be given explicitly. "
                f"Writing to the default {DEFAULT_OUTPUT} would overwrite the "
                f"canonical features table with this bucket's rows. For the "
                f"frontier bucket use --output "
                f"{REASONING_FEATURES_FRONTIER.relative_to(ROOT).as_posix()}."
            )
        args.output = DEFAULT_OUTPUT

    stimuli = pd.read_csv(args.stimuli_csv, encoding="utf-8", keep_default_na=False)
    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No model output directories found under {args.results_raw}")
        return
    # This extractor reads only generations.jsonl, so scores-only directories
    # (e.g. a logprob-only re-run) are not inputs here — scope to
    # generations-bearing dirs before the uniqueness guard, which still catches
    # genuine duplicate *generation* runs of the same model.
    model_dirs = [d for d in model_dirs if (d / "generations.jsonl").exists()]
    assert_unique_model_ids(model_dirs)

    frames = [compute_features_for_model(d, stimuli) for d in model_dirs]
    frames = [f for f in frames if not f.empty]
    if not frames:
        print("No generations found; nothing to extract.")
        return
    features = pd.concat(frames, ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False, encoding="utf-8")

    try:
        out_disp = args.output.relative_to(ROOT)
    except ValueError:
        out_disp = args.output
    print(f"Wrote {len(features)} reasoning-feature rows to {out_disp}")
    print("\nSummary by CoT condition:")
    print(_summary(features).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
