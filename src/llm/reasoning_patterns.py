"""
src/llm/reasoning_patterns.py

Span-returning detectors for the reasoning-taxonomy classes, shared by
``src/16_extract_reasoning_features.py`` (which emits their counts as feature
columns), ``src/44_classify_reasoning_patterns.py`` (which turns them into class
assignments) and ``scripts/dashboard.py`` (which highlights the spans they
matched). One definition, three consumers: re-declaring a pattern in any of the
three would let the extractor, the classifier and the audit view disagree about
what fired, which is the failure mode this module exists to prevent.

Where the patterns come from
----------------------------
Not from introspection. Every lexicon here was written against the **dev split**
of the 403 traces the analyst panel labelled in ``reasoning_taxonomy_labels.csv``,
by reading the verbatim excerpts the analysts cited for each class
(``docs/reasoning_taxonomy.md`` §2). The held-out third was never inspected while
writing them; ``src/44`` scores it once. Excerpts that motivated each lexicon are
locked as test cases in ``tests/test_reasoning_patterns.py``.

Why every detector returns spans
--------------------------------
A class assignment a reviewer cannot check is not auditable, and the whole point
of replacing the LLM analyst with rules is that the rules can be overruled. So a
detector never returns a bare count: it returns the character ranges that fired,
which the dashboard renders through the same ``_highlight_spans_html`` path that
already shows ``src/16`` lexicon hits and ``src/42``'s verified analyst quotes.
Counting is a convenience on top (:func:`count_spans`), never the primitive.

What these detectors are not
----------------------------
Surface proxies, like every lexicon in ``src/16``. ``relation_semantics`` fires
on a trace that *talks about* what "intersects" means; it cannot see a trace
whose answer silently turns on the same ambiguity without saying so. That gap is
measured, not assumed away: see the per-class recall in
``results/tables/table47_class_rule_validation.csv``.
"""

from __future__ import annotations

import re

Span = tuple[int, int]

#: Geometric relation terms whose reading the models argue about. Kept as one
#: alternation because every relation lexicon below needs it inline.
RELATION_TERM = (
    r"(?:intersect(?:s|ed|ing|ion)?|inside|outside|contain(?:s|ed|ment)?|tangent)"
)


def compile_lexicon(patterns: list[str]) -> tuple[re.Pattern[str], ...]:
    """
    Compile a lexicon to case-insensitive patterns.

    Parameters
    ----------
    patterns : list of str
        Regular-expression sources.

    Returns
    -------
    tuple of re.Pattern
        Compiled with ``re.IGNORECASE``, in the order given.
    """
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


# ---------------------------------------------------------------------------
# relation_semantics — the answer turns on which reading of a relation term the
# model adopts. The single most error-diagnostic class (+0.326 error-vs-control)
# and the one with no pre-existing src/16 signal at all.
# ---------------------------------------------------------------------------

#: Metalinguistic language: the model interrogating what a term means, rather
#: than using it. High precision on the dev split (0.68 on its own); this is the
#: detector doing most of the work for the class.
AMBIGUITY_QUERY = [
    r"\bis\s+ambiguous\b",
    r"\bambiguity\b",
    r"\bdepends?\s+(?:on|upon)\s+(?:the\s+)?"
    r"(?:interpretation|meaning|definition|reading|sense)\b",
    r"\bhinges?\s+on\s+(?:whether|what|the)\b",
    # The relation term need not follow "definition of" immediately: models
    # write `the definition of "circle" and "intersect"`, so a short gap is
    # allowed. Bounded and non-greedy, and stopped at a sentence end, so it
    # cannot reach across into an unrelated clause.
    r"\b(?:the\s+)?(?:definition|meaning|interpretation|reading)\s+of\s+"
    r"[^.\n]{0,40}?" + RELATION_TERM,
    r"\bwhat\s+(?:does|do)\s+[\"“'*]*" + RELATION_TERM,
    r"\bwhether\s+[\"“'*]*" + RELATION_TERM + r"[\"”'*]*\s+"
    r"(?:includes?|means?|allows?|covers?)",
    # "Interpretation 1: ... Interpretation 2: ..." — the model enumerating
    # readings explicitly, which is the clearest possible instance of the class.
    r"\binterpretation\s*[12]\s*[:.]",
    r"\bin\s+the\s+(?:strict|broad|narrow|crossing|usual|typical|weak|strong)\s+sense\b",
    r"\bstandard\s+(?:mathematical\s+)?(?:terminology|english|usage|convention)\b",
    r"\bcommon\s+geometric\s+terminology\b",
    # The circle-vs-disk distinction, which is this task's specific ambiguity.
    r"\b(?:circumference|boundary|curve)s?\s+or\s+(?:the\s+)?(?:disk|interior)",
    r"\b(?:disk|interior)s?\s+or\s+(?:the\s+)?(?:circumference|boundary|curve)",
    r"\bcould\s+mean\b",
    r"\bmight\s+(?:mean|be\s+interpreted)\b",
    r"\b(?:usually|typically|often|generally)\s+(?:means?|refers?\s+to|implies)\b",
    r"\bin\s+this\s+context\b[^.\n]{0,40}\bmean",
    r"\b(?:boundary|limiting|edge)\s+case\b",
]

#: Tangency language. Tangency is where every reading of "intersects" and
#: "inside" comes apart on this stimulus set, so sustained tangency talk is the
#: class showing up without the metalinguistic vocabulary. Requires two or more
#: hits to fire (see :data:`TANGENCY_MIN_HITS`): a single passing mention of a
#: tangent circle is not an argument about what the relation term covers.
TANGENCY_TALK = [
    r"\btangen(?:t|cy|tial(?:ly)?)\b",
    r"\btouch(?:es|ing)?\s+(?:only\s+)?at\b",
]

#: A relation term in quotes or bold — the model mentioning the word rather than
#: using it. Carried as its own lexicon for the dashboard and the feature count,
#: but deliberately NOT part of the class predicate: on the dev split it dropped
#: precision from 0.68 to 0.51 for four points of recall, because models quote
#: option text constantly without arguing about it.
RELATION_TERM_MENTIONED = [
    r"[\"“”'*]{1,2}\s*" + RELATION_TERM + r"\s*[\"“”'*]{1,2}",
]

TANGENCY_MIN_HITS = 2


# ---------------------------------------------------------------------------
# test_pragmatics — the model reasoning about the test rather than the geometry:
# what a well-designed question would ask, what a similar remembered problem
# did, whether a premise would be redundant under a candidate answer.
# ---------------------------------------------------------------------------

TEST_PRAGMATICS = [
    # Appeal to remembered problems.
    r"\bsearch(?:ing)?\s+(?:my\s+|our\s+)?memory\b",
    r"\b(?:recall|remember)\s+a\s+similar\b",
    r"\bsimilar\s+(?:known\s+|standardi[sz]ed\s+)?(?:problem|question)s?\b",
    r"\bclassic\s+problem\b",
    # Appeal to test convention.
    r"\btest\s+questions?\b",
    r"\bstandardi[sz]ed\s+test\b",
    r"\bmath(?:s)?\s+competition\b",
    r"\b(?:logic|geometry)\s+(?:puzzle|test|problem)s?\b[^.\n]{0,60}"
    r"\b(?:usually|typically|standard|designed)\b",
    r"\b(?:well-designed|poor(?:ly)?\s+(?:designed)?)\s+(?:test|problem|question)\b",
    # Scare quotes are common here: `it would be a "trick" question`.
    r"\btrick\W{0,4}question\b",
    r"\bred\s+herring\b",
    r"\bmore\s+standard\s+for\s+this\s+type\b",
    r"\bin\s+such\s+(?:logic\s+)?problems\b",
    r"\bthese\s+problems\b[^.\n]{0,40}\b(?:usually|typically)\b",
    # The unused-premise heuristic: "if the answer were (c), premise A would be
    # pointless, and a test would not include a pointless premise".
    r"\btoo\s+trivial\b",
    r"\bproblem\s+is\s+trivial\b",
    r"\btrivial\s+(?:answer|question)\b",
    r"\bredundant\s+information\b",
    r"\bintended\s+(?:answer|interpretation|reading)\b",
    r"\b(?:distract|red[- ]herring)\w*\b",
    r"\bwould\s+be\s+(?:completely\s+)?(?:irrelevant|unnecessary)\b",
    # "the information about A ... is completely irrelevant". The generic
    # pattern above needs "would be"; this one accepts the indicative but
    # requires the subject to be a premise, so it cannot fire on a model calling
    # some geometric fact irrelevant to its derivation.
    r"\b(?:information|premise|condition|fact|detail|clue|hypothesis)\b"
    r"[^.\n]{0,60}\b(?:is|are|would\s+be|becomes?)\s+"
    r"(?:completely\s+|entirely\s+|totally\s+)?"
    r"(?:irrelevant|unnecessary|redundant|pointless)\b",
]

#: Two hits, not one. A single "test question" is often the model restating the
#: task; two independent appeals are the reasoning move. Dev: one hit gives
#: P=0.44, two gives P=0.63 for one point of recall.
TEST_PRAGMATICS_MIN_HITS = 2


# ---------------------------------------------------------------------------
# commitment_oscillation — the model commits, reopens, and cannot terminate.
# ---------------------------------------------------------------------------

OSCILLATION = [
    # Admitting the oscillation.
    r"\b(?:keep|kept)\s+(?:going\s+back\s+and\s+forth|changing\s+my\s+mind)\b",
    r"\b(?:been|being)\s+going\s+back\s+and\s+forth\b",
    r"\bgo(?:ing)?\s+back\s+and\s+forth\b",
    r"\bone\s+more\s+time\b",
    r"\bfrom\s+scratch\b",
    # The self-addressed stop that the trace then ignores. The most striking
    # instances in the corpus: "OK, I'm going with (e). FINAL ANSWER. No more
    # changes." followed by several thousand more words.
    r"\bno\s+more\s+(?:changes|reconsideration|second[- ]guessing)\b",
    r"\bfinal\s+answer\b[^.\n]{0,20}\bno\s+more\b",
    r"\bstick\s+with\s+it\b",
    r"\b(?:spent|wasted)\s+(?:way\s+)?too\s+(?:long|much\s+time)\b",
    r"\bgo\s+with\s+my\s+gut\b",
    r"\bmake\s+a\s+(?:final\s+)?decision\b",
    r"\bsettle\s+this\s+definitively\b",
    r"\blet\s+me\s+just\s+(?:decide|choose|go\s+with)\b",
]


# ---------------------------------------------------------------------------
# modal — necessity / possibility arbitration, which is what the task actually
# asks for ("which of these is NECESSARILY the case").
# ---------------------------------------------------------------------------

#: Whole modal *phrases* rather than the bare `must` / `necessarily` counted by
#: src/16's frozen connective lexicon. Dev: phrases beat the raw necessity
#: counts (F1 0.447 vs 0.400), because bare necessity words appear in every
#: trace — the question's own wording contains "necessarily".
MODAL_ARBITRATION = [
    r"\bpossible\s+but\s+not\s+necessary\b",
    r"\bnot\s+necessarily\s+true\b",
    r"\bpossible\b[^.\n]{0,30}\bnot\s+guaranteed\b",
    r"\bmust\s+be\s+true\b",
    r"\bnecessarily\s+(?:true|the\s+case)\b",
    r"\bcould\s+be\s+(?:true|false)\b[^.\n]{0,40}\bbut\b",
]

MODAL_MIN_HITS = 3


# ---------------------------------------------------------------------------
# Structural detectors (not lexicons).
# ---------------------------------------------------------------------------

#: An option letter introduced as a list item or heading: the surface form of an
#: option-by-option walk. Anchored to line starts on purpose — src/16's
#: `option_enumeration_count` counts "(c)" anywhere and so cannot tell a walk
#: from a trace that merely names its answer, which is why that column does not
#: separate case_analysis at all (dev median 4 in-class vs 4 out-of-class).
OPTION_WALK = re.compile(r"(?im)^[\s>*_#-]{0,6}(?:\*\*)?(?:option\s+)?\(([a-e])\)")

OPTION_WALK_MIN_OPTIONS = 3

#: A literal numeric coordinate pair. Stricter than src/16's
#: `coordinate_instantiation`, which fires on the word "radius".
COORDINATE_PAIR = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)")

#: Language declaring an answer. Used with the parser's verdict to detect the
#: answer/trace mismatch: text that states a conclusion while ``src/03``
#: recorded no letter.
ANSWER_DECLARATION = [
    r"\b(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)\s+(?:is|would\s+be|must\s+be)\b",
    r"\btherefore,?\s+(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)\b",
    r"\bi(?:'| a)m\s+going\s+with\b",
    r"\bmy\s+(?:final\s+)?answer\b",
    r"\bfinal\s+answer\b",
    r"\bnone\s+of\s+(?:the\s+above|options?|them)\b",
    r"\\boxed\s*\{",
    r"(?m)^\s*\*{0,2}\(\s*[a-e]\s*\)",
]


# --- compiled forms, the ones consumers import ------------------------------

AMBIGUITY_QUERY_PATTERNS = compile_lexicon(AMBIGUITY_QUERY)
TANGENCY_TALK_PATTERNS = compile_lexicon(TANGENCY_TALK)
RELATION_TERM_MENTIONED_PATTERNS = compile_lexicon(RELATION_TERM_MENTIONED)
TEST_PRAGMATICS_PATTERNS = compile_lexicon(TEST_PRAGMATICS)
OSCILLATION_PATTERNS = compile_lexicon(OSCILLATION)
MODAL_ARBITRATION_PATTERNS = compile_lexicon(MODAL_ARBITRATION)
ANSWER_DECLARATION_PATTERNS = compile_lexicon(ANSWER_DECLARATION)


# ---------------------------------------------------------------------------
# Span primitives
# ---------------------------------------------------------------------------


def find_spans(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[Span]:
    """
    Character spans every pattern in ``patterns`` matches in ``text``.

    Parameters
    ----------
    text : str
        Text to search. ``None`` is treated as empty.
    patterns : tuple of re.Pattern
        A compiled lexicon.

    Returns
    -------
    list of (int, int)
        Half-open ``(start, end)`` ranges, de-duplicated and sorted by start.
        Two patterns matching the same range contribute one span, so a count of
        spans is a count of *positions in the text*, not of pattern hits.
    """
    if not text:
        return []
    return sorted(
        {match.span() for pattern in patterns for match in pattern.finditer(text)}
    )


def count_spans(text: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    """Number of distinct spans ``patterns`` matches in ``text``."""
    return len(find_spans(text, patterns))


def near(
    anchor_spans: list[Span],
    context_spans: list[Span],
    window: int = 90,
) -> list[Span]:
    """
    The anchor spans that have a context span starting within ``window`` chars.

    Used for predicates that are about *proximity* rather than mere
    co-occurrence: a quoted relation term next to a meaning verb is a
    metalinguistic move, whereas the same two things a thousand characters apart
    are two unrelated sentences.

    Parameters
    ----------
    anchor_spans, context_spans : list of (int, int)
        As returned by :func:`find_spans`.
    window : int, optional
        Maximum absolute distance between the two spans' start offsets.

    Returns
    -------
    list of (int, int)
        The subset of ``anchor_spans`` that qualified, order preserved.

    Raises
    ------
    ValueError
        If ``window`` is negative.
    """
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    if not anchor_spans or not context_spans:
        return []
    starts = [start for start, _ in context_spans]
    return [
        (start, end)
        for start, end in anchor_spans
        if any(abs(start - other) <= window for other in starts)
    ]


def distinct_walked_options(text: str) -> set[str]:
    """
    The distinct option letters introduced as a list item or heading in ``text``.

    Parameters
    ----------
    text : str
        Text to search. ``None`` is treated as empty.

    Returns
    -------
    set of str
        Lowercased letters, e.g. ``{"a", "b", "c"}``.
    """
    if not text:
        return set()
    return {match.group(1).lower() for match in OPTION_WALK.finditer(text)}


def option_walk_spans(text: str) -> list[Span]:
    """Character spans of the line-anchored option markers in ``text``."""
    if not text:
        return []
    return sorted({match.span() for match in OPTION_WALK.finditer(text)})


def coordinate_pair_spans(text: str) -> list[Span]:
    """Character spans of the literal numeric coordinate pairs in ``text``."""
    if not text:
        return []
    return sorted({match.span() for match in COORDINATE_PAIR.finditer(text)})
