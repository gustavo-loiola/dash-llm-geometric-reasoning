"""
src/llm/parse.py

Parse free-text model responses (regime 1: verbalized forced choice) into
a single letter-choice index. The parser is deliberately strict —
ambiguous or unrecognized responses return ``None`` and are counted as
missing at the runner level (see ``docs/methodology_decisions.md``,
parse-failure threshold).

Three-tier matching, commitment signals prioritized over enumeration:

- **Tier 1a (explicit commitment)** — strong indicators of a final choice:
  ``"(the) answer is X"`` / ``"Answer: X"`` / ``"the answer is option X"``,
  the combined ``"the answer is: X"`` form (literal ``:`` after ``is``) and
  its markdown-wrapped variant ``"answer is:\\n\\n**(c) ..."`` (both emitted
  by Pixtral-12B), ``"(the) final answer is X"``, ``"I choose X"`` /
  ``"I pick X"`` / ``"I select X"``, ``"choice is X"`` / ``"choice: X"``,
  ``"(X) is correct"`` / ``"X is the answer"``, ``"**X**"``
  (markdown emphasis around a single letter), and the LaTeX
  ``\\boxed{...}`` answer marker — including the parenthesized
  ``\\boxed{(d)}`` form models emit after ``"The final answer is:"``, as
  well as ``\\(\\boxed{\\text{c}}\\)`` and bare ``\\boxed{c}``.
- **Tier 1b (answer-first)** — consulted only if Tier 1a is empty: the
  response *opens* with the chosen option, e.g.
  ``"(d) None of the above ...\\n\\nExplanation: ..."``. This is a
  commitment (the model leads with its answer), so — like Tier 1a — it is
  honored even when the Tier-2 fallback is disabled on truncation. It
  ranks below Tier 1a, so a response that opens with ``(d)`` but then
  concludes ``\\boxed{a}`` resolves to ``a``.
- **Tier 2 (fallback)** — only consulted if Tiers 1a/1b find nothing AND
  the generation was not truncated: parenthesized ``(X)``, letter-paren
  ``X)``, ``"option X"``, and bare letter as the entire response.

The tiering matters in practice: instruction-tuned models often
spontaneously emit a chain-of-thought enumeration of options like
``"1. **Option (a): ..."`` before committing. Without the commitment
tiers, the parser would interpret the enumeration label as the answer
(false positive on truncated CoT). With them, the model's terminal
commitment (Tier 1a) or answer-first lead (Tier 1b) wins; a truncated CoT
with multiple enumeration labels visible and no commitment returns
``None`` — which is the honest verdict. Tier 1b is anchored to the very
start of the response (``\\A``), so a *mid-text* enumeration label like
``"1. **Option (a):"`` can never trigger it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Tier 1: commitment markers. Strong indicators of a final answer choice.
_COMMITMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "the answer is X" / "answer is X" / "Answer: X" /
    # "the answer is option X" / "the correct answer is X". The
    # ``(?:is\s*:?|:)`` group also accepts the combined "is:" form, so
    # "the correct answer is:\n(e)" parses (the literal ":" after "is"
    # would otherwise block letter capture); the optional ``\**`` skips a
    # markdown-emphasised option, so "answer is:\n\n**(c)" parses too.
    # Both forms are emitted by Pixtral-12B (2026-06-22 vision smoke).
    re.compile(
        r"\banswer\s*(?:is\s*:?|:)\s*\**\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "the final answer is X" / "Final answer: X" / "Final answer X" /
    # "final answer is: X" / markdown-wrapped "final answer: **(c)".
    re.compile(
        r"\bfinal\s+answer\s*(?:is\s*:?|:)?\s*\**\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "I choose X" / "I pick X" / "I select X"
    re.compile(
        r"\bI\s+(?:choose|pick|select)\s+(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "choice is X" / "choice: X" / "choice is: X" / "choice: **(c)"
    re.compile(
        r"\bchoice\s*(?:is\s*:?|:)\s*\**\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "(X) is correct" / "X is correct" / "X is the answer" /
    # "X is the correct answer"
    re.compile(
        r"\(?\s*([a-zA-Z])\s*\)?\s+is\s+(?:correct|the\s+(?:correct\s+)?answer)\b",
        re.IGNORECASE,
    ),
    # "**X**" markdown emphasis around a single letter — often used for
    # the final committed answer in CoT-style responses.
    re.compile(r"\*\*\s*([a-zA-Z])\s*\*\*"),
    # LaTeX \boxed{...} answer marker, e.g. "\(\boxed{\text{c}}\)",
    # "\boxed{c}", or the parenthesized "The final answer is: $\boxed{(d)}$"
    # form. Instruction-tuned reasoning models emit this as their terminal
    # committed answer. The optional \text{...} wrapper and the optional "("
    # before the letter are both accepted; the bare \boxed{c} form too.
    re.compile(r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?\(?\s*([a-zA-Z])\b"),
)

# Tier 1b: answer-first. The response OPENS with the chosen option — a
# parenthesized letter "(X)" as the very first non-whitespace token, followed
# by the option text (e.g. "(d) None of the above ...\n\nExplanation: ..."). The
# \A anchor is what makes this safe to honor under truncation: the commitment
# sits at position 0, so a max_new_tokens cutoff at the END cannot undermine it,
# and a mid-text enumeration label ("1. **Option (a):") can never match. Only the
# parenthesized form is promoted; a bare leading "(c)" with no following text
# stays a Tier-2 signal. See docs/methodology_decisions.md (2026-06-09 entry).
_ANSWER_FIRST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\A\s*\(\s*([a-zA-Z])\s*\)\s+\S"),
)

# Tier 2: weaker signals. Only consulted if Tier 1 finds nothing.
_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Parenthesized letter: (c), ( C )
    re.compile(r"\(\s*([a-zA-Z])\s*\)"),
    # Letter then close-paren ("c)" at line/text start or after whitespace).
    re.compile(r"(?:^|\s)([a-zA-Z])\s*\)"),
    # "option X" anywhere in the text.
    re.compile(r"\boption\s+\(?\s*([a-zA-Z])\b\)?", re.IGNORECASE),
    # Bare letter as the entire response.
    re.compile(r"^\s*([a-zA-Z])\s*[.)!?]?\s*$"),
)


def parse_letter_choice(
    text: str,
    allowed_letters: list[str],
    *,
    allow_fallback: bool = True,
) -> int | None:
    """
    Extract a single letter choice from a free-text model response.

    Parameters
    ----------
    text : str
        The model's free-form generated response.
    allowed_letters : list[str]
        The letters that count as valid choices, in the order they appear
        in the prompt (e.g. ``["a", "b", "c", "d", "e"]``). The returned
        integer is an index into this list.
    allow_fallback : bool, keyword-only, default True
        If ``False``, only the commitment tiers (Tier 1a explicit markers
        and Tier 1b answer-first) are consulted; the Tier 2 fallback
        (parenthesized letter, ``option X``, bare letter) is skipped
        entirely. The runner passes ``False`` when the underlying
        generation hit ``max_new_tokens`` — on truncated chain-of-thought
        outputs, Tier 2 systematically misfires on the first enumeration
        label (``(a)`` from ``"Option (a):"``) before the model reaches
        its commitment. Tier 1b is unaffected: it is anchored to the start
        of the response, so it is honored under truncation. See
        ``docs/methodology_decisions.md`` (2026-05-28 and 2026-06-09 entries).

    Returns
    -------
    int | None
        Index into ``allowed_letters`` of the chosen option, or ``None``
        if the response is ambiguous (two or more distinct allowed letters
        matched within Tier 1a) or unparseable (no allowed letter detected
        in any consulted tier).

    Raises
    ------
    ValueError
        If ``allowed_letters`` is empty.

    Notes
    -----
    Three-tier matching. Tier 1a (explicit commitment markers) wins
    whenever it fires: exactly one allowed letter is the answer; two or
    more distinct allowed letters give ``None`` (conflicting commitments,
    no lower tier is consulted to break the tie). When Tier 1a is empty,
    Tier 1b (answer-first: the response opens with ``"(X) ..."``) is
    consulted; both commitment tiers are checked regardless of
    ``allow_fallback``. Only when Tiers 1a/1b are both empty *and*
    ``allow_fallback=True`` does the function fall back to Tier 2
    (enumeration markers, bare letter).

    Lowercasing is applied to both the text matches and
    ``allowed_letters`` before comparison, so ``"(C)"`` parses against
    ``["a", "b", "c"]`` just as ``"(c)"`` does. Letters in ``text`` that
    are not in ``allowed_letters`` are ignored even when they would match
    a pattern.
    """
    if not allowed_letters:
        raise ValueError("allowed_letters must be non-empty")

    allowed_lower_to_index: dict[str, int] = {
        letter.lower(): i for i, letter in enumerate(allowed_letters)
    }
    allowed_set = set(allowed_lower_to_index.keys())

    # Tier 1a: explicit commitment markers win whenever they fire.
    commitment: set[str] = set()
    for pattern in _COMMITMENT_PATTERNS:
        commitment |= {match.lower() for match in pattern.findall(text)}
    commitment_in_allowed = commitment & allowed_set
    if len(commitment_in_allowed) == 1:
        return allowed_lower_to_index[next(iter(commitment_in_allowed))]
    if len(commitment_in_allowed) > 1:
        return None  # conflicting commitments → ambiguous

    # Tier 1b: answer-first. Consulted only when Tier 1a is empty, and — like
    # Tier 1a — BEFORE the allow_fallback gate, so an opening "(d) ..." survives
    # truncation. The \A-anchored pattern yields at most one letter.
    answer_first: set[str] = set()
    for pattern in _ANSWER_FIRST_PATTERNS:
        answer_first |= {match.lower() for match in pattern.findall(text)}
    answer_first_in_allowed = answer_first & allowed_set
    if len(answer_first_in_allowed) == 1:
        return allowed_lower_to_index[next(iter(answer_first_in_allowed))]

    if not allow_fallback:
        return None

    # Tiers 1a/1b empty: fall back to Tier 2 (enumeration markers, bare letter).
    tier2: set[str] = set()
    for pattern in _FALLBACK_PATTERNS:
        tier2 |= {match.lower() for match in pattern.findall(text)}
    tier2_in_allowed = tier2 & allowed_set
    if len(tier2_in_allowed) == 1:
        return allowed_lower_to_index[next(iter(tier2_in_allowed))]
    return None


# ─── Parser introspection (for auditing parse coherence) ──────────────────────
#
# ``explain_letter_choice`` reproduces ``parse_letter_choice`` exactly — same
# regex tuples, same three-tier logic — but additionally records *which* tier and
# pattern fired and the character span of every hit. It exists so a reviewer can
# verify, at a glance, that a stored ``parsed_letter`` is coherent with the text
# the model actually produced (rather than re-reading the whole generation).
# It does NOT re-implement the parser; the decision it reports is guaranteed by
# ``tests/test_parse.py`` to match ``parse_letter_choice`` on the same inputs.

# Human-readable verdict per ``ParseTrace.status`` value. Single source of truth
# so the dashboard and any report use identical wording.
PARSE_STATUS_LABELS: dict[str, str] = {
    "tier1_commit": "Committed (Tier 1a marker)",
    "tier1_ambiguous": "Ambiguous — conflicting Tier-1a commitments",
    "answer_first_commit": "Committed (Tier 1b — response opens with the option)",
    "fallback_suppressed": "Unparsed — Tiers 1a/1b empty, fallback disabled (truncation)",
    "tier2_commit": "Parsed via fallback (Tier 2 marker)",
    "tier2_ambiguous": "Ambiguous — multiple Tier-2 markers",
    "no_match": "Unparsed — no allowed letter found",
}


@dataclass(frozen=True)
class ParseMatch:
    """
    One regex hit inside a model response, with its character span.

    Attributes
    ----------
    letter : str
        The matched letter, lowercased.
    start, end : int
        Character span of the matched letter (regex group 1) in the
        original ``text`` — suitable for slicing or highlighting.
    tier : int
        1 if the hit came from a commitment pattern (Tier 1a explicit marker
        or Tier 1b answer-first — both survive truncation), 2 if from a
        Tier-2 fallback pattern.
    in_allowed : bool
        Whether ``letter`` is one of the allowed option letters for the item.
        Hits outside the allowed set are recorded but never drive the verdict.
    decisive : bool
        Whether this hit's letter is the one the parser ultimately returned.
    """

    letter: str
    start: int
    end: int
    tier: int
    in_allowed: bool
    decisive: bool


@dataclass(frozen=True)
class ParseTrace:
    """
    A full explanation of how :func:`parse_letter_choice` reached its verdict.

    Attributes
    ----------
    decision_index : int | None
        The returned index into ``allowed_letters`` (identical to
        :func:`parse_letter_choice` on the same inputs), or ``None``.
    decision_letter : str | None
        The decided letter (lowercased), or ``None`` when unparsed/ambiguous.
    status : str
        One of the keys of :data:`PARSE_STATUS_LABELS`, describing *why* the
        verdict came out as it did.
    tier1_allowed, answer_first_allowed, tier2_allowed : tuple[str, ...]
        The distinct allowed letters found in each tier, each populated only
        when the parser actually consulted that tier (mirroring the
        short-circuit): ``answer_first_allowed`` only when Tier 1a was empty,
        ``tier2_allowed`` only when Tiers 1a/1b were empty and fallback was
        permitted. ``answer_first_allowed`` holds at most one letter (the
        pattern is anchored to the start of the response).
    matches : tuple[ParseMatch, ...]
        Every regex hit (all consulted tiers, both in- and out-of-allowed),
        sorted by span start, for highlighting the text.
    allow_fallback : bool
        The fallback setting used (the runner passes ``False`` on
        ``max_new_tokens`` truncation).
    """

    decision_index: int | None
    decision_letter: str | None
    status: str
    tier1_allowed: tuple[str, ...]
    answer_first_allowed: tuple[str, ...]
    tier2_allowed: tuple[str, ...]
    matches: tuple[ParseMatch, ...]
    allow_fallback: bool


def _collect_hits(
    text: str,
    patterns: tuple[re.Pattern[str], ...],
    tier: int,
) -> list[tuple[str, int, int, int]]:
    """Return ``(letter_lower, start, end, tier)`` for every group-1 hit."""
    hits: list[tuple[str, int, int, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            start, end = match.span(1)
            hits.append((match.group(1).lower(), start, end, tier))
    return hits


def explain_letter_choice(
    text: str,
    allowed_letters: list[str],
    *,
    allow_fallback: bool = True,
) -> ParseTrace:
    """
    Explain how :func:`parse_letter_choice` parses ``text``.

    The verdict (``decision_index``) is guaranteed to equal
    ``parse_letter_choice(text, allowed_letters, allow_fallback=...)`` — the
    two share the same regex tuples and three-tier logic. This function adds the
    provenance the bare parser discards: which tier and span produced the
    answer, and which competing letters (if any) were present.

    Parameters
    ----------
    text : str
        The model's free-form generated response.
    allowed_letters : list[str]
        Valid option letters in prompt order (e.g. ``["a", "b", "c", "d", "e"]``).
    allow_fallback : bool, keyword-only, default True
        Mirror of the parser argument. Pass ``finish_reason != "max_new_tokens"``
        to reproduce the runner's stored decision.

    Returns
    -------
    ParseTrace
        The verdict plus full match provenance.

    Raises
    ------
    ValueError
        If ``allowed_letters`` is empty.
    """
    if not allowed_letters:
        raise ValueError("allowed_letters must be non-empty")

    allowed_lower_to_index: dict[str, int] = {
        letter.lower(): i for i, letter in enumerate(allowed_letters)
    }
    allowed_set = set(allowed_lower_to_index.keys())

    tier1_hits = _collect_hits(text, _COMMITMENT_PATTERNS, tier=1)
    tier1_allowed = sorted({h[0] for h in tier1_hits} & allowed_set)

    answer_first_hits: list[tuple[str, int, int, int]] = []
    answer_first_allowed: list[str] = []
    tier2_hits: list[tuple[str, int, int, int]] = []
    tier2_allowed: list[str] = []
    decision_letter: str | None = None

    if len(tier1_allowed) == 1:
        status = "tier1_commit"
        decision_letter = tier1_allowed[0]
    elif len(tier1_allowed) > 1:
        status = "tier1_ambiguous"
    else:
        # Tier 1b (answer-first) is consulted only when Tier 1a is empty, and
        # BEFORE the allow_fallback gate — exactly as parse_letter_choice does.
        answer_first_hits = _collect_hits(text, _ANSWER_FIRST_PATTERNS, tier=1)
        answer_first_allowed = sorted({h[0] for h in answer_first_hits} & allowed_set)
        if len(answer_first_allowed) == 1:
            status = "answer_first_commit"
            decision_letter = answer_first_allowed[0]
        elif not allow_fallback:
            status = "fallback_suppressed"
        else:
            # Tier 2 is consulted only here — exactly as parse_letter_choice does.
            tier2_hits = _collect_hits(text, _FALLBACK_PATTERNS, tier=2)
            tier2_allowed = sorted({h[0] for h in tier2_hits} & allowed_set)
            if len(tier2_allowed) == 1:
                status = "tier2_commit"
                decision_letter = tier2_allowed[0]
            elif len(tier2_allowed) > 1:
                status = "tier2_ambiguous"
            else:
                status = "no_match"

    decision_index = (
        allowed_lower_to_index[decision_letter] if decision_letter is not None else None
    )
    decisive_tier = {
        "tier1_commit": 1,
        "answer_first_commit": 1,
        "tier2_commit": 2,
    }.get(status)

    matches = tuple(
        ParseMatch(
            letter=letter,
            start=start,
            end=end,
            tier=tier,
            in_allowed=letter in allowed_set,
            decisive=(
                decision_letter is not None
                and letter == decision_letter
                and tier == decisive_tier
            ),
        )
        for letter, start, end, tier in sorted(
            tier1_hits + answer_first_hits + tier2_hits, key=lambda h: (h[1], h[2])
        )
    )

    return ParseTrace(
        decision_index=decision_index,
        decision_letter=decision_letter,
        status=status,
        tier1_allowed=tuple(tier1_allowed),
        answer_first_allowed=tuple(answer_first_allowed),
        tier2_allowed=tuple(tier2_allowed),
        matches=matches,
        allow_fallback=allow_fallback,
    )
