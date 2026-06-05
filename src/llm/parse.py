"""
src/llm/parse.py

Parse free-text model responses (regime 1: verbalized forced choice) into
a single letter-choice index. The parser is deliberately strict —
ambiguous or unrecognized responses return ``None`` and are counted as
missing at the runner level (see ``docs/methodology_decisions.md``,
parse-failure threshold).

Two-tier matching, commitment markers prioritized over enumeration:

- **Tier 1 (commitment)** — strong indicators of a final choice:
  ``"(the) answer is X"`` / ``"Answer: X"`` / ``"the answer is option X"``,
  ``"(the) final answer is X"``, ``"I choose X"`` / ``"I pick X"`` /
  ``"I select X"``, ``"choice is X"`` / ``"choice: X"``,
  ``"(X) is correct"`` / ``"X is the answer"``, ``"**X**"``
  (markdown emphasis around a single letter), and the LaTeX
  ``\\boxed{...}`` answer marker (e.g. ``\\(\\boxed{\\text{c}}\\)``).
- **Tier 2 (fallback)** — only consulted if Tier 1 finds nothing:
  parenthesized ``(X)``, letter-paren ``X)``, ``"option X"``, and bare
  letter as the entire response.

The tiering matters in practice: instruction-tuned models often
spontaneously emit a chain-of-thought enumeration of options like
``"1. **Option (a): ..."`` before committing. Without a commitment tier,
the parser would interpret the enumeration label as the answer (false
positive on truncated CoT). With the tier, the model's terminal
commitment phrase wins; a truncated CoT with multiple enumeration
labels visible and no commitment returns ``None`` — which is the
honest verdict.
"""

from __future__ import annotations

import re

# Tier 1: commitment markers. Strong indicators of a final answer choice.
_COMMITMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "the answer is X" / "answer is X" / "Answer: X" /
    # "the answer is option X" / "the correct answer is X"
    re.compile(
        r"\banswer\s*(?:is|:)\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "the final answer is X" / "Final answer: X" / "Final answer X"
    re.compile(
        r"\bfinal\s+answer\s*(?:is|:)?\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "I choose X" / "I pick X" / "I select X"
    re.compile(
        r"\bI\s+(?:choose|pick|select)\s+(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
        re.IGNORECASE,
    ),
    # "choice is X" / "choice: X"
    re.compile(
        r"\bchoice\s*(?:is|:)\s*(?:option\s+)?\(?\s*([a-zA-Z])\b\)?",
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
    # LaTeX \boxed{...} answer marker, e.g. "\(\boxed{\text{c}}\)" or
    # "\boxed{c}". Instruction-tuned reasoning models emit this as their
    # terminal committed answer. The optional \text{...} wrapper is the
    # common case; the bare \boxed{c} form is also accepted.
    re.compile(r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?([a-zA-Z])\b"),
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
        If ``False``, only Tier 1 (commitment markers) is consulted; the
        Tier 2 fallback (parenthesized letter, ``option X``, bare letter)
        is skipped entirely. The runner passes ``False`` when the
        underlying generation hit ``max_new_tokens`` — on truncated
        chain-of-thought outputs, Tier 2 systematically misfires on the
        first enumeration label (``(a)`` from ``"Option (a):"``) before
        the model reaches its commitment. See
        ``docs/methodology_decisions.md`` (2026-05-28 entry).

    Returns
    -------
    int | None
        Index into ``allowed_letters`` of the chosen option, or ``None``
        if the response is ambiguous (two or more distinct allowed
        letters matched within Tier 1) or unparseable (no allowed letter
        detected in any consulted tier).

    Raises
    ------
    ValueError
        If ``allowed_letters`` is empty.

    Notes
    -----
    Two-tier matching: Tier 1 (commitment markers) wins whenever it
    finds at least one allowed letter; if it finds exactly one, that is
    the answer, and Tier 2 is not consulted. If Tier 1 finds two or
    more distinct allowed letters, the result is ``None`` (conflicting
    commitments) — Tier 2 is not used to break the tie. Only when
    Tier 1 is *empty* and ``allow_fallback=True`` does the function
    fall back to Tier 2.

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

    # Tier 1: commitment markers win whenever they fire.
    tier1: set[str] = set()
    for pattern in _COMMITMENT_PATTERNS:
        tier1 |= {match.lower() for match in pattern.findall(text)}
    tier1_in_allowed = tier1 & allowed_set
    if len(tier1_in_allowed) == 1:
        return allowed_lower_to_index[next(iter(tier1_in_allowed))]
    if len(tier1_in_allowed) > 1:
        return None  # conflicting commitments → ambiguous

    if not allow_fallback:
        return None

    # Tier 1 empty: fall back to Tier 2 (enumeration markers, bare letter).
    tier2: set[str] = set()
    for pattern in _FALLBACK_PATTERNS:
        tier2 |= {match.lower() for match in pattern.findall(text)}
    tier2_in_allowed = tier2 & allowed_set
    if len(tier2_in_allowed) == 1:
        return allowed_lower_to_index[next(iter(tier2_in_allowed))]
    return None
