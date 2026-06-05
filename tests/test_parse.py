"""
tests/test_parse.py

Tests for ``src/llm/parse.parse_letter_choice``. Covers the common LM
output patterns we expect for regime 1 (verbalized forced choice), the
two-tier ordering (commitment markers beat enumeration), and the
strictness behaviour required by the parse-failure policy
(see ``docs/methodology_decisions.md``).
"""

from __future__ import annotations

import pytest

from src.llm.parse import parse_letter_choice

_FIVE = ["a", "b", "c", "d", "e"]
_FOUR = ["a", "b", "c", "d"]


# ----- Tier 1: commitment markers -----


def test_parses_answer_is_bare_letter() -> None:
    assert parse_letter_choice("The answer is c.", _FIVE) == 2


def test_parses_answer_colon_bare_letter() -> None:
    assert parse_letter_choice("Answer: c", _FIVE) == 2


def test_parses_answer_is_parenthesized() -> None:
    assert parse_letter_choice("The answer is (b).", _FIVE) == 1


def test_parses_answer_is_option_x() -> None:
    """The 'answer is option X' phrasing also counts as a commitment."""
    assert parse_letter_choice("the answer is option c", _FIVE) == 2


def test_parses_final_answer() -> None:
    assert parse_letter_choice("the final answer is (e)", _FIVE) == 4


def test_parses_final_answer_colon() -> None:
    assert parse_letter_choice("Final answer: c", _FIVE) == 2


def test_parses_choice_colon() -> None:
    assert parse_letter_choice("Choice: d", _FIVE) == 3


def test_parses_i_choose() -> None:
    assert parse_letter_choice("I choose (c)", _FIVE) == 2


def test_parses_i_pick() -> None:
    assert parse_letter_choice("I pick c", _FIVE) == 2


def test_parses_i_select() -> None:
    assert parse_letter_choice("I select option d", _FIVE) == 3


def test_parses_x_is_correct() -> None:
    assert parse_letter_choice("(c) is correct", _FIVE) == 2


def test_parses_x_is_the_answer() -> None:
    assert parse_letter_choice("(d) is the answer", _FIVE) == 3


def test_parses_x_is_the_correct_answer() -> None:
    assert parse_letter_choice("c is the correct answer", _FIVE) == 2


def test_parses_markdown_bold() -> None:
    assert parse_letter_choice("**c**", _FIVE) == 2


def test_parses_markdown_bold_in_context() -> None:
    assert parse_letter_choice("My answer: **d**", _FIVE) == 3


def test_parses_latex_boxed_text() -> None:
    r"""The exact pattern observed in the max_tokens=512 smoke test:
    ``\(\boxed{\text{c}}\).`` as the terminal committed answer."""
    assert parse_letter_choice(r"\(\boxed{\text{c}}\).", _FIVE) == 2


def test_parses_latex_boxed_bare_letter() -> None:
    r"""The bare ``\boxed{c}`` form (no \text wrapper) also commits."""
    assert parse_letter_choice(r"\boxed{c}", _FIVE) == 2


def test_parses_latex_boxed_in_cot() -> None:
    r"""Realistic CoT ending in a \boxed answer marker."""
    text = (
        "Let's analyze each option.\n"
        "Option (a) ... Option (b) ...\n"
        r"Therefore the conclusion is \(\boxed{\text{e}}\)."
    )
    assert parse_letter_choice(text, _FIVE) == 4


def test_latex_boxed_honored_when_fallback_disabled() -> None:
    r"""\boxed is a tier-1 commitment, so it parses even on truncation-mode
    calls (``allow_fallback=False``)."""
    assert (
        parse_letter_choice(r"\(\boxed{\text{c}}\)", _FIVE, allow_fallback=False) == 2
    )


# ----- Tier 2 fallback (enumeration / bare letter) -----


def test_parses_parenthesized_lowercase() -> None:
    assert parse_letter_choice("(c)", _FIVE) == 2


def test_parses_parenthesized_uppercase() -> None:
    assert parse_letter_choice("(C)", _FIVE) == 2


def test_parses_parenthesized_with_spaces_inside() -> None:
    assert parse_letter_choice("( c )", _FIVE) == 2


def test_parses_parenthesized_followed_by_content() -> None:
    assert parse_letter_choice("(c) circle alpha is inside circle beta", _FIVE) == 2


def test_parses_parenthesized_inside_long_response() -> None:
    """Tier 2 catches the (e) when no commitment phrase is present."""
    text = (
        "Looking at the premises, the conclusion that necessarily follows "
        "is (e) none of the above."
    )
    assert parse_letter_choice(text, _FIVE) == 4


def test_parses_letter_then_paren() -> None:
    assert parse_letter_choice("c) circle alpha intersects circle beta", _FIVE) == 2


def test_parses_letter_then_paren_after_whitespace() -> None:
    assert parse_letter_choice("Answer:\nc)", _FIVE) == 2


def test_parses_option_word() -> None:
    assert parse_letter_choice("Option c", _FIVE) == 2


def test_parses_bare_letter() -> None:
    assert parse_letter_choice("c", _FIVE) == 2


def test_parses_bare_letter_with_period() -> None:
    assert parse_letter_choice("c.", _FIVE) == 2


def test_parses_bare_letter_with_whitespace() -> None:
    assert parse_letter_choice("  c  ", _FIVE) == 2


def test_parses_bare_letter_with_newline() -> None:
    assert parse_letter_choice("c\n", _FIVE) == 2


# ----- Tier 1 wins over Tier 2 -----


def test_commitment_in_cot_wins_over_enumeration() -> None:
    """When the model enumerates options then commits via a tier-1 phrase
    ('the final answer is X'), the commitment letter is returned. The
    enumeration ``(a)`` and ``(b)`` are still detectable in tier 2 but
    are not consulted because tier 1 fires first."""
    text = "I considered (a) and (b), but my final answer is c."
    assert parse_letter_choice(text, _FIVE) == 2


def test_commitment_wins_over_parens_hedge() -> None:
    """A clear commitment phrase wins even when the model hedges with a
    parenthesized letter later in the response."""
    text = "The answer is b. Or maybe (c)?"
    assert parse_letter_choice(text, _FIVE) == 1


def test_full_cot_with_commitment_at_end() -> None:
    """Realistic CoT: enumerate all options, then commit. Tier 1 wins."""
    text = (
        "Let's analyze each option step by step.\n"
        "1. **Option (a):** ... reasoning ...\n"
        "2. **Option (b):** ... reasoning ...\n"
        "3. **Option (c):** ... reasoning ...\n"
        "4. **Option (d):** ... reasoning ...\n"
        "5. **Option (e):** None of the above ... necessarily follow.\n"
        "Therefore, the answer is (e)."
    )
    assert parse_letter_choice(text, _FIVE) == 4


# ----- Tier 1 ambiguity returns None (does not fall through to Tier 2) -----


def test_conflicting_tier1_commitments_returns_none() -> None:
    """If the model contradicts itself with two distinct commitment phrases,
    we return None — tier 2 is NOT used to break the tie."""
    text = "The answer is b. Actually, the answer is c."
    assert parse_letter_choice(text, _FIVE) is None


# ----- Tier 2 ambiguity (used only if Tier 1 is empty) -----


def test_ambiguous_two_parenthesized_returns_none() -> None:
    """No commitment phrase, two enumeration markers → ambiguous → None.
    This is the truncated-CoT case at the runner level: the model
    enumerated multiple options but never reached a commitment."""
    assert parse_letter_choice("Either (b) or (c)", _FIVE) is None


def test_truncated_cot_with_multiple_labels_returns_none() -> None:
    """Truncated CoT with two enumeration labels and no commitment → None.
    Documents the expected behaviour when max_new_tokens is too tight
    (the Qwen 1.5B / 64-token failure mode from the first runner pass)."""
    text = (
        "1. **Option (a): Circle α is inside circle β** ...\n"
        "2. **Option (b): Circle β is inside circle α** ..."
    )
    assert parse_letter_choice(text, _FIVE) is None


# ----- Negative / null cases -----


def test_answer_is_does_not_match_inside_word() -> None:
    """`answer is correct` should not match `c` from `correct`."""
    assert parse_letter_choice("The answer is correct", _FIVE) is None


def test_empty_string_returns_none() -> None:
    assert parse_letter_choice("", _FIVE) is None


def test_no_letter_returns_none() -> None:
    assert parse_letter_choice("I'm not sure.", _FIVE) is None


def test_letter_outside_allowed_returns_none() -> None:
    """``(z)`` matches a pattern but ``z`` is not in allowed_letters → None."""
    assert parse_letter_choice("(z)", _FIVE) is None


def test_letter_outside_allowed_does_not_block_letter_inside() -> None:
    """``(z)`` is ignored; ``(c)`` is found at the same tier."""
    assert parse_letter_choice("(z) (c)", _FIVE) == 2


# ----- Family-dependent letter sets -----


def test_parses_with_four_letter_allowed_set() -> None:
    assert parse_letter_choice("(b)", _FOUR) == 1


def test_letter_e_unparseable_for_four_letter_set() -> None:
    """``(e)`` is not valid for a point-conclusion item (4 options)."""
    assert parse_letter_choice("(e)", _FOUR) is None


# ----- allow_fallback (truncation safety) -----


def test_allow_fallback_false_blocks_tier2_parenthesized() -> None:
    """On truncated CoT, ``(a)`` from an enumeration label must not parse."""
    truncated_cot = (
        "Let's analyze each option.\n"
        "1. **Option (a): Circle α is inside circle β.** "
        "We need to check if this is necessarily true given"
    )
    assert parse_letter_choice(truncated_cot, _FIVE) == 0  # default → false positive
    assert parse_letter_choice(truncated_cot, _FIVE, allow_fallback=False) is None


def test_allow_fallback_false_still_allows_tier1_commitment() -> None:
    """Tier 1 commitments are honored even when fallback is disabled."""
    text = "After analysis, the answer is (c)."
    assert parse_letter_choice(text, _FIVE, allow_fallback=False) == 2


def test_allow_fallback_false_bare_letter_returns_none() -> None:
    """The bare-letter fallback is also blocked when fallback is disabled."""
    assert parse_letter_choice("c", _FIVE) == 2
    assert parse_letter_choice("c", _FIVE, allow_fallback=False) is None


def test_allow_fallback_false_tier1_ambiguous_still_none() -> None:
    """Tier-1 ambiguity remains None; fallback is irrelevant."""
    text = "the answer is (a) ... actually the answer is (b)."
    assert parse_letter_choice(text, _FIVE, allow_fallback=False) is None


# ----- Argument validation -----


def test_empty_allowed_letters_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_letter_choice("(c)", [])
