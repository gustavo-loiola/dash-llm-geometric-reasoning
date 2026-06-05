"""
tests/test_prompts.py

Tests for src/llm/prompts. Verifies that:

- The verbatim premises preamble and reasoning question appear exactly
  as in the original jsPsych source.
- ``render_full_prompt`` and ``render_baseline_prompt`` produce the
  exact layout the DC-PMI baseline recipe pre-registers (full and
  baseline differ ONLY by the premise block).
- Option labels are family-aware (4 vs 5).
- The prompt ends with ``"Answer:\\n"`` (newline boundary for clean
  tokenization).
- Error cases are loud (wrong premise count, wrong conclusion count).
"""

from __future__ import annotations

import pytest

from src.llm.prompts import (
    INSTRUCTIONS_EXP1,
    ZERO_SHOT_COT_CUE,
    get_option_letters,
    render_baseline_prompt,
    render_full_cot_answer_prompt,
    render_full_cot_prompt,
    render_full_prompt,
)

_PREMISES_5 = [
    "point A is inside circle α",
    "point A is inside circle β",
    "point B is inside circle α",
    "point B is inside circle β",
]
_CONCLUSIONS_5 = [
    "circle α is inside circle β",
    "circle β is inside circle α",
    "circle α intersects circle β",
    "circle α is outside circle β",
    "None of the above is necessarily the case in this situation",
]
_CONCLUSIONS_4 = [
    "point B is inside circle β",
    "point B is on circle β",
    "point B is outside circle β",
    "None of the above is necessarily the case in this situation",
]


# ----- Instruction text -----


def test_instructions_drops_human_only_lines() -> None:
    """The two LLM-incompatible lines are dropped per methodology decisions."""
    assert "20 geometric situations" not in INSTRUCTIONS_EXP1
    assert "pencil and paper" not in INSTRUCTIONS_EXP1
    assert "Click" not in INSTRUCTIONS_EXP1


def test_instructions_keeps_verbatim_core() -> None:
    """The core 'four distinct objects: two points and two circles' phrasing
    is kept verbatim, and the 'most plausible answer' nudge is preserved."""
    assert "four distinct objects: two points and two circles" in INSTRUCTIONS_EXP1
    assert "most plausible answer" in INSTRUCTIONS_EXP1


# ----- Full prompt structure -----


def test_full_prompt_contains_verbatim_premises_header() -> None:
    """Header matches the 4-premise branch of display_premisses verbatim."""
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    assert (
        "We consider a situation involving two points A and B and two "
        "circles α and β such that:"
    ) in out


def test_full_prompt_contains_verbatim_reasoning_question() -> None:
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    assert (
        "Is one of the following options necessarily the case in this situation?" in out
    )
    assert "[If yes select it, otherwise select the last answer]" in out


def test_full_prompt_lists_premises_in_order() -> None:
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    for i, p in enumerate(_PREMISES_5):
        assert f"  - {p}" in out, f"premise {i} not rendered"


def test_full_prompt_labels_five_options_with_parens() -> None:
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    for label, opt in zip(["(a)", "(b)", "(c)", "(d)", "(e)"], _CONCLUSIONS_5):
        assert f"  {label} {opt}" in out


def test_full_prompt_labels_four_options_with_parens() -> None:
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_4)
    for label, opt in zip(["(a)", "(b)", "(c)", "(d)"], _CONCLUSIONS_4):
        assert f"  {label} {opt}" in out
    # No "(e)" anywhere — point-conclusion has only 4 options.
    assert "(e)" not in out


def test_full_prompt_ends_with_answer_newline() -> None:
    out = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    assert out.endswith("Answer:\n")


# ----- Baseline structure (DC-PMI) -----


def test_baseline_prompt_drops_premise_block() -> None:
    """No premise should appear in the baseline."""
    out = render_baseline_prompt(_CONCLUSIONS_5)
    for p in _PREMISES_5:
        assert p not in out
    assert "such that:" not in out


def test_baseline_prompt_keeps_everything_else_identical() -> None:
    """Instructions, reasoning question, options, and Answer: are kept byte-
    identical (locked DC-PMI recipe)."""
    full = render_full_prompt(_PREMISES_5, _CONCLUSIONS_5)
    baseline = render_baseline_prompt(_CONCLUSIONS_5)

    assert INSTRUCTIONS_EXP1 in baseline
    assert (
        "Is one of the following options necessarily the case in this situation?"
        in baseline
    )
    assert "[If yes select it, otherwise select the last answer]" in baseline
    for label, opt in zip(["(a)", "(b)", "(c)", "(d)", "(e)"], _CONCLUSIONS_5):
        assert f"  {label} {opt}" in baseline
    assert baseline.endswith("Answer:\n")

    # The only differing block is the situation/premises one.
    assert full != baseline


def test_baseline_uses_clean_situation_sentence() -> None:
    """The baseline replaces 'such that:' + premises with a clean sentence."""
    out = render_baseline_prompt(_CONCLUSIONS_5)
    assert (
        "We consider a situation involving two points A and B and two "
        "circles α and β."
    ) in out


# ----- Error handling -----


def test_full_prompt_rejects_wrong_premise_count() -> None:
    with pytest.raises(ValueError, match="4 premises"):
        render_full_prompt(_PREMISES_5[:3], _CONCLUSIONS_5)


def test_full_prompt_rejects_wrong_conclusion_count() -> None:
    with pytest.raises(ValueError, match="4 or 5 conclusions"):
        render_full_prompt(_PREMISES_5, _CONCLUSIONS_5[:3])


def test_baseline_prompt_rejects_wrong_conclusion_count() -> None:
    with pytest.raises(ValueError, match="4 or 5 conclusions"):
        render_baseline_prompt(_CONCLUSIONS_5[:3])


# ----- get_option_letters -----


def test_option_letters_for_circle_conclusion() -> None:
    assert get_option_letters(5) == ["a", "b", "c", "d", "e"]


def test_option_letters_for_point_conclusion() -> None:
    assert get_option_letters(4) == ["a", "b", "c", "d"]


def test_option_letters_rejects_other_counts() -> None:
    with pytest.raises(ValueError):
        get_option_letters(3)
    with pytest.raises(ValueError):
        get_option_letters(6)


# ----- Phase 2 zero-shot CoT -----


def test_zero_shot_cot_cue_is_present_and_short() -> None:
    """Cue is the Lampinen-style zero-shot prompt; verbatim modulo
    the dropped word 'process' (see methodology_decisions.md 2026-05-29
    Phase 2 entry)."""
    assert "explain your reasoning" in ZERO_SHOT_COT_CUE
    assert "before giving your answer" in ZERO_SHOT_COT_CUE
    assert len(ZERO_SHOT_COT_CUE.split()) <= 12


def test_cot_prompt_contains_cue_between_instructions_and_premises() -> None:
    """The cue sits AFTER the instruction block and BEFORE the premises
    header — Lampinen SI §B.3 structural placement."""
    out = render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_5)
    instr_pos = out.find(INSTRUCTIONS_EXP1)
    cue_pos = out.find(ZERO_SHOT_COT_CUE)
    premises_pos = out.find("such that:")
    assert instr_pos >= 0 and cue_pos >= 0 and premises_pos >= 0
    assert instr_pos < cue_pos < premises_pos


def test_cot_prompt_does_not_end_with_answer() -> None:
    """The CoT prompt is fed to ``adapter.generate``; the ``Answer:\\n``
    cue is appended only after the trace, by
    ``render_full_cot_answer_prompt``."""
    out = render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_5)
    assert not out.endswith("Answer:\n")
    assert "Answer:" not in out


def test_cot_prompt_keeps_full_prompt_content_otherwise() -> None:
    """Same premises, same options, same reasoning question as the
    no-CoT full prompt."""
    out = render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_5)
    for p in _PREMISES_5:
        assert f"  - {p}" in out
    for label, opt in zip(["(a)", "(b)", "(c)", "(d)", "(e)"], _CONCLUSIONS_5):
        assert f"  {label} {opt}" in out
    assert (
        "Is one of the following options necessarily the case in this situation?" in out
    )


def test_cot_prompt_supports_four_option_family() -> None:
    """Point-conclusion items have only 4 options."""
    out = render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_4)
    assert "(e)" not in out
    for label, opt in zip(["(a)", "(b)", "(c)", "(d)"], _CONCLUSIONS_4):
        assert f"  {label} {opt}" in out


def test_cot_prompt_rejects_wrong_premise_count() -> None:
    with pytest.raises(ValueError, match="4 premises"):
        render_full_cot_prompt(_PREMISES_5[:3], _CONCLUSIONS_5)


def test_cot_prompt_rejects_wrong_conclusion_count() -> None:
    with pytest.raises(ValueError, match="4 or 5 conclusions"):
        render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_5[:3])


# ----- Phase 2 CoT scoring prompt -----


_FAKE_TRACE = (
    "Let me think about this. Point A is in α and β; point B is in α "
    "and β. The circles share both points, but that doesn't force a "
    "topological relation. So the answer is (e)."
)


def test_cot_answer_prompt_starts_with_cot_prompt() -> None:
    """The scoring prompt is built by concatenation: CoT prompt + trace
    + Answer:\\n. The CoT prompt must be a strict prefix."""
    cot = render_full_cot_prompt(_PREMISES_5, _CONCLUSIONS_5)
    out = render_full_cot_answer_prompt(_PREMISES_5, _CONCLUSIONS_5, _FAKE_TRACE)
    assert out.startswith(cot)


def test_cot_answer_prompt_includes_trace_verbatim() -> None:
    """No normalization, no stripping — the trace is wedged in as-is."""
    out = render_full_cot_answer_prompt(_PREMISES_5, _CONCLUSIONS_5, _FAKE_TRACE)
    assert _FAKE_TRACE in out


def test_cot_answer_prompt_ends_with_answer_newline() -> None:
    """Same clean tokenization boundary as the no-CoT full prompt."""
    out = render_full_cot_answer_prompt(_PREMISES_5, _CONCLUSIONS_5, _FAKE_TRACE)
    assert out.endswith("Answer:\n")


def test_cot_answer_prompt_with_trailing_newline_trace_still_clean() -> None:
    """A trace that ends in ``\\n`` should not produce a double-newline
    that breaks the Answer: boundary — the separator joins with a blank
    line on each side, but the Answer:\\n suffix is verbatim."""
    trace = _FAKE_TRACE + "\n"
    out = render_full_cot_answer_prompt(_PREMISES_5, _CONCLUSIONS_5, trace)
    assert out.endswith("Answer:\n")
    assert "Answer:\n" in out


def test_cot_answer_prompt_rejects_wrong_counts() -> None:
    with pytest.raises(ValueError, match="4 premises"):
        render_full_cot_answer_prompt(
            _PREMISES_5[:3],
            _CONCLUSIONS_5,
            _FAKE_TRACE,
        )
    with pytest.raises(ValueError, match="4 or 5 conclusions"):
        render_full_cot_answer_prompt(
            _PREMISES_5,
            _CONCLUSIONS_5[:3],
            _FAKE_TRACE,
        )
