"""
tests/test_visual_prompts.py

Tests for ``src.llm.visual_prompts``: Phase 2b visual prompt builders.
"""

from __future__ import annotations

import pytest

from src.llm.visual_prompts import (
    INSTRUCTIONS_EXP4,
    render_baseline_visual_prompt,
    render_full_visual_prompt,
)


_PREMISES_FIXTURE = [
    "point A is inside circle alpha",
    "point A is inside circle beta",
    "point B is inside circle alpha",
    "point B is inside circle beta",
]
_CONCLUSIONS_FIXTURE = [
    "circle alpha is inside circle beta",
    "circle beta is inside circle alpha",
    "circle alpha intersects circle beta",
    "circle alpha is outside circle beta",
    "none of the above",
]


def test_full_visual_prompt_has_three_blocks() -> None:
    """text → image → text. The image sits between premises and Q."""
    blocks = render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE)
    assert [b.type for b in blocks] == ["text", "image", "text"]


def test_full_visual_prompt_image_index_zero() -> None:
    """The image block points at the single image (index 0)."""
    blocks = render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE)
    img_block = next(b for b in blocks if b.type == "image")
    assert img_block.image_index == 0


def test_full_visual_prompt_carries_exp4_instructions() -> None:
    """The diagram-reference sentence is present in the first text block."""
    blocks = render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE)
    first_text = blocks[0].text or ""
    assert INSTRUCTIONS_EXP4 in first_text
    assert "shown in the diagram" in first_text


def test_full_visual_prompt_ends_with_answer_cue() -> None:
    """The third text block ends with ``Answer:\\n`` for clean
    tokenization at the scoring boundary."""
    blocks = render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE)
    last_text = blocks[-1].text or ""
    assert last_text.rstrip().endswith("Answer:")


def test_full_visual_prompt_options_labeled_a_through_e() -> None:
    blocks = render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE)
    last_text = blocks[-1].text or ""
    for label in ("(a)", "(b)", "(c)", "(d)", "(e)"):
        assert label in last_text


def test_full_visual_prompt_supports_4_options() -> None:
    blocks = render_full_visual_prompt(
        _PREMISES_FIXTURE,
        _CONCLUSIONS_FIXTURE[:4],
    )
    last_text = blocks[-1].text or ""
    assert "(a)" in last_text
    assert "(d)" in last_text
    assert "(e)" not in last_text


def test_full_visual_prompt_rejects_wrong_premise_count() -> None:
    with pytest.raises(ValueError, match="4 premises"):
        render_full_visual_prompt(_PREMISES_FIXTURE[:3], _CONCLUSIONS_FIXTURE)


def test_full_visual_prompt_rejects_wrong_conclusion_count() -> None:
    with pytest.raises(ValueError, match="4 or 5 conclusions"):
        render_full_visual_prompt(_PREMISES_FIXTURE, _CONCLUSIONS_FIXTURE[:3])


# ----- baseline -----


def test_baseline_visual_prompt_is_text_only() -> None:
    """The DC-PMI baseline strips both premises AND image (symmetric)."""
    blocks = render_baseline_visual_prompt(_CONCLUSIONS_FIXTURE)
    assert len(blocks) == 1
    assert blocks[0].type == "text"


def test_baseline_visual_prompt_has_no_premises() -> None:
    """The baseline situation sentence is present; premise content is not."""
    blocks = render_baseline_visual_prompt(_CONCLUSIONS_FIXTURE)
    text = blocks[0].text or ""
    assert "two points A and B and two circles" in text
    for premise in _PREMISES_FIXTURE:
        assert premise not in text


def test_baseline_visual_prompt_carries_all_options() -> None:
    blocks = render_baseline_visual_prompt(_CONCLUSIONS_FIXTURE)
    text = blocks[0].text or ""
    for conclusion in _CONCLUSIONS_FIXTURE:
        assert conclusion in text
    assert text.rstrip().endswith("Answer:")
