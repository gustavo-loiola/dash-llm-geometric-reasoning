"""
src/llm/visual_prompts.py

Phase 2b (visual Exp 4) prompt construction.

Mirrors ``src/llm/prompts.py`` for the multimodal Exp 4 paradigm. Each
prompt is returned as a structured ``list[ContentBlock]`` because
multimodal backends compose text and images differently in their chat
templates; the adapter does the assembly.

The text content is the **verbatim** H&A Experiment-4 instructions and
the same reasoning question / options block used by ``prompts.py``.
Only one change: the zero-shot text-only line "The following is a test
concerning geometric situations that will be described to you and on
which questions will be asked." is augmented with "The situation is
shown in the diagram below." to reference the image — every other word
is byte-identical to ``INSTRUCTIONS_EXP1``.

Two renderers:

- ``render_full_visual_prompt(premises, conclusions)`` — full prompt
  with image block (image inserted between premises and reasoning
  question).
- ``render_baseline_visual_prompt(conclusions)`` — DC-PMI baseline
  with premises **and** image stripped (per the 2026-05-30 methodology
  entry, symmetric stripping isolates the answer-token prior).

The pre-registered protocol is in
``docs/methodology_decisions.md`` (2026-05-30 entry: "Phase 2b
multimodal pivot: visual Exp 4 protocol").
"""

from __future__ import annotations

from src.llm.prompts import (
    _LABELS,
    _PREMISES_HEADER,
    _REASONING_QUESTION,
    _BASELINE_SITUATION,
)
from src.llm.vision_adapter import ContentBlock, image_block, text_block

# LLM-adapted Experiment-4 instructions. Same source as
# INSTRUCTIONS_EXP1 in src/llm/prompts.py (Experiment 1 instructions
# block; Exp 4 uses the same text) plus one diagram-reference sentence.
INSTRUCTIONS_EXP4: str = (
    "The following is a test concerning geometric situations that will be "
    "described to you and on which questions will be asked. "
    "Each situation concerns four distinct objects: two points and two "
    "circles. "
    "The situation is shown in the diagram below. "
    "We ask you to always provide a response to the questions asked even "
    "if you are uncertain of the answer (in this case, we ask you to "
    "provide the most plausible answer)."
)


def _render_premises_text(premises: list[str]) -> str:
    if len(premises) != 4:
        raise ValueError(f"Expected 4 premises, got {len(premises)}")
    lines = [_PREMISES_HEADER]
    for p in premises:
        lines.append(f"  - {p}")
    return "\n".join(lines)


def _render_options_text(conclusions: list[str]) -> str:
    if len(conclusions) not in (4, 5):
        raise ValueError(f"Expected 4 or 5 conclusions, got {len(conclusions)}")
    lines = [_REASONING_QUESTION]
    for i, opt in enumerate(conclusions):
        lines.append(f"  {_LABELS[i]} {opt}")
    return "\n".join(lines)


def render_full_visual_prompt(
    premises: list[str],
    conclusions: list[str],
) -> list[ContentBlock]:
    """
    Render the full Phase 2b visual prompt.

    Returns an ordered list of ``ContentBlock`` for the runner / adapter
    to assemble. The structure is:

        [text: instructions + premises,
         image: the diagram,
         text: reasoning question + options + "Answer:\\n"]

    The image is inserted between the premises and the reasoning
    question, matching the human experiment's situation → reasoning
    sequence (Exp 4 jsPsych code shows the diagram and premises
    together, then the question). The trailing ``Answer:\\n`` keeps
    the tokenization boundary clean for logprob scoring exactly as on
    the text side.

    Parameters
    ----------
    premises : list[str]
        Four premise strings, HTML-stripped, in display order.
    conclusions : list[str]
        4 or 5 candidate options (NOTA last).

    Returns
    -------
    list[ContentBlock]
        Three blocks: text → image → text. The image block uses
        ``image_index=0``; the adapter call must pass a single image
        path in the ``images`` argument.
    """
    instructions_and_premises = "\n\n".join(
        [INSTRUCTIONS_EXP4, _render_premises_text(premises)]
    )
    options_and_cue = "\n\n".join([_render_options_text(conclusions), "Answer:\n"])
    return [
        text_block(instructions_and_premises),
        image_block(image_index=0),
        text_block(options_and_cue),
    ]


def render_baseline_visual_prompt(
    conclusions: list[str],
) -> list[ContentBlock]:
    """
    Render the DC-PMI baseline for the visual Exp 4 paradigm.

    Strips both the premises and the image (decision (4) of the
    2026-05-30 methodology entry: symmetric stripping isolates the LM's
    prior over answer tokens). The instruction block, situation
    sentence, options block, and ``Answer:\\n`` suffix are byte-
    identical to the text-side ``render_baseline_prompt``.

    Returns a single text-only ``ContentBlock`` because there is no
    image in this prompt. The adapter call must pass an **empty** image
    list (``images=[]``) under this prompt.
    """
    body = "\n\n".join(
        [
            INSTRUCTIONS_EXP4,
            _BASELINE_SITUATION,
            _render_options_text(conclusions),
            "Answer:\n",
        ]
    )
    return [text_block(body)]
