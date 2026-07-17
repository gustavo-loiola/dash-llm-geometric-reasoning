"""
src/llm/prompts.py

Phase 1 and Phase 2 prompt construction.

Phase 1 (no-CoT) exposes two renderers:

- ``render_full_prompt``: builds the prompt for the three no-CoT regimes
  (verbalized FC; raw logprob; DC-PMI full-prompt half).
- ``render_baseline_prompt``: builds the DC-PMI baseline (premises
  stripped; everything else byte-identical to the full prompt).

Phase 2 (Lampinen-style zero-shot CoT) adds two more:

- ``render_full_cot_prompt``: same as ``render_full_prompt`` but inserts
  the zero-shot CoT cue between the instructions and the premises
  block, and does NOT end with ``Answer:\\n``. This is the prompt the
  runner feeds to ``adapter.generate`` to elicit a free reasoning trace.
- ``render_full_cot_answer_prompt``: takes the same arguments plus the
  ``cot_trace`` the model produced, and returns the scoring prompt
  (CoT prompt + trace + ``Answer:\\n``). Used as the conditioning prefix
  for the ``full_cot`` variant in regimes 2 (raw logprob) and 3 (DC-PMI);
  the DC-PMI baseline is the unchanged no-CoT ``render_baseline_prompt``.

Phase 3 (native/trained reasoning) adds one more:

- ``render_full_think_prompt``: the user-message content for a
  native-thinking model. Unlike prompted CoT it carries no reasoning cue
  (thinking comes from the model's ``<think>`` channel) and asks for the
  answer inside ``\\boxed{}``. The chat template and the enforced
  ``<think>`` opener are applied by the adapter (``generate_reasoning``),
  not here. Verbalized-FC only. See ``docs/methodology_decisions.md``
  (2026-07-08 Phase 3 entry).

The protocol is the context-extension recipe described in Lampinen et al.
(2024) *PNAS Nexus* Supplementary Material §B.3 (p. 22). See
``docs/methodology_decisions.md`` (2026-05-29 entry: "Phase 2
chain-of-thought protocol") for the locked recipe.

Instruction text and per-trial wording come verbatim from the original
Hamami & Amalric (2024) jsPsych experiment code, with three documented
adaptations for LLM use (see ``docs/methodology_decisions.md``):

1. The "20 geometric situations" count is dropped — the LLM sees one
   trial per prompt.
2. The "It is not allowed to use pencil and paper" line is dropped —
   no LLM analog.
3. The two-stage trial flow (situation block → reasoning block) is
   collapsed into a single prompt — no view-then-think delay to model.

The premises preamble matches verbatim the 4-premise branch of
``display_premisses`` in ``jspsych-survey-multi-choice-situation.js``
and ``-reasoning.js``. The reasoning question matches verbatim the
``reasoning_block.prompt`` string from ``experiment.html``.
"""

from __future__ import annotations

# LLM-adapted Experiment-1 instructions. Source: Experiment 1/experiment.html
# lines 69-77 (instructions_block.pages). Trimmed lines flagged in this
# module's docstring; the rest is verbatim.
INSTRUCTIONS_EXP1: str = (
    "The following is a test concerning geometric situations that will be "
    "described to you and on which questions will be asked. "
    "Each situation concerns four distinct objects: two points and two "
    "circles. "
    "We ask you to always provide a response to the questions asked even "
    "if you are uncertain of the answer (in this case, we ask you to "
    "provide the most plausible answer)."
)

# Verbatim from jspsych-survey-multi-choice-situation.js and -reasoning.js,
# 4-premise branch of display_premisses (line 106 in both files).
_PREMISES_HEADER: str = (
    "We consider a situation involving two points A and B and two "
    "circles α and β such that:"
)

# Same wording with the "such that:" suffix replaced by a period: the
# DC-PMI baseline drops the premises, so the "such that" lead-in dangles.
# Documented in docs/methodology_decisions.md.
_BASELINE_SITUATION: str = (
    "We consider a situation involving two points A and B and two " "circles α and β."
)

# Verbatim from experiment.html line 103 (reasoning_block.questions[0].prompt),
# with the HTML span markup stripped.
_REASONING_QUESTION: str = (
    "Is one of the following options necessarily the case in this situation?\n"
    "[If yes select it, otherwise select the last answer]"
)

# Lowercase parenthesized letter labels: matches the DC-PMI baseline
# pre-registration example. Supports up to 5 options.
_LABELS: tuple[str, ...] = ("(a)", "(b)", "(c)", "(d)", "(e)")

# Phase 2 zero-shot CoT cue. Near-verbatim adaptation of Lampinen et al.
# (2024) *PNAS Nexus* SI §B.3 (p. 23) ``Zero-shot-explain-reasoning``
# prompt — we drop the word "process" to match the shorter cadence of
# the existing H&A instruction block. See methodology_decisions.md
# (2026-05-29 Phase 2 entry).
ZERO_SHOT_COT_CUE: str = "Please explain your reasoning before giving your answer."

# Phase 3 trained-reasoning answer directive. The trained condition elicits
# reasoning through the model's native <think> channel (not a text cue), so it
# does NOT carry ZERO_SHOT_COT_CUE; instead it instructs the model to emit its
# final choice inside \boxed{}, matching DeepSeek-R1-Distill's trained answer
# format (see docs/methodology_decisions.md, 2026-07-08 Phase 3 entry, D7). The
# existing verbalized-FC parser already recognizes \boxed{X}
# (src/llm/parse.py, Tier 1a), so no new parser is needed.
#
# The format example uses the placeholder "X" rather than a concrete option
# letter on purpose: any real letter (a–e) would bias the forced choice, and
# on the locking-bias task option position is the object of study.
TRAINED_ANSWER_DIRECTIVE: str = (
    "When you have finished reasoning, state your final answer as the letter of "
    "the option you choose, written inside \\boxed{} — for example \\boxed{X} "
    "where X is that letter."
)


def _render_premises_block(premises: list[str]) -> str:
    """Render the situation block with verbatim plugin preamble."""
    if len(premises) != 4:
        raise ValueError(f"Expected 4 premises, got {len(premises)}")
    lines = [_PREMISES_HEADER]
    for p in premises:
        lines.append(f"  - {p}")
    return "\n".join(lines)


def _render_options_block(conclusions: list[str]) -> str:
    """Render the labeled options under the verbatim reasoning question."""
    if len(conclusions) not in (4, 5):
        raise ValueError(f"Expected 4 or 5 conclusions, got {len(conclusions)}")
    lines = [_REASONING_QUESTION]
    for i, opt in enumerate(conclusions):
        lines.append(f"  {_LABELS[i]} {opt}")
    return "\n".join(lines)


def render_full_prompt(
    premises: list[str],
    conclusions: list[str],
) -> str:
    """
    Render the full experimental prompt for one trial.

    Parameters
    ----------
    premises : list[str]
        The four premise strings (HTML-stripped) in display order.
    conclusions : list[str]
        The candidate options, NOTA last. 4 elements for point-conclusion
        items, 5 for circle-conclusion items.

    Returns
    -------
    str
        The full prompt, ending with ``"Answer:\\n"``.

    Notes
    -----
    The prompt ends with a newline after ``"Answer:"`` (not a space) to
    keep the tokenization boundary clean — HF BPE tokenizers can merge
    across a trailing space, breaking the boundary-equality check in
    ``HFTransformersAdapter``. See the project memory entry
    ``reference_pdf_quirks.md`` for the equivalent rule on the source PDF.
    """
    return "\n\n".join(
        [
            INSTRUCTIONS_EXP1,
            _render_premises_block(premises),
            _render_options_block(conclusions),
            "Answer:\n",
        ]
    )


def render_baseline_prompt(conclusions: list[str]) -> str:
    """
    Render the DC-PMI baseline prompt: identical to the full prompt
    except that the premises (and the "such that:" lead-in) are
    replaced by a single sentence with no premises.

    The instruction block, reasoning question, option enumeration, and
    "Answer:\\n" suffix are all byte-identical to ``render_full_prompt``.
    The pre-registered recipe is in
    ``docs/methodology_decisions.md`` (2026-05-28 entry).
    """
    return "\n\n".join(
        [
            INSTRUCTIONS_EXP1,
            _BASELINE_SITUATION,
            _render_options_block(conclusions),
            "Answer:\n",
        ]
    )


def render_full_cot_prompt(
    premises: list[str],
    conclusions: list[str],
) -> str:
    """
    Render the Phase 2 zero-shot CoT prompt — the prompt fed to
    ``adapter.generate`` to elicit a free reasoning trace.

    Same as ``render_full_prompt`` except that

    1. the zero-shot CoT cue (``ZERO_SHOT_COT_CUE``) is inserted between
       the instruction block and the premises block, matching Lampinen
       et al. (2024) SI §B.3 structural placement, and
    2. the prompt does **not** end with ``Answer:\\n``. The
       ``Answer:\\n`` cue is appended only after the model has produced
       its reasoning trace, via ``render_full_cot_answer_prompt``.

    Parameters
    ----------
    premises : list[str]
        The four premise strings (HTML-stripped) in display order.
    conclusions : list[str]
        The candidate options, NOTA last. 4 or 5 elements.

    Returns
    -------
    str
        The CoT prompt, ending with the options block (no trailing
        ``Answer:\\n``).
    """
    return "\n\n".join(
        [
            INSTRUCTIONS_EXP1,
            ZERO_SHOT_COT_CUE,
            _render_premises_block(premises),
            _render_options_block(conclusions),
        ]
    )


def render_full_cot_answer_prompt(
    premises: list[str],
    conclusions: list[str],
    cot_trace: str,
) -> str:
    """
    Render the Phase 2 ``full_cot`` candidate-scoring prompt.

    Concatenates the zero-shot CoT prompt (see ``render_full_cot_prompt``),
    the model-produced reasoning ``cot_trace``, and the ``Answer:\\n``
    cue. This is the conditioning prefix against which each candidate
    option is scored in regimes 2 and 3 under CoT.

    Parameters
    ----------
    premises : list[str]
        The four premise strings (HTML-stripped) in display order.
    conclusions : list[str]
        The candidate options, NOTA last. 4 or 5 elements.
    cot_trace : str
        The free-text reasoning the model produced when fed the CoT
        prompt. Used as-is — no normalization, no whitespace stripping.

    Returns
    -------
    str
        The scoring prompt, ending with ``Answer:\\n``.

    Notes
    -----
    The trace is wedged between the options block and the ``Answer:\\n``
    cue with one blank line on each side. This preserves the clean
    tokenization boundary at ``Answer:\\n`` (see
    ``render_full_prompt`` Notes) regardless of whether the trace ends
    with a newline.
    """
    cot_prompt = render_full_cot_prompt(premises, conclusions)
    return "\n\n".join([cot_prompt, cot_trace, "Answer:\n"])


def render_full_think_prompt(
    premises: list[str],
    conclusions: list[str],
) -> str:
    """
    Render the Phase 3 trained-reasoning prompt: the **user-message content**
    for a native-thinking model (Qwen3 with ``enable_thinking``, or a
    DeepSeek-R1-Distill model).

    Returns the message text only — the chat template (and the enforced
    ``<think>`` opener) are applied by the adapter's
    ``generate_reasoning``, not here — so this function stays free of any
    model-specific template concern, exactly like the other renderers.

    Structure vs. the other renderers (all differences are intended; the
    trained condition is a distinct elicitation protocol, not a variant of
    the prompted-CoT one — see ``docs/methodology_decisions.md`` 2026-07-08
    Phase 3 entry, D5–D7):

    1. It does **not** carry ``ZERO_SHOT_COT_CUE`` — reasoning comes from the
       model's native ``<think>`` channel, not a text cue.
    2. It does **not** end with ``Answer:\\n`` — the model answers after
       ``</think>``.
    3. It appends ``TRAINED_ANSWER_DIRECTIVE`` asking for the choice inside
       ``\\boxed{}`` (parsed by the existing verbalized-FC parser).

    Parameters
    ----------
    premises : list[str]
        The four premise strings (HTML-stripped) in display order.
    conclusions : list[str]
        The candidate options, NOTA last. 4 or 5 elements.

    Returns
    -------
    str
        The user-message content (instructions, premises, options, and the
        ``\\boxed{}`` answer directive), with no chat-template markup and no
        ``<think>`` opener.
    """
    return "\n\n".join(
        [
            INSTRUCTIONS_EXP1,
            _render_premises_block(premises),
            _render_options_block(conclusions),
            TRAINED_ANSWER_DIRECTIVE,
        ]
    )


def get_option_letters(n_conclusions: int) -> list[str]:
    """
    Bare letters (no parens) for parsing regime-1 responses.

    Parameters
    ----------
    n_conclusions : int
        4 for point-conclusion items, 5 for circle-conclusion items.

    Returns
    -------
    list[str]
        ``["a","b","c","d"]`` or ``["a","b","c","d","e"]``.
    """
    if n_conclusions == 4:
        return ["a", "b", "c", "d"]
    if n_conclusions == 5:
        return ["a", "b", "c", "d", "e"]
    raise ValueError(f"n_conclusions must be 4 or 5, got {n_conclusions}")
