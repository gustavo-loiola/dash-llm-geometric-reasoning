"""
src/llm/scoring.py

Two answer-selection schemes for multiple-choice LM evaluation:

- direct likelihood: pick the candidate with the highest
  log-probability under the full experimental prompt;
- DC-PMI (Domain-Conditional Pointwise Mutual Information): pick the
  candidate whose log-probability under the full prompt exceeds its
  log-probability under a domain-only baseline prompt by the most.

Lampinen et al. (2024) use DC-PMI as the primary scoring for the
syllogism and Wason tasks, and report that the direction of their
content effects is robust across scoring methods (SI B.2.2). We
record and report both quantities so the methodological choice is
documented and re-checkable.

References
----------
- Lampinen et al. (2024), *PNAS Nexus*, Supplementary Material B.2.2.
- Holtzman et al. (2021), "Surface Form Competition: Why the Highest
  Probability Answer Isn't Always Right."
"""

from __future__ import annotations

from src.llm.adapter import CompletionScore


def compute_dc_pmi(
    logprob_answer_given_prompt: float,
    logprob_answer_given_baseline: float,
) -> float:
    """
    Compute DC-PMI for a single answer.

    Parameters
    ----------
    logprob_answer_given_prompt : float
        log P(answer | full experimental prompt). Must be ≤ 0.
    logprob_answer_given_baseline : float
        log P(answer | domain-only baseline prompt). Must be ≤ 0.

    Returns
    -------
    float
        ``logprob_answer_given_prompt - logprob_answer_given_baseline``.

    Notes
    -----
    DC-PMI corrects for the LM's prior over answer surface forms,
    isolating the contribution of the experimental prompt content.
    See Lampinen et al. (2024), SI B.2.2, and Holtzman et al. (2021).
    """
    assert logprob_answer_given_prompt <= 0, (
        f"logprob_answer_given_prompt must be ≤ 0, got "
        f"{logprob_answer_given_prompt}"
    )
    assert logprob_answer_given_baseline <= 0, (
        f"logprob_answer_given_baseline must be ≤ 0, got "
        f"{logprob_answer_given_baseline}"
    )
    return logprob_answer_given_prompt - logprob_answer_given_baseline


def select_by_direct_likelihood(scores: list[CompletionScore]) -> int:
    """
    Return the index of the highest-sequence-logprob candidate.

    Parameters
    ----------
    scores : list[CompletionScore]
        Per-candidate scores under the full experimental prompt.

    Returns
    -------
    int
        Index into ``scores`` of the argmax candidate.

    Raises
    ------
    ValueError
        If ``scores`` is empty.
    """
    if not scores:
        raise ValueError("scores must be non-empty")
    return max(range(len(scores)), key=lambda idx: scores[idx].sequence_logprob)


def compute_dc_pmi_scores(
    full_scores: list[CompletionScore],
    baseline_scores: list[CompletionScore],
) -> list[float]:
    """
    Per-candidate DC-PMI from two aligned CompletionScore lists.

    Parameters
    ----------
    full_scores : list[CompletionScore]
        Scores under the full experimental prompt.
    baseline_scores : list[CompletionScore]
        Scores under the domain-only baseline prompt, in the same
        order and with the same ``completion`` strings as
        ``full_scores``.

    Returns
    -------
    list[float]
        One DC-PMI value per candidate.

    Raises
    ------
    ValueError
        If the two lists differ in length, or any aligned pair has
        mismatched ``completion`` strings.
    """
    if len(full_scores) != len(baseline_scores):
        raise ValueError(
            f"Score lists have different lengths: "
            f"{len(full_scores)} vs {len(baseline_scores)}"
        )
    for full, baseline in zip(full_scores, baseline_scores):
        if full.completion != baseline.completion:
            raise ValueError(
                f"Completion mismatch between full and baseline: "
                f"{full.completion!r} vs {baseline.completion!r}"
            )
    return [
        compute_dc_pmi(full.sequence_logprob, baseline.sequence_logprob)
        for full, baseline in zip(full_scores, baseline_scores)
    ]


def select_by_dc_pmi(
    full_scores: list[CompletionScore],
    baseline_scores: list[CompletionScore],
) -> int:
    """
    Return the index of the candidate with the highest DC-PMI.

    Parameters
    ----------
    full_scores : list[CompletionScore]
        Scores under the full experimental prompt.
    baseline_scores : list[CompletionScore]
        Scores under the baseline prompt, aligned with ``full_scores``.

    Returns
    -------
    int
        Index of the argmax DC-PMI candidate.
    """
    dc_pmis = compute_dc_pmi_scores(full_scores, baseline_scores)
    return max(range(len(dc_pmis)), key=lambda idx: dc_pmis[idx])
