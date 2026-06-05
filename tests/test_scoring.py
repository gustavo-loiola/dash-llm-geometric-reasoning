"""
tests/test_scoring.py

Unit tests for the answer-selection helpers in src/llm/scoring.py.
Uses minimal CompletionScore fixtures — no model is loaded.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.llm.adapter import CompletionScore
from src.llm.scoring import (
    compute_dc_pmi,
    compute_dc_pmi_scores,
    select_by_dc_pmi,
    select_by_direct_likelihood,
)

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _score(completion: str, logprob: float) -> CompletionScore:
    """Minimal CompletionScore for testing."""
    return CompletionScore(
        prompt="<prompt>",
        completion=completion,
        sequence_logprob=logprob,
        token_logprobs=[logprob],
        n_completion_tokens=1,
        model_id="test/dummy",
        model_revision="abc123",
        timestamp_utc=_TS,
    )


# ----- compute_dc_pmi -----


def test_compute_dc_pmi_basic() -> None:
    assert compute_dc_pmi(-5.0, -10.0) == 5.0
    assert compute_dc_pmi(-10.0, -5.0) == -5.0
    assert compute_dc_pmi(0.0, 0.0) == 0.0
    assert compute_dc_pmi(-1.0, -1.0) == 0.0


def test_compute_dc_pmi_rejects_positive_full() -> None:
    with pytest.raises(AssertionError):
        compute_dc_pmi(0.5, -1.0)


def test_compute_dc_pmi_rejects_positive_baseline() -> None:
    with pytest.raises(AssertionError):
        compute_dc_pmi(-1.0, 0.5)


# ----- CompletionScore validation -----


def test_completion_score_rejects_positive_logprob() -> None:
    """CompletionScore must reject a positive sequence_logprob at build time."""
    with pytest.raises(ValidationError):
        CompletionScore(
            prompt="x",
            completion="y",
            sequence_logprob=0.5,
            token_logprobs=[],
            n_completion_tokens=0,
            model_id="test/dummy",
            model_revision="abc",
            timestamp_utc=_TS,
        )


# ----- select_by_direct_likelihood -----


def test_select_by_direct_likelihood_picks_max() -> None:
    scores = [_score("a", -10.0), _score("b", -2.0), _score("c", -5.0)]
    assert select_by_direct_likelihood(scores) == 1


def test_select_by_direct_likelihood_empty() -> None:
    with pytest.raises(ValueError):
        select_by_direct_likelihood([])


# ----- compute_dc_pmi_scores -----


def test_compute_dc_pmi_scores_basic() -> None:
    full = [_score("a", -2.0), _score("b", -3.0)]
    baseline = [_score("a", -5.0), _score("b", -4.0)]
    assert compute_dc_pmi_scores(full, baseline) == [3.0, 1.0]


def test_compute_dc_pmi_scores_length_mismatch() -> None:
    full = [_score("a", -1.0)]
    baseline = [_score("a", -2.0), _score("b", -3.0)]
    with pytest.raises(ValueError, match="different lengths"):
        compute_dc_pmi_scores(full, baseline)


def test_compute_dc_pmi_scores_completion_mismatch() -> None:
    full = [_score("a", -1.0), _score("b", -2.0)]
    baseline = [_score("a", -1.0), _score("c", -2.0)]
    with pytest.raises(ValueError, match="Completion mismatch"):
        compute_dc_pmi_scores(full, baseline)


# ----- select_by_dc_pmi -----


def test_select_by_dc_pmi_can_flip_winner() -> None:
    """DC-PMI can flip the argmax relative to direct likelihood when
    the baseline prior on one candidate is much stronger than on
    another. This is exactly the surface-form competition correction
    Holtzman et al. (2021) and Lampinen et al. (2024) target."""
    full = [_score("a", -2.0), _score("b", -3.0)]
    baseline = [_score("a", -2.5), _score("b", -10.0)]
    assert select_by_direct_likelihood(full) == 0  # raw likelihood: 'a'
    assert select_by_dc_pmi(full, baseline) == 1  # DC-PMI: 'b'
