"""
tests/test_adapter_contract.py

Lightweight checks on the abstract ModelAdapter / CompletionScore /
GenerationResult contract. Concrete adapters (e.g. HFTransformersAdapter)
are tested end-to-end via their __main__ smoke tests, not via pytest,
because loading even a small LM is too slow for the unit-test loop.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    LogprobUnavailableError,
    ModelAdapter,
)

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ----- ModelAdapter abstract contract -----


def test_modeladapter_cannot_be_instantiated() -> None:
    """ModelAdapter is abstract; direct instantiation must fail."""
    with pytest.raises(TypeError):
        ModelAdapter()  # type: ignore[abstract]


def test_subclass_missing_score_completions_is_abstract() -> None:
    """A subclass that implements only generate stays abstract."""

    class OnlyGenerate(ModelAdapter):
        model_id = "x"
        model_revision = "y"

        def generate(
            self,
            prompt: str,
            max_new_tokens: int = 64,
            stop: list[str] | None = None,
        ) -> GenerationResult:
            return GenerationResult(
                prompt=prompt,
                generated_text="",
                model_id=self.model_id,
                model_revision=self.model_revision,
                timestamp_utc=_TS,
            )

    with pytest.raises(TypeError):
        OnlyGenerate()  # type: ignore[abstract]


def test_subclass_missing_generate_is_abstract() -> None:
    """A subclass that implements only score_completions stays abstract."""

    class OnlyScore(ModelAdapter):
        model_id = "x"
        model_revision = "y"

        def score_completions(
            self, prompt: str, completions: list[str]
        ) -> list[CompletionScore]:
            return []

    with pytest.raises(TypeError):
        OnlyScore()  # type: ignore[abstract]


def test_minimal_concrete_subclass_works() -> None:
    """A subclass that implements BOTH abstract methods can be instantiated."""

    class Fixed(ModelAdapter):
        model_id = "test/fixed"
        model_revision = "rev0"

        def score_completions(
            self, prompt: str, completions: list[str]
        ) -> list[CompletionScore]:
            return [
                CompletionScore(
                    prompt=prompt,
                    completion=c,
                    sequence_logprob=-1.0,
                    token_logprobs=[-1.0],
                    n_completion_tokens=1,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    timestamp_utc=_TS,
                )
                for c in completions
            ]

        def generate(
            self,
            prompt: str,
            max_new_tokens: int = 64,
            stop: list[str] | None = None,
        ) -> GenerationResult:
            return GenerationResult(
                prompt=prompt,
                generated_text="(a)",
                finish_reason="stop_sequence",
                model_id=self.model_id,
                model_revision=self.model_revision,
                timestamp_utc=_TS,
            )

    adapter = Fixed()

    scores = adapter.score_completions("p", ["a", "b"])
    assert len(scores) == 2
    assert [s.completion for s in scores] == ["a", "b"]
    assert all(s.model_id == "test/fixed" for s in scores)

    gen = adapter.generate("p")
    assert gen.generated_text == "(a)"
    assert gen.model_id == "test/fixed"
    assert gen.finish_reason == "stop_sequence"


# ----- LogprobUnavailableError -----


def test_logprob_unavailable_error_is_a_notimplementederror() -> None:
    """LogprobUnavailableError must be catchable as NotImplementedError."""
    assert issubclass(LogprobUnavailableError, NotImplementedError)


# ----- GenerationResult validation -----


def test_generation_result_minimal_build() -> None:
    """The minimal required fields suffice to construct a GenerationResult."""
    g = GenerationResult(
        prompt="p",
        generated_text="(c)",
        model_id="m",
        model_revision="r",
        timestamp_utc=_TS,
    )
    assert g.generated_text == "(c)"
    assert g.token_logprobs is None
    assert g.generated_token_ids is None
    assert g.finish_reason is None
    assert g.raw_response is None
    assert g.sampling_params == {}


def test_generation_result_is_frozen() -> None:
    """GenerationResult must reject post-construction mutation."""
    g = GenerationResult(
        prompt="p",
        generated_text="(c)",
        model_id="m",
        model_revision="r",
        timestamp_utc=_TS,
    )
    with pytest.raises(ValidationError):
        g.generated_text = "(d)"  # type: ignore[misc]


def test_generation_result_carries_optional_logprobs() -> None:
    """token_logprobs and generated_token_ids round-trip when provided."""
    g = GenerationResult(
        prompt="p",
        generated_text="ab",
        generated_token_ids=[101, 102],
        token_logprobs=[-0.5, -1.0],
        model_id="m",
        model_revision="r",
        timestamp_utc=_TS,
    )
    assert g.generated_token_ids == [101, 102]
    assert g.token_logprobs == [-0.5, -1.0]
