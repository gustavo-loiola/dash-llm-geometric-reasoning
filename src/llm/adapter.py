"""
src/llm/adapter.py

Abstract interface for language-model runtimes used in this project. Every
backend (HF transformers, llama.cpp, hosted APIs) implements ``ModelAdapter``
so that the rest of the pipeline can stay backend-agnostic.

The adapter exposes two methods:

- ``score_completions(prompt, completions)``: per-candidate sequence
  log-probabilities. Used by regimes 2 (raw max-likelihood) and 3 (DC-PMI)
  of the Phase 1 evaluation, where the answer is selected from a small
  fixed candidate set by argmax.
- ``generate(prompt, max_new_tokens, stop)``: free-form text generation.
  Used by regime 1 (verbalized forced choice), where the model produces a
  short response that is then parsed by ``src/llm/parse.py``. Also planned
  for the Phase 3 chain-of-thought analysis.

Every ``CompletionScore`` and ``GenerationResult`` carries the provenance
metadata needed to reconstruct downstream metrics without re-running the
model (model id and revision, sampling params, timestamp, optional raw
provider response). See ``.claude/CLAUDE.md`` §5.5 and §10.1, and
``docs/methodology_decisions.md``.

Adapters that genuinely cannot return sequence-level logprobs (e.g. some
hosted APIs) raise ``LogprobUnavailableError`` from ``score_completions``;
they still implement ``generate``, which is sufficient for regime 1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LogprobUnavailableError(NotImplementedError):
    """Raised when an adapter cannot return sequence-level logprobs."""


class CompletionScore(BaseModel):
    """
    The model's score for one candidate completion of a prompt.

    Captures everything needed to recompute downstream metrics (DC-PMI,
    direct likelihood, calibration, item-level confidence) without
    re-running the model.
    """

    # ``model_`` field names collide with pydantic v2's protected
    # namespace; opt out so ``model_id`` and ``model_revision`` work.
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    prompt: str
    completion: str

    sequence_logprob: float = Field(le=0.0)
    token_logprobs: list[float] = Field(default_factory=list)
    n_completion_tokens: int = Field(ge=0)

    model_id: str
    model_revision: str
    timestamp_utc: datetime
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None


class GenerationResult(BaseModel):
    """
    A single free-form generation from a model, with provenance.

    Used by regime 1 (verbalized forced choice): the model produces a short
    response that names its chosen option, which downstream code parses
    with ``src/llm/parse.parse_letter_choice``.

    Per-token logprobs and the generated token-id sequence are optional —
    some backends expose them, some do not. Downstream analysis must not
    assume they are present.
    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    prompt: str
    generated_text: str

    generated_token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None

    finish_reason: str | None = None

    model_id: str
    model_revision: str
    timestamp_utc: datetime
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None


class ModelAdapter(ABC):
    """
    Abstract base for any model runtime used in this project.

    Subclasses must set the class attributes ``model_id`` (canonical name,
    e.g. ``"Qwen/Qwen2.5-1.5B-Instruct"``) and ``model_revision`` (HF
    revision hash, GGUF file SHA, or provider-side snapshot id) so every
    ``CompletionScore`` and ``GenerationResult`` is unambiguously
    attributable.

    Both ``score_completions`` and ``generate`` are abstract. A backend
    that cannot return sequence-level logprobs (some hosted APIs) still
    implements ``score_completions`` but raises ``LogprobUnavailableError``
    from it; ``generate`` must always be implemented.
    """

    model_id: str
    model_revision: str

    @abstractmethod
    def score_completions(
        self,
        prompt: str,
        completions: list[str],
    ) -> list[CompletionScore]:
        """
        Return one CompletionScore per candidate, in input order.

        Parameters
        ----------
        prompt : str
            The shared prefix on which every candidate is conditioned.
        completions : list[str]
            Candidate continuations to score.

        Returns
        -------
        list[CompletionScore]
            Same length and order as ``completions``.

        Raises
        ------
        LogprobUnavailableError
            If the underlying runtime cannot return sequence-level
            logprobs.
        """
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        """
        Generate a free-form continuation from the prompt.

        Parameters
        ----------
        prompt : str
            The prompt to condition on.
        max_new_tokens : int, default 64
            Hard cap on tokens generated. 64 is intentionally short — the
            regime-1 use-case expects responses like ``"(c)"`` or
            ``"The answer is (c)."``, not free-form essays.
        stop : list[str] | None, default None
            Optional list of stop strings. The runtime stops generation at
            the first occurrence of any of these in the generated text.
            ``None`` means generate until ``max_new_tokens`` or EOS.

        Returns
        -------
        GenerationResult
            Generated text plus provenance metadata. ``token_logprobs`` and
            ``generated_token_ids`` are optional — see ``GenerationResult``.
        """
        ...
