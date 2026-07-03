"""
src/llm/adapters/openai_chat.py

ModelAdapter implementation backed by OpenAI models via the official
``openai`` SDK's **Responses API** (``client.responses.create``). Used for the
hosted-model arm of the Phase-1 evaluation, alongside ``GeminiAdapter`` and
``ClaudeAdapter``. The Responses API is OpenAI's current default surface for
the GPT-5.x reasoning models and cleanly separates hidden reasoning items from
the visible message text (analogous to Gemini's "thought" parts).

Scope: REGIME 1 ONLY (verbalized forced choice).
-------------------------------------------------
The Responses API returns log-probabilities only for tokens it *generated* (and
only when ``top_logprobs`` is requested); reasoning models do not return them at
all. It cannot return ``log P(option_content_string | prompt)`` for a fixed
candidate set — the "echo prompt-token logprobs" capability of the old
Completions endpoint is gone. That score is exactly what regimes 2 (raw
max-likelihood) and 3 (DC-PMI) require and what the local
``HFTransformersAdapter`` provides. Therefore:

- ``generate(...)``           — fully implemented (regime 1, incl. the Phase-2
  CoT variant, which differs only in the *prompt*).
- ``score_completions(...)``  — raises :class:`LogprobUnavailableError`.

The runner (:func:`src.runners.phase1.run_phase1`) catches that error once and
runs regime 1 only for this backend. See ``docs/methodology_decisions.md`` (the
hosted-API adapters entry).

Reasoning effort
----------------
GPT-5.x are *reasoning* models: they spend hidden reasoning tokens before
answering. We set ``reasoning_effort="none"`` by default for the same two
reasons as the Gemini thinking budget:

1. The no-CoT regime-1 condition must be a genuine *no*-CoT condition; hidden
   reasoning would confound the no-CoT vs CoT contrast. The CoT condition
   elicits *visible* reasoning through the prompt, exactly as for the local
   models.
2. With reasoning on, hidden tokens consume ``max_output_tokens`` and can leave
   the response ``incomplete`` with an empty visible message.

``"none"`` is supported by GPT-5.4 / 5.5; older GPT-5 models spell the minimum
``"minimal"``. ``"model-default"`` omits the ``reasoning`` parameter entirely
(use for non-reasoning models such as ``gpt-4o``, which reject it). This is a
documented modelling choice — see the methodology log.

Reproducibility (see ``.claude/CLAUDE.md`` §5.5, §10.1)
------------------------------------------------------
- ``temperature`` is **not** sent: reasoning models reject it (HTTP 400).
- The full raw API response is serialized into ``GenerationResult.raw_response``
  so re-analysis never needs to re-call the API.
- ``model_revision`` is set to the provider-resolved ``response.model`` (a dated
  snapshot), giving unambiguous provenance.
- ``store=False``: responses are not persisted server-side (we keep the raw
  response locally; no reliance on OpenAI-side state).
- Transient failures (5xx, 429) are retried with exponential backoff by the
  ``openai`` SDK itself (configurable via ``max_retries``).
- A call counter / budget guard raises before exceeding ``max_calls``.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import openai
from dotenv import load_dotenv

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    ModelAdapter,
)
from src.llm.adapters._hosted import CallBudget, logprob_unavailable

DEFAULT_OPENAI_MODEL = "gpt-5.4"

# Sentinel: omit the ``reasoning`` parameter entirely (non-reasoning models).
REASONING_MODEL_DEFAULT = "model-default"


class OpenAIAdapter(ModelAdapter):
    """
    Generate with an OpenAI model over the ``openai`` SDK Responses API.

    Parameters
    ----------
    model_id : str, optional
        OpenAI model id (default ``"gpt-5.4"``). The user normally selects this
        via ``--model``.
    api_key : str, optional
        API key. If omitted (and ``client`` is not injected), it is read from
        the ``OPENAI_API_KEY`` environment variable, loading a project ``.env``
        first. Raises ``ValueError`` if none is found.
    client : openai.OpenAI, optional
        Pre-built client, mainly for testing. When given, ``api_key`` and the
        environment are ignored.
    reasoning_effort : str, optional
        Hidden-reasoning effort (default ``"none"``; see the module docstring).
        One of ``"none"``, ``"minimal"``, ``"low"``, ``"medium"``, ``"high"``,
        ``"xhigh"``, or ``"model-default"`` (omit the parameter).
    max_calls : int or None, optional
        Budget guard: raise before issuing the ``max_calls``-th ``generate``
        call. ``None`` (default) means no cap.
    max_retries : int, optional
        Passed to the ``openai`` client; max transient-failure retries with
        exponential backoff (default 6).
    min_seconds_between_calls : float, optional
        Minimum wall-clock spacing between successive ``generate`` calls
        (client-side rate limiting). Default 0.0 (no throttle).
    sampling_params : dict, optional
        Extra provenance recorded into every ``GenerationResult``.
    """

    _VALID_EFFORTS = frozenset(
        {"none", "minimal", "low", "medium", "high", "xhigh", REASONING_MODEL_DEFAULT}
    )

    def __init__(
        self,
        model_id: str = DEFAULT_OPENAI_MODEL,
        *,
        api_key: str | None = None,
        client: openai.OpenAI | None = None,
        reasoning_effort: str = "none",
        max_calls: int | None = None,
        max_retries: int = 6,
        min_seconds_between_calls: float = 0.0,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        if reasoning_effort not in self._VALID_EFFORTS:
            raise ValueError(
                f"reasoning_effort must be one of {sorted(self._VALID_EFFORTS)}, "
                f"got {reasoning_effort!r}"
            )
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")

        if client is None:
            load_dotenv()
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "No OpenAI API key found. Set OPENAI_API_KEY in your "
                    "environment / .env file, or pass api_key=... to "
                    "OpenAIAdapter."
                )
            client = openai.OpenAI(api_key=resolved_key, max_retries=max_retries)
        self._client = client

        self.model_id = model_id
        # Provisional; each GenerationResult carries the provider-resolved
        # response.model of its own response (set in `generate`).
        self.model_revision = model_id
        self.reasoning_effort = reasoning_effort
        self._budget = CallBudget(max_calls, min_seconds_between_calls)

        self.sampling_params = {
            **(sampling_params or {}),
            "backend": "openai-responses",
            "openai_version": getattr(openai, "__version__", "unknown"),
            "reasoning_effort": reasoning_effort,
        }

    @property
    def n_calls(self) -> int:
        """Number of successful ``generate`` calls issued so far."""
        return self._budget.n_calls

    # ----- regimes 2 / 3: not available on a hosted chat API -----

    def score_completions(
        self,
        prompt: str,
        completions: list[str],
    ) -> list[CompletionScore]:
        """
        Always raises — see the module docstring.

        Raises
        ------
        LogprobUnavailableError
            The Responses API cannot return ``log P(completion | prompt)`` for a
            supplied continuation, so regimes 2 (raw logprob) and 3 (DC-PMI) are
            unavailable for this backend.
        """
        raise logprob_unavailable("OpenAIAdapter")

    # ----- regime 1: free-form generation -----

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if stop:
            # The Responses API has no stop-sequence parameter (unlike Chat
            # Completions). The Phase-1 runner never passes `stop`, so fail loud
            # rather than silently ignore it (CLAUDE.md §6.1).
            raise NotImplementedError(
                "OpenAIAdapter (Responses API) does not support stop sequences; "
                "the Phase-1 runner does not pass `stop`."
            )

        self._budget.before_call()

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "input": prompt,
            "max_output_tokens": max_new_tokens,
            "store": False,
        }
        if self.reasoning_effort != REASONING_MODEL_DEFAULT:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        response = self._client.responses.create(**kwargs)
        self._budget.record_call()

        finish_reason = _map_finish_reason(response)
        model_version = getattr(response, "model", None) or self.model_id

        return GenerationResult(
            prompt=prompt,
            generated_text=_extract_text(response),
            generated_token_ids=None,
            token_logprobs=None,
            finish_reason=finish_reason,
            model_id=self.model_id,
            model_revision=model_version,
            timestamp_utc=datetime.now(timezone.utc),
            sampling_params={
                **self.sampling_params,
                "max_new_tokens": max_new_tokens,
                "stop": None,
            },
            raw_response=_response_to_dict(response),
        )


def _map_finish_reason(response: Any) -> str | None:
    """
    Map a Responses-API ``status`` to the project's vocabulary.

    ``status == "completed"`` -> ``"stop"``. ``status == "incomplete"`` with
    ``incomplete_details.reason == "max_output_tokens"`` -> ``"max_new_tokens"``
    (the runner keys its truncation-aware parse on this value — see
    ``src/runners/phase1.py`` and the 2026-05-28 methodology entry). Any other
    incomplete reason is returned as-is; an unknown status is lower-cased.
    """
    status = getattr(response, "status", None)
    if status == "completed":
        return "stop"
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) if details is not None else None
        if reason == "max_output_tokens":
            return "max_new_tokens"
        return str(reason) if reason is not None else "incomplete"
    return str(status).lower() if status is not None else None


def _extract_text(response: Any) -> str:
    """
    Return the visible message text, skipping hidden reasoning items.

    ``Response.output_text`` is the SDK convenience property that concatenates
    the ``output_text`` parts of ``message`` items and ignores ``reasoning``
    items, so hidden reasoning never leaks into the parsed answer. When the
    response is ``incomplete`` because reasoning consumed the whole token budget
    (no ``message`` item emitted), this is the empty string — which the
    letter-choice parser records as a parse failure (fail-soft).
    """
    return getattr(response, "output_text", "") or ""


def _response_to_dict(response: Any) -> dict[str, Any]:
    """Best-effort JSON-safe serialization of the raw provider response."""
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", exclude_none=True)
        except TypeError:
            return dump()
    to_dict = getattr(response, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return {}


def _smoke_test() -> None:
    """
    Live end-to-end smoke test (hits the real OpenAI API — uses your quota /
    spend). Loads one circle-conclusion and one point-conclusion item from
    ``stimuli_phase1.csv``, renders the Phase-1 prompt, runs ``generate`` +
    ``parse_letter_choice``, and confirms ``score_completions`` raises
    ``LogprobUnavailableError``.

    Not a pytest test (needs a network + a real API key). Run manually::

        python -m src.llm.adapters.openai_chat
    """
    import sys

    import pandas as pd

    from src.config import DATA_PROCESSED
    from src.llm.adapter import LogprobUnavailableError
    from src.llm.parse import parse_letter_choice
    from src.llm.prompts import get_option_letters, render_full_prompt

    sys.stdout.reconfigure(encoding="utf-8")

    print(f"Constructing OpenAIAdapter(model_id={DEFAULT_OPENAI_MODEL!r})...")
    adapter = OpenAIAdapter(max_calls=4)

    try:
        adapter.score_completions("p", ["a"])
    except LogprobUnavailableError:
        print("  score_completions correctly raised LogprobUnavailableError.")
    else:  # pragma: no cover - smoke-test guard
        raise AssertionError("score_completions should have raised")

    df = pd.read_csv(
        DATA_PROCESSED / "stimuli_phase1.csv",
        encoding="utf-8",
        keep_default_na=False,
    )
    sample = df[df.item_id.isin(["inv_001", "inv_019"])]

    for _, row in sample.iterrows():
        n_conc = int(row.n_conclusions)
        premises = [row[f"premise_{i}"] for i in range(1, 5)]
        candidates = [row[f"conclusion_{i}"] for i in range(1, n_conc + 1)]
        prompt = render_full_prompt(premises, candidates)

        print("=" * 70)
        print(f"item_id={row.item_id}  family={row.inference_family}")
        gen = adapter.generate(prompt, max_new_tokens=1536)
        letters = get_option_letters(n_conc)
        parsed = parse_letter_choice(gen.generated_text, letters)
        print(f"  model_revision = {gen.model_revision}")
        print(f"  finish_reason  = {gen.finish_reason}")
        print(f"  generated_text = {gen.generated_text!r}")
        correct_idx = int(row.correct_answer_index)
        if parsed is not None:
            verdict = "CORRECT" if parsed == correct_idx else "WRONG"
            print(
                f"  parsed = ({letters[parsed]})  "
                f"correct=({letters[correct_idx]})  {verdict}"
            )
        else:
            print("  parsed = None  → PARSE FAILURE")

    print(f"\nTotal API calls issued: {adapter.n_calls}")


if __name__ == "__main__":
    _smoke_test()
