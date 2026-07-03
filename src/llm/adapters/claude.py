"""
src/llm/adapters/claude.py

ModelAdapter implementation backed by Anthropic's Claude models via the
official ``anthropic`` SDK (the Messages API). Used for the hosted-model arm of
the Phase-1 evaluation, alongside ``GeminiAdapter`` and ``OpenAIAdapter``.

Scope: REGIME 1 ONLY (verbalized forced choice).
-------------------------------------------------
The Anthropic Messages API exposes **no token log-probabilities at all** — not
for generated tokens and not for a supplied continuation. It therefore cannot
return ``log P(option_content_string | prompt)`` for a fixed candidate set,
which is exactly what regimes 2 (raw max-likelihood) and 3 (DC-PMI) require and
what the local ``HFTransformersAdapter`` provides via a forward pass. Therefore:

- ``generate(...)``           — fully implemented (regime 1, incl. the Phase-2
  CoT variant, which differs only in the *prompt*).
- ``score_completions(...)``  — raises :class:`LogprobUnavailableError`.

The runner (:func:`src.runners.phase1.run_phase1`) catches that error once and
runs regime 1 only for this adapter. See ``docs/methodology_decisions.md`` (the
hosted-API adapters entry).

Thinking
--------
Claude 4.x models can spend hidden "thinking" tokens before answering. We
disable thinking by default (``thinking="disabled"``) for the same two reasons
as the Gemini adapter:

1. The no-CoT regime-1 condition must be a genuine *no*-CoT condition; hidden
   reasoning would confound the no-CoT vs CoT contrast (the "reasoning is always
   on" problem). The CoT condition elicits *visible* reasoning through the
   prompt, exactly as for the local models.
2. With thinking on, hidden tokens can exhaust ``max_tokens`` and leave little
   room for the visible answer.

``thinking="disabled"`` is accepted on Claude Opus 4.8 / 4.7. Note Claude
**Fable 5** cannot disable thinking (the API returns 400); pass
``thinking="adaptive"`` there to use the model's always-on adaptive thinking.
This is a documented modelling choice, not a methodological necessity — see the
methodology log.

Reproducibility (see ``.claude/CLAUDE.md`` §5.5, §10.1)
------------------------------------------------------
- The full raw API response is serialized into ``GenerationResult.raw_response``
  so re-analysis never needs to re-call the API.
- ``model_revision`` is set to the provider-resolved ``response.model`` of each
  response (e.g. a dated snapshot), giving unambiguous provenance.
- Transient failures (5xx, 429) are retried with exponential backoff by the
  ``anthropic`` SDK itself (configurable via ``max_retries``); honouring the
  ``retry-after`` header is built in.
- A call counter / budget guard raises before exceeding ``max_calls``.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import anthropic
from dotenv import load_dotenv

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    ModelAdapter,
)
from src.llm.adapters._hosted import CallBudget, logprob_unavailable

DEFAULT_CLAUDE_MODEL = "claude-opus-4-8"

# CLI / constructor spellings for the thinking mode -> Messages API config.
# ``None`` (omit the param) is the third option, exposed as "model-default".
_THINKING_CONFIGS: dict[str, dict[str, Any] | None] = {
    "disabled": {"type": "disabled"},
    "adaptive": {"type": "adaptive"},
    "model-default": None,
}


class ClaudeAdapter(ModelAdapter):
    """
    Generate with a Claude model over the ``anthropic`` SDK (Messages API).

    Parameters
    ----------
    model_id : str, optional
        Claude model id (default ``"claude-opus-4-8"``). The user normally
        selects this via ``--model``.
    api_key : str, optional
        API key. If omitted (and ``client`` is not injected), it is read from
        the ``ANTHROPIC_API_KEY`` environment variable, loading a project
        ``.env`` first. Raises ``ValueError`` if none is found.
    client : anthropic.Anthropic, optional
        Pre-built client, mainly for testing. When given, ``api_key`` and the
        environment are ignored.
    thinking : {"disabled", "adaptive", "model-default"}, optional
        Hidden-reasoning mode (default ``"disabled"``; see the module
        docstring). ``"model-default"`` omits the ``thinking`` parameter
        entirely (use for models whose default you want, or older models that
        reject the parameter).
    max_calls : int or None, optional
        Budget guard: raise before issuing the ``max_calls``-th ``generate``
        call. ``None`` (default) means no cap.
    max_retries : int, optional
        Passed to the ``anthropic`` client; max transient-failure retries with
        exponential backoff (default 6).
    min_seconds_between_calls : float, optional
        Minimum wall-clock spacing between successive ``generate`` calls
        (client-side rate limiting). Default 0.0 (no throttle) — paid tiers
        rarely need it.
    sampling_params : dict, optional
        Extra provenance recorded into every ``GenerationResult``.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_CLAUDE_MODEL,
        *,
        api_key: str | None = None,
        client: anthropic.Anthropic | None = None,
        thinking: str | None = "disabled",
        max_calls: int | None = None,
        max_retries: int = 6,
        min_seconds_between_calls: float = 0.0,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        thinking_key = thinking if thinking is not None else "model-default"
        if thinking_key not in _THINKING_CONFIGS:
            raise ValueError(
                f"thinking must be one of {sorted(_THINKING_CONFIGS)}, "
                f"got {thinking!r}"
            )

        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")

        if client is None:
            load_dotenv()
            resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "No Anthropic API key found. Set ANTHROPIC_API_KEY in your "
                    "environment / .env file, or pass api_key=... to "
                    "ClaudeAdapter."
                )
            client = anthropic.Anthropic(api_key=resolved_key, max_retries=max_retries)
        self._client = client

        self.model_id = model_id
        # Provisional; each GenerationResult carries the provider-resolved
        # response.model of its own response (set in `generate`).
        self.model_revision = model_id
        self.thinking_mode = thinking_key
        self._thinking_config = _THINKING_CONFIGS[thinking_key]
        self._budget = CallBudget(max_calls, min_seconds_between_calls)

        self.sampling_params = {
            **(sampling_params or {}),
            "backend": "anthropic",
            "anthropic_version": getattr(anthropic, "__version__", "unknown"),
            "thinking": thinking_key,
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
            The Anthropic Messages API exposes no logprobs, so regimes 2 (raw
            logprob) and 3 (DC-PMI) are unavailable for this backend.
        """
        raise logprob_unavailable("ClaudeAdapter")

    # ----- regime 1: free-form generation -----

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

        self._budget.before_call()

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max_new_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._thinking_config is not None:
            kwargs["thinking"] = self._thinking_config
        if stop:
            kwargs["stop_sequences"] = list(stop)

        response = self._client.messages.create(**kwargs)
        self._budget.record_call()

        finish_reason = _map_stop_reason(getattr(response, "stop_reason", None))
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
                "stop": list(stop) if stop else None,
            },
            raw_response=_response_to_dict(response),
        )


def _map_stop_reason(stop_reason: Any) -> str | None:
    """
    Map an Anthropic ``stop_reason`` to the project's vocabulary. Only
    ``max_tokens`` needs an exact mapping: the runner keys its truncation-aware
    parse on ``finish_reason == "max_new_tokens"`` (see ``src/runners/phase1.py``
    and the 2026-05-28 methodology entry). Anthropic's other reasons
    (``end_turn``, ``stop_sequence``, ``refusal``, ``tool_use``, ``pause_turn``)
    are already lower_snake and pass through unchanged.
    """
    if stop_reason is None:
        return None
    name = str(stop_reason)
    return {"max_tokens": "max_new_tokens"}.get(name, name)


def _extract_text(response: anthropic.types.Message) -> str:
    """
    Concatenate the visible text of the response.

    Only ``type == "text"`` content blocks are kept; ``thinking`` /
    ``redacted_thinking`` blocks are skipped so hidden reasoning never leaks
    into the parsed answer. A refusal (``stop_reason == "refusal"``) yields an
    empty ``content`` list and therefore an empty string, which the
    letter-choice parser records as a parse failure (fail-soft, like Gemini's
    SAFETY case).
    """
    parts = getattr(response, "content", None) or []
    return "".join(
        block.text
        for block in parts
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    )


def _response_to_dict(response: anthropic.types.Message) -> dict[str, Any]:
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
    Live end-to-end smoke test (hits the real Anthropic API — uses your
    quota / spend). Loads one circle-conclusion and one point-conclusion item
    from ``stimuli_phase1.csv``, renders the Phase-1 prompt, runs ``generate`` +
    ``parse_letter_choice``, and confirms ``score_completions`` raises
    ``LogprobUnavailableError``.

    Not a pytest test (needs a network + a real API key). Run manually::

        python -m src.llm.adapters.claude
    """
    import sys

    import pandas as pd

    from src.config import DATA_PROCESSED
    from src.llm.adapter import LogprobUnavailableError
    from src.llm.parse import parse_letter_choice
    from src.llm.prompts import get_option_letters, render_full_prompt

    sys.stdout.reconfigure(encoding="utf-8")

    print(f"Constructing ClaudeAdapter(model_id={DEFAULT_CLAUDE_MODEL!r})...")
    adapter = ClaudeAdapter(max_calls=4)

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
