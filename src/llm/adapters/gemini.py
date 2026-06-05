"""
src/llm/adapters/gemini.py

ModelAdapter implementation backed by Google's Gemini API via the
``google-genai`` SDK (``from google import genai``). Used for the
hosted-model arm of the Phase-1 evaluation.

Scope: REGIME 1 ONLY (verbalized forced choice).
-------------------------------------------------
A hosted chat API like Gemini returns logprobs only for tokens the model
*itself generated* (plus top-K alternatives at each step); it cannot
score an arbitrary supplied continuation, i.e. it cannot return
``log P(option_content_string | prompt)`` for a fixed candidate set. That
is exactly what regimes 2 (raw max-likelihood) and 3 (DC-PMI) require, and
it is what the local ``HFTransformersAdapter`` provides via a forward pass
over ``prompt + completion``. Therefore:

- ``generate(...)``           — fully implemented (regime 1, incl. the
  Phase-2 CoT variant, which differs only in the *prompt*).
- ``score_completions(...)``  — raises :class:`LogprobUnavailableError`.

The runner (:func:`src.runners.phase1.run_phase1`) catches that error once
and runs regime 1 only for this adapter. See
``docs/methodology_decisions.md`` (2026-06-04 Gemini adapter entry).

Thinking budget
---------------
Gemini 2.5 Flash is a *thinking* model: by default it spends hidden
"thinking" tokens before answering. Two reasons we disable thinking by
default (``thinking_budget=0``):

1. The no-CoT regime-1 condition must be a genuine *no*-CoT condition;
   hidden reasoning would confound the no-CoT vs CoT contrast (the same
   "reasoning is always on" problem that affects distilled reasoning
   models). The CoT condition elicits *visible* reasoning through the
   prompt, mirroring how the local models are treated.
2. With thinking on, hidden tokens can exhaust ``max_output_tokens`` and
   return empty visible text (``finish_reason=MAX_TOKENS``), breaking the
   letter-choice parse.

``thinking_budget=0`` fully disables thinking on Gemini 2.5 *Flash*. Note
2.5 *Pro* cannot go below its minimum budget; pass ``thinking_budget=None``
there to use the model's dynamic default. This is a documented modelling
choice, not a methodological necessity — see the methodology log.

Reproducibility (see ``.claude/CLAUDE.md`` §5.5, §10.1)
------------------------------------------------------
- ``temperature=0`` by default.
- The full raw API response is serialized into ``GenerationResult.raw_response``
  so re-analysis never needs to re-call the API.
- ``model_revision`` is set to the provider-resolved ``model_version`` of
  each response (e.g. ``"gemini-2.5-flash"`` may resolve to a dated
  snapshot), giving unambiguous provenance.
- Transient failures (5xx, 429) are retried with exponential backoff
  (``tenacity``).
- A call counter / budget guard raises before exceeding ``max_calls``.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from src.llm.adapter import (
    CompletionScore,
    GenerationResult,
    LogprobUnavailableError,
    ModelAdapter,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

# HTTP status codes worth retrying: rate limit + transient server errors.
_RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})


class GeminiBudgetError(RuntimeError):
    """
    Raised by the budget guard when ``max_calls`` is reached.

    A subclass of ``RuntimeError`` so existing handlers still catch it,
    but distinct enough that the runner / CLI can stop *cleanly* (e.g. the
    free-tier daily cap) rather than treat it as a crash.
    """


class GeminiAdapter(ModelAdapter):
    """
    Generate with a Gemini model over the ``google-genai`` SDK.

    Parameters
    ----------
    model_id : str, optional
        Gemini model name (default ``"gemini-2.5-flash"``).
    api_key : str, optional
        API key. If omitted (and ``client`` is not injected), it is read
        from the ``GEMINI_API_KEY`` then ``GOOGLE_API_KEY`` environment
        variables, loading a project ``.env`` first. Raises ``ValueError``
        if none is found.
    client : google.genai.Client, optional
        Pre-built client, mainly for testing. When given, ``api_key`` and
        the environment are ignored.
    temperature : float, optional
        Sampling temperature (default ``0.0`` for deterministic scoring).
    thinking_budget : int or None, optional
        Hidden-reasoning token budget. ``0`` (default) disables thinking
        on Gemini 2.5 Flash; ``None`` leaves the model's dynamic default;
        a positive int caps the thinking tokens. See the module docstring.
    max_calls : int or None, optional
        Budget guard: raise ``RuntimeError`` before issuing the
        ``max_calls``-th ``generate`` call. ``None`` (default) means no
        cap.
    max_retries : int, optional
        Maximum attempts per call on transient (5xx / 429) failures
        (default 6, with exponential backoff up to ~70 s — enough to ride
        out a per-minute rate-limit window).
    min_seconds_between_calls : float, optional
        Minimum wall-clock spacing between successive ``generate`` calls,
        enforced by sleeping before each call. Proactive client-side rate
        limiting for tier caps — e.g. the free tier's 5 requests/min needs
        ~13. Default 0.0 (no throttle). Pairs with ``max_calls`` for a
        daily-quota drip; the runner's JSONL cache makes the drip resume
        across days without repeating completed calls.
    sampling_params : dict, optional
        Extra provenance recorded into every ``GenerationResult``.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_GEMINI_MODEL,
        *,
        api_key: str | None = None,
        client: genai.Client | None = None,
        temperature: float = 0.0,
        thinking_budget: int | None = 0,
        max_calls: int | None = None,
        max_retries: int = 6,
        min_seconds_between_calls: float = 0.0,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        if client is None:
            load_dotenv()
            resolved_key = (
                api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            if not resolved_key:
                raise ValueError(
                    "No Gemini API key found. Set GEMINI_API_KEY (or "
                    "GOOGLE_API_KEY) in your environment / .env file, or pass "
                    "api_key=... to GeminiAdapter."
                )
            client = genai.Client(api_key=resolved_key)
        self._client = client

        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        if max_calls is not None and max_calls < 1:
            raise ValueError(f"max_calls must be >= 1 or None, got {max_calls}")
        if min_seconds_between_calls < 0:
            raise ValueError(
                f"min_seconds_between_calls must be >= 0, "
                f"got {min_seconds_between_calls}"
            )

        self.model_id = model_id
        # Provisional; each GenerationResult carries the provider-resolved
        # model_version of its own response (set in `generate`).
        self.model_revision = model_id
        self.temperature = float(temperature)
        self.thinking_budget = thinking_budget
        self.max_calls = max_calls
        self.max_retries = max_retries
        self.min_seconds_between_calls = float(min_seconds_between_calls)
        self._n_calls = 0
        self._last_call_monotonic: float | None = None

        self.sampling_params = {
            **(sampling_params or {}),
            "backend": "google-genai",
            "genai_version": getattr(genai, "__version__", "unknown"),
            "temperature": self.temperature,
            "thinking_budget": thinking_budget,
        }

    @property
    def n_calls(self) -> int:
        """Number of successful ``generate`` calls issued so far."""
        return self._n_calls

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
            Gemini cannot return ``log P(completion | prompt)`` for an
            arbitrary supplied continuation, so regimes 2 (raw logprob)
            and 3 (DC-PMI) are unavailable for this backend.
        """
        raise LogprobUnavailableError(
            "GeminiAdapter cannot score arbitrary completions: the Gemini "
            "API exposes logprobs only for tokens it generated, not for a "
            "supplied candidate string. Regimes 2 (raw logprob) and 3 "
            "(DC-PMI) require local model access (HFTransformersAdapter)."
        )

    # ----- regime 1: free-form generation -----

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        self._check_budget()
        self._respect_rate_limit()

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=max_new_tokens,
            stop_sequences=list(stop) if stop else None,
        )
        if self.thinking_budget is not None:
            config.thinking_config = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )

        response = self._generate_with_retry(prompt, config)
        self._n_calls += 1

        finish_reason = _map_finish_reason(_first_finish_reason(response))
        model_version = getattr(response, "model_version", None) or self.model_id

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

    # ----- internals -----

    def _check_budget(self) -> None:
        if self.max_calls is not None and self._n_calls >= self.max_calls:
            raise GeminiBudgetError(
                f"Gemini API budget guard tripped: already issued "
                f"{self._n_calls} call(s), max_calls={self.max_calls}. "
                f"Raise max_calls to continue."
            )

    def _respect_rate_limit(self) -> None:
        """
        Sleep so successive ``generate`` calls are at least
        ``min_seconds_between_calls`` apart (proactive client-side rate
        limiting; no-op when the interval is 0).
        """
        if self.min_seconds_between_calls <= 0:
            return
        if self._last_call_monotonic is not None:
            wait = self.min_seconds_between_calls - (
                time.monotonic() - self._last_call_monotonic
            )
            if wait > 0:
                time.sleep(wait)
        self._last_call_monotonic = time.monotonic()

    def _generate_with_retry(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        """Call ``generate_content`` with exponential-backoff retry on
        transient (5xx / 429) failures. Non-transient errors are not
        retried and propagate immediately (fail loud, per §6.1)."""
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable),
            wait=wait_random_exponential(multiplier=2, max=70),
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        )
        return retrying(
            self._client.models.generate_content,
            model=self.model_id,
            contents=prompt,
            config=config,
        )


def _is_retryable(exc: BaseException) -> bool:
    """True for Gemini API errors with a transient HTTP status code."""
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _RETRYABLE_CODES
    return False


def _first_finish_reason(response: types.GenerateContentResponse) -> Any:
    """Finish reason of the first candidate, or None if there are none."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    return getattr(candidates[0], "finish_reason", None)


def _map_finish_reason(finish_reason: Any) -> str | None:
    """
    Map a Gemini ``FinishReason`` (enum or string) to the project's
    vocabulary. Only ``MAX_TOKENS`` needs an exact mapping: the runner
    keys its truncation-aware parse on ``finish_reason == "max_new_tokens"``
    (see ``src/runners/phase1.py`` and the 2026-05-28 methodology entry).
    Everything else is lower-cased as-is.
    """
    if finish_reason is None:
        return None
    name = getattr(finish_reason, "name", str(finish_reason))
    return {"MAX_TOKENS": "max_new_tokens", "STOP": "stop"}.get(name, name.lower())


def _extract_text(response: types.GenerateContentResponse) -> str:
    """
    Concatenate the visible text parts of the first candidate.

    Avoids ``response.text`` (which warns/raises when a candidate has no
    text parts, e.g. a SAFETY stop) and skips any ``thought`` parts so
    hidden reasoning never leaks into the parsed answer.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = (getattr(content, "parts", None) or []) if content is not None else []
    return "".join(
        part.text
        for part in parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )


def _response_to_dict(response: types.GenerateContentResponse) -> dict[str, Any]:
    """Best-effort JSON-safe serialization of the raw provider response."""
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", exclude_none=True)
        except TypeError:
            return dump()
    to_json = getattr(response, "to_json_dict", None)
    if callable(to_json):
        return to_json()
    return {}


def _smoke_test() -> None:
    """
    Live end-to-end smoke test (hits the real Gemini API — uses your
    quota). Loads one circle-conclusion and one point-conclusion item
    from ``stimuli_phase1.csv``, renders the Phase-1 prompt, runs
    ``generate`` + ``parse_letter_choice``, and confirms
    ``score_completions`` raises ``LogprobUnavailableError``.

    Not a pytest test (needs a network + a real API key). Run manually::

        python -m src.llm.adapters.gemini
    """
    import sys

    import pandas as pd

    from src.config import DATA_PROCESSED
    from src.llm.parse import parse_letter_choice
    from src.llm.prompts import get_option_letters, render_full_prompt

    sys.stdout.reconfigure(encoding="utf-8")

    print(f"Constructing GeminiAdapter(model_id={DEFAULT_GEMINI_MODEL!r})...")
    adapter = GeminiAdapter(max_calls=4)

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
        gen = adapter.generate(prompt, max_new_tokens=64)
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
