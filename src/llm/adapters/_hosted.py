"""
src/llm/adapters/_hosted.py

Shared infrastructure for hosted-API ``ModelAdapter`` implementations
(:class:`~src.llm.adapters.openai_chat.OpenAIAdapter`,
:class:`~src.llm.adapters.claude.ClaudeAdapter`).

The pre-existing :class:`~src.llm.adapters.gemini.GeminiAdapter` predates this
module and keeps its own equivalents; it is intentionally left untouched (no
refactor risk).

All hosted backends share two operational concerns that have nothing to do with
the provider's wire format:

- a per-run *budget guard* that stops cleanly before issuing more than
  ``max_calls`` generation calls (avoids surprise spend; see
  ``.claude/CLAUDE.md`` §10.1), and
- client-side *rate limiting* that spaces successive calls by at least
  ``min_seconds_between_calls`` (free-tier drip / per-minute caps).

They also share one methodological fact: a hosted chat API cannot score an
arbitrary supplied continuation, so ``score_completions`` is unavailable
(regimes 2 / 3). :func:`logprob_unavailable` builds the standard error for that.
"""

from __future__ import annotations

import time

from src.llm.adapter import LogprobUnavailableError


class HostedBudgetError(RuntimeError):
    """
    Raised by :class:`CallBudget` when ``max_calls`` is reached.

    A subclass of ``RuntimeError`` so generic handlers still catch it, but
    distinct enough that the runner / CLI can stop a run *cleanly* (e.g. a
    free-tier daily cap) rather than treat it as a crash. Mirrors the role of
    ``GeminiAdapter``'s ``GeminiBudgetError``.
    """


class CallBudget:
    """
    Per-run call-budget guard plus client-side rate limiter for hosted APIs.

    Parameters
    ----------
    max_calls : int or None
        Raise :class:`HostedBudgetError` before issuing the ``max_calls``-th
        call. ``None`` means no cap.
    min_seconds_between_calls : float
        Minimum wall-clock spacing between successive calls, enforced by
        sleeping before each one. ``0.0`` disables throttling.

    Notes
    -----
    Call :meth:`before_call` immediately *before* each API call and
    :meth:`record_call` immediately *after* a successful one. ``n_calls``
    reports how many succeeded. The budget is checked against the count of
    *successful* calls, so a failed call does not consume budget — matching the
    ``GeminiAdapter`` semantics the existing tests lock in.
    """

    def __init__(
        self,
        max_calls: int | None,
        min_seconds_between_calls: float,
    ) -> None:
        if max_calls is not None and max_calls < 1:
            raise ValueError(f"max_calls must be >= 1 or None, got {max_calls}")
        if min_seconds_between_calls < 0:
            raise ValueError(
                f"min_seconds_between_calls must be >= 0, "
                f"got {min_seconds_between_calls}"
            )
        self.max_calls = max_calls
        self.min_seconds_between_calls = float(min_seconds_between_calls)
        self._n_calls = 0
        self._last_call_monotonic: float | None = None

    @property
    def n_calls(self) -> int:
        """Number of successful calls recorded so far."""
        return self._n_calls

    def before_call(self) -> None:
        """Enforce the budget guard, then the rate-limit spacing."""
        self._check_budget()
        self._respect_rate_limit()

    def record_call(self) -> None:
        """Record one successful call (increments ``n_calls``)."""
        self._n_calls += 1

    def _check_budget(self) -> None:
        if self.max_calls is not None and self._n_calls >= self.max_calls:
            raise HostedBudgetError(
                f"API budget guard tripped: already issued {self._n_calls} "
                f"call(s), max_calls={self.max_calls}. Raise max_calls to "
                f"continue."
            )

    def _respect_rate_limit(self) -> None:
        """
        Sleep so successive calls are at least ``min_seconds_between_calls``
        apart (no-op when the interval is 0). Identical timing logic to
        ``GeminiAdapter._respect_rate_limit``.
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


def logprob_unavailable(provider: str) -> LogprobUnavailableError:
    """
    Build the standard :class:`LogprobUnavailableError` for a hosted chat API.

    A hosted chat API returns logprobs only for tokens it *generated* (if at
    all), never for an arbitrary supplied continuation, so it cannot return
    ``log P(completion | prompt)`` for a fixed candidate set. That is exactly
    what regimes 2 (raw logprob) and 3 (DC-PMI) need. See the adapter module
    docstrings and ``docs/methodology_decisions.md``.

    Parameters
    ----------
    provider : str
        Human-readable backend name, e.g. ``"OpenAIAdapter"``.
    """
    return LogprobUnavailableError(
        f"{provider} cannot score arbitrary completions: a hosted chat API "
        f"does not expose log P(completion | prompt) for a supplied candidate "
        f"string. Regimes 2 (raw logprob) and 3 (DC-PMI) require local model "
        f"access (HFTransformersAdapter)."
    )
