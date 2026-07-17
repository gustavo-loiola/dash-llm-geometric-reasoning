"""
src/llm/usage.py

Read token counts out of a stored raw API response, one provider shape at a time.

Why this module exists
----------------------
Two different quantities are called "how many tokens did the model produce",
and conflating them would silently corrupt every effort analysis:

- **whole generation** (trace + answer). For self-hosted models this is
  ``len(generated_token_ids)``; every hosted provider reports it under its own
  key.
- **reasoning trace only**. Reported *only* by providers that run a native
  thinking pass, and never equal to the whole generation, because a think
  response always has an answer span after the trace.

``extract_token_usage`` returns both as **separately named fields** and never
derives one from the other. A provider that does not report a trace count gets
``n_reasoning_tokens=None``: absent, not zero, and not backfilled from the
whole-generation count.

Dispatch is on ``sampling_params["backend"]``, an explicit provenance marker
already written into every row on disk, rather than on the shape of the JSON.
Sniffing the shape would silently mis-read a provider whose schema changed;
dispatching on a recorded string fails loudly instead.

The provider shapes are not guesses. Each was read off a real row in
``results/raw-frontier/`` on 2026-07-17 and is pinned by a fixture in
``tests/test_usage_extraction.py``:

===========================  =========================  ==============================
backend                      whole generation           reasoning trace
===========================  =========================  ==============================
``DeepSeek-chat-completions`` ``usage.completion_tokens`` ``usage.completion_tokens_details.reasoning_tokens``
``Qwen-chat-completions``     final chunk's ``usage``    final chunk's ``...reasoning_tokens``
``openai-responses``          ``usage.output_tokens``    ``usage.output_tokens_details.reasoning_tokens``
``anthropic``                 ``usage.output_tokens``    ``usage.output_tokens_details.thinking_tokens``
``google-genai``              ``usage_metadata.candidates_token_count``  not reported
(absent)                      ``len(generated_token_ids)``  not reported
===========================  =========================  ==============================

Two traps this module is built around
-------------------------------------
1. **Qwen streams.** Its ``raw_response`` is ``{"streamed": True, "chunks":
   [...]}`` and has **no top-level ``usage`` key**; the counts ride on a
   usage-only final chunk (see ``qwen.py:307-309``). A "just read
   ``raw_response['usage']``" fallback returns ``None`` for it and quietly
   drops a third of the think panel.
2. **A missing ``backend`` key means self-hosted, not "unknown".**
   ``hf_transformers.py:147`` records no backend, and 17k+ rows already on disk
   depend on that branch resolving. An *unrecognised* backend, by contrast,
   raises: a new provider must make an explicit decision here rather than
   silently yielding NaN (CLAUDE.md §6.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Provenance strings written by each adapter into ``sampling_params["backend"]``.
BACKEND_DEEPSEEK = "DeepSeek-chat-completions"
BACKEND_QWEN = "Qwen-chat-completions"
BACKEND_OPENAI = "openai-responses"
BACKEND_ANTHROPIC = "anthropic"
BACKEND_GEMINI = "google-genai"
BACKEND_HF = "hf-transformers"

#: Backends whose rows predate the ``backend`` provenance key. ``None`` maps to
#: the self-hosted branch so the existing corpus keeps resolving; see module
#: docstring, trap 2.
LOCAL_BACKENDS: frozenset[str | None] = frozenset({None, BACKEND_HF})

KNOWN_BACKENDS: frozenset[str | None] = LOCAL_BACKENDS | frozenset(
    {
        BACKEND_DEEPSEEK,
        BACKEND_QWEN,
        BACKEND_OPENAI,
        BACKEND_ANTHROPIC,
        BACKEND_GEMINI,
    }
)


@dataclass(frozen=True)
class TokenUsage:
    """
    Token counts for one generation, with the two quantities kept apart.

    Attributes
    ----------
    n_generated_tokens : int | None
        Tokens in the **whole** generation (reasoning trace plus answer), or
        ``None`` when the provider reports no count.
    n_reasoning_tokens : int | None
        Tokens in the **reasoning trace only**. ``None`` means the provider does
        not report the quantity (e.g. Gemini), which is different from ``0``,
        meaning the provider reports it and the model did no thinking.

        Equal to ``n_generated_tokens`` only when the generation was **truncated
        mid-trace**: the model spent the whole budget thinking and never emitted
        an answer span. Such a row is a *censored* observation (true effort is
        ">= the cap", unknown) and must be excluded from any effort analysis
        rather than read as a measurement. Verified on 2026-07-17: exactly 4 rows
        on disk do this, all at cap=8192 with ``finish_reason="max_new_tokens"``
        and no parsed answer, and all outside the H1 item pool.
    usage_source : str
        Which provider shape produced these numbers. Carried into the feature
        table so a cross-backend contrast can assert homogeneity.
    """

    n_generated_tokens: int | None
    n_reasoning_tokens: int | None
    usage_source: str

    def __post_init__(self) -> None:
        for name in ("n_generated_tokens", "n_reasoning_tokens"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if (
            self.n_generated_tokens is not None
            and self.n_reasoning_tokens is not None
            and self.n_reasoning_tokens > self.n_generated_tokens
        ):
            raise ValueError(
                "n_reasoning_tokens must not exceed n_generated_tokens "
                f"(the trace is part of the generation), got "
                f"{self.n_reasoning_tokens} > {self.n_generated_tokens}. "
                "This usually means a whole-generation count was wired into the "
                "trace-only field."
            )


def _as_int(value: Any) -> int | None:
    """Coerce a provider's count to ``int``, mapping absent/null to ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _dig(mapping: Any, *keys: str) -> Any:
    """Walk nested dict keys, returning ``None`` at the first missing level."""
    current = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _final_usage_chunk(raw_response: dict[str, Any]) -> dict[str, Any] | None:
    """
    Return the usage payload of a streamed response.

    Qwen's ``generate_reasoning`` streams, so the counts arrive on a usage-only
    final chunk rather than at the top level (``qwen.py:307-309``). Scanning from
    the end finds it without assuming it is exactly last.
    """
    chunks = raw_response.get("chunks")
    if not isinstance(chunks, list):
        return None
    for chunk in reversed(chunks):
        usage = chunk.get("usage") if isinstance(chunk, dict) else None
        if isinstance(usage, dict):
            return usage
    return None


def extract_token_usage(
    raw_response: dict[str, Any] | None,
    sampling_params: dict[str, Any] | None,
    generated_token_ids: list[int] | None = None,
) -> TokenUsage:
    """
    Read whole-generation and reasoning-trace token counts from a stored response.

    Parameters
    ----------
    raw_response : dict | None
        The provider's response as stored in ``generations.jsonl``. ``None`` is
        tolerated (the self-hosted path never needs it).
    sampling_params : dict | None
        The stored sampling parameters. Only ``["backend"]`` is read, and it is
        what selects the provider shape. A missing key means self-hosted.
    generated_token_ids : list[int] | None, optional
        The generated token ids, used only on the self-hosted path where no
        usage payload exists.

    Returns
    -------
    TokenUsage
        With ``n_reasoning_tokens=None`` whenever the provider does not report a
        trace count. Never derived from ``n_generated_tokens``.

    Raises
    ------
    ValueError
        If ``sampling_params["backend"]`` is present but unrecognised. A new
        provider must be given an explicit shape here rather than silently
        yielding ``None`` and vanishing from the effort analysis.

    Notes
    -----
    This is called from two places that must never disagree: adapters populate
    ``GenerationResult`` from a live response, and ``src/16`` backfills the same
    fields from responses already on disk. Both call this function, so the
    forward and retro paths cannot drift apart.
    """
    params = sampling_params or {}
    backend = params.get("backend")

    if backend not in KNOWN_BACKENDS:
        raise ValueError(
            f"unknown backend {backend!r} in sampling_params. Add its usage shape "
            f"to src/llm/usage.py; known backends are "
            f"{sorted(str(b) for b in KNOWN_BACKENDS)}. Refusing to guess, since a "
            f"silent None here would drop the model from the effort analysis."
        )

    if backend in LOCAL_BACKENDS:
        # Self-hosted: no usage payload. The token ids ARE the whole generation,
        # and no separate trace count exists even under think (the trace is
        # inside generated_text, not separately counted by the runtime).
        whole = len(generated_token_ids) if generated_token_ids else None
        return TokenUsage(
            n_generated_tokens=whole,
            n_reasoning_tokens=None,
            usage_source="local_token_ids",
        )

    raw = raw_response or {}

    if backend == BACKEND_DEEPSEEK:
        usage = raw.get("usage")
        return TokenUsage(
            n_generated_tokens=_as_int(_dig(usage, "completion_tokens")),
            n_reasoning_tokens=_as_int(
                _dig(usage, "completion_tokens_details", "reasoning_tokens")
            ),
            usage_source="deepseek_chat",
        )

    if backend == BACKEND_QWEN:
        # Streamed (generate_reasoning) vs non-streamed (generate): the counts
        # live in different places, so read the flag rather than assuming.
        usage = _final_usage_chunk(raw) if raw.get("streamed") else raw.get("usage")
        return TokenUsage(
            n_generated_tokens=_as_int(_dig(usage, "completion_tokens")),
            n_reasoning_tokens=_as_int(
                _dig(usage, "completion_tokens_details", "reasoning_tokens")
            ),
            usage_source="qwen_streamed" if raw.get("streamed") else "qwen_chat",
        )

    if backend == BACKEND_OPENAI:
        usage = raw.get("usage")
        return TokenUsage(
            n_generated_tokens=_as_int(_dig(usage, "output_tokens")),
            n_reasoning_tokens=_as_int(
                _dig(usage, "output_tokens_details", "reasoning_tokens")
            ),
            usage_source="openai_responses",
        )

    if backend == BACKEND_ANTHROPIC:
        usage = raw.get("usage")
        return TokenUsage(
            n_generated_tokens=_as_int(_dig(usage, "output_tokens")),
            # Anthropic names the trace count "thinking_tokens", not
            # "reasoning_tokens". Same quantity, different key.
            n_reasoning_tokens=_as_int(
                _dig(usage, "output_tokens_details", "thinking_tokens")
            ),
            usage_source="anthropic_messages",
        )

    if backend == BACKEND_GEMINI:
        # Gemini reports no thinking-token count at all, even with thinking on.
        # None (absent), never 0 (reported as zero) — the distinction is what
        # keeps "we could not measure it" apart from "it did not think".
        return TokenUsage(
            n_generated_tokens=_as_int(
                _dig(raw.get("usage_metadata"), "candidates_token_count")
            ),
            n_reasoning_tokens=None,
            usage_source="gemini_none",
        )

    raise AssertionError(
        f"backend {backend!r} passed the known check but has no branch"
    )
