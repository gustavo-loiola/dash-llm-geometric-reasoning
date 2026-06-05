"""
tests/test_gemini_adapter.py

Unit tests for ``src.llm.adapters.gemini.GeminiAdapter`` and its pure
helpers. All network is avoided: ``generate`` is exercised against an
injected fake client, and the Gemini SDK's own (real) response/error
types are constructed in-process so the helpers are tested against the
genuine shapes, not hand-rolled stand-ins.

No live API call is made anywhere in this module — the live end-to-end
check lives in ``GeminiAdapter._smoke_test`` (run manually with a key).
"""

from __future__ import annotations

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from src.llm.adapter import GenerationResult, LogprobUnavailableError
import src.llm.adapters.gemini as gemini_mod
from src.llm.adapters.gemini import (
    DEFAULT_GEMINI_MODEL,
    GeminiAdapter,
    GeminiBudgetError,
    _extract_text,
    _is_retryable,
    _map_finish_reason,
    _response_to_dict,
)


# ----- fakes -----


def _make_response(
    text: str,
    finish_reason: types.FinishReason,
    model_version: str = "gemini-2.5-flash-test",
) -> types.GenerateContentResponse:
    """Build a real GenerateContentResponse with a single candidate."""
    parts = [types.Part(text=text)] if text else []
    content = types.Content(role="model", parts=parts)
    candidate = types.Candidate(content=content, finish_reason=finish_reason)
    return types.GenerateContentResponse(
        candidates=[candidate], model_version=model_version
    )


class _FakeModels:
    def __init__(
        self, response: types.GenerateContentResponse, calls: list[dict]
    ) -> None:
        self._response = response
        self._calls = calls

    def generate_content(self, *, model, contents, config):  # noqa: ANN001
        self._calls.append({"model": model, "contents": contents, "config": config})
        return self._response


class _FakeClient:
    """Duck-typed stand-in for ``google.genai.Client``."""

    def __init__(
        self,
        response: types.GenerateContentResponse,
        calls: list[dict] | None = None,
    ) -> None:
        self.models = _FakeModels(response, calls if calls is not None else [])


def _api_error(code: int) -> genai_errors.APIError:
    return genai_errors.APIError(
        code, {"error": {"code": code, "message": "x", "status": "S"}}
    )


# ----- score_completions: regimes 2/3 unavailable -----


def test_score_completions_raises_logprob_unavailable() -> None:
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP))
    )
    with pytest.raises(LogprobUnavailableError):
        adapter.score_completions("prompt", ["a", "b"])


def test_logprob_unavailable_is_a_notimplementederror() -> None:
    assert issubclass(LogprobUnavailableError, NotImplementedError)


# ----- construction / key resolution -----


def test_missing_api_key_raises_valueerror(monkeypatch: pytest.MonkeyPatch) -> None:
    # Neutralize a real .env and any ambient keys so the guard fires.
    monkeypatch.setattr("src.llm.adapters.gemini.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        GeminiAdapter()


def test_injected_client_skips_key_lookup() -> None:
    """A pre-built client bypasses env/.env entirely (no ValueError)."""
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP))
    )
    assert adapter.model_id == DEFAULT_GEMINI_MODEL


@pytest.mark.parametrize("bad", [0, -1])
def test_max_calls_must_be_positive_or_none(bad: int) -> None:
    with pytest.raises(ValueError, match="max_calls"):
        GeminiAdapter(
            client=_FakeClient(_make_response("(a)", types.FinishReason.STOP)),
            max_calls=bad,
        )


# ----- generate -----


def test_generate_builds_generation_result() -> None:
    calls: list[dict] = []
    response = _make_response(
        "(c)", types.FinishReason.STOP, model_version="gemini-2.5-flash-0925"
    )
    adapter = GeminiAdapter(client=_FakeClient(response, calls), thinking_budget=0)

    result = adapter.generate("prompt text", max_new_tokens=32)

    assert isinstance(result, GenerationResult)
    assert result.generated_text == "(c)"
    assert result.finish_reason == "stop"
    assert result.model_id == DEFAULT_GEMINI_MODEL
    # Provenance: model_revision tracks the provider-resolved snapshot.
    assert result.model_revision == "gemini-2.5-flash-0925"
    assert result.token_logprobs is None
    assert result.raw_response is not None
    assert result.sampling_params["temperature"] == 0.0
    assert result.sampling_params["thinking_budget"] == 0
    assert result.sampling_params["max_new_tokens"] == 32
    assert result.sampling_params["backend"] == "google-genai"
    assert adapter.n_calls == 1

    # The config actually handed to the SDK.
    config = calls[0]["config"]
    assert config.temperature == 0.0
    assert config.max_output_tokens == 32
    assert config.thinking_config.thinking_budget == 0
    assert calls[0]["contents"] == "prompt text"


def test_generate_maps_max_tokens_finish_reason() -> None:
    """MAX_TOKENS must map to 'max_new_tokens' so the runner's
    truncation-aware parse (allow_fallback=False) triggers correctly."""
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("", types.FinishReason.MAX_TOKENS))
    )
    result = adapter.generate("p", max_new_tokens=8)
    assert result.finish_reason == "max_new_tokens"
    assert result.generated_text == ""


def test_generate_passes_stop_sequences() -> None:
    calls: list[dict] = []
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP), calls)
    )
    adapter.generate("p", max_new_tokens=16, stop=["\n\n"])
    assert calls[0]["config"].stop_sequences == ["\n\n"]


def test_generate_rejects_nonpositive_max_new_tokens() -> None:
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP))
    )
    with pytest.raises(ValueError, match="max_new_tokens"):
        adapter.generate("p", max_new_tokens=0)


def test_thinking_budget_none_omits_thinking_config() -> None:
    calls: list[dict] = []
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP), calls),
        thinking_budget=None,
    )
    adapter.generate("p")
    assert calls[0]["config"].thinking_config is None


# ----- budget guard -----


def test_budget_guard_trips_after_max_calls() -> None:
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP)),
        max_calls=1,
    )
    adapter.generate("p")  # 1st call ok
    with pytest.raises(GeminiBudgetError, match="budget guard"):
        adapter.generate("p")  # 2nd call blocked
    assert adapter.n_calls == 1


def test_gemini_budget_error_is_runtimeerror() -> None:
    """Subclasses RuntimeError so generic handlers still catch it, but is
    distinct so the CLI can stop a free-tier drip cleanly."""
    assert issubclass(GeminiBudgetError, RuntimeError)


# ----- client-side rate limiting (free-tier drip) -----


def test_respect_rate_limit_enforces_spacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pacing helper sleeps only for the shortfall below the interval,
    measured from the previous call. Driven by a virtual clock so the test
    does not actually wait."""
    clock = {"t": 100.0}
    sleeps: list[float] = []
    monkeypatch.setattr(gemini_mod.time, "monotonic", lambda: clock["t"])

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds

    monkeypatch.setattr(gemini_mod.time, "sleep", _fake_sleep)

    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP)),
        min_seconds_between_calls=13.0,
    )

    adapter._respect_rate_limit()  # first call: nothing to wait for
    assert sleeps == []

    clock["t"] += 5.0  # only 5s elapsed → must wait 13 - 5 = 8
    adapter._respect_rate_limit()
    assert sleeps == [8.0]

    clock["t"] += 20.0  # already past the interval → no sleep
    adapter._respect_rate_limit()
    assert sleeps == [8.0]


def test_zero_interval_never_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(gemini_mod.time, "sleep", lambda s: sleeps.append(s))
    adapter = GeminiAdapter(
        client=_FakeClient(_make_response("(a)", types.FinishReason.STOP)),
        min_seconds_between_calls=0.0,
    )
    adapter._respect_rate_limit()
    adapter._respect_rate_limit()
    assert sleeps == []


def test_negative_interval_rejected() -> None:
    with pytest.raises(ValueError, match="min_seconds_between_calls"):
        GeminiAdapter(
            client=_FakeClient(_make_response("(a)", types.FinishReason.STOP)),
            min_seconds_between_calls=-1.0,
        )


# ----- non-retryable errors propagate immediately -----


def test_non_retryable_error_propagates() -> None:
    class _RaisingClient:
        class models:  # noqa: N801
            @staticmethod
            def generate_content(**_kwargs):
                raise _api_error(400)

    adapter = GeminiAdapter(client=_RaisingClient(), max_retries=3)
    with pytest.raises(genai_errors.APIError):
        adapter.generate("p")


# ----- pure helpers -----


def test_is_retryable() -> None:
    assert _is_retryable(_api_error(429)) is True
    assert _is_retryable(_api_error(503)) is True
    assert _is_retryable(_api_error(500)) is True
    assert _is_retryable(_api_error(400)) is False
    assert _is_retryable(_api_error(404)) is False
    assert _is_retryable(ValueError("nope")) is False


def test_map_finish_reason() -> None:
    assert _map_finish_reason(None) is None
    assert _map_finish_reason(types.FinishReason.MAX_TOKENS) == "max_new_tokens"
    assert _map_finish_reason(types.FinishReason.STOP) == "stop"
    assert _map_finish_reason(types.FinishReason.SAFETY) == "safety"
    # String input is tolerated too.
    assert _map_finish_reason("MAX_TOKENS") == "max_new_tokens"


def test_extract_text_skips_thought_parts() -> None:
    content = types.Content(
        role="model",
        parts=[
            types.Part(text="hidden reasoning", thought=True),
            types.Part(text="(c)"),
        ],
    )
    candidate = types.Candidate(content=content, finish_reason=types.FinishReason.STOP)
    response = types.GenerateContentResponse(candidates=[candidate])
    assert _extract_text(response) == "(c)"


def test_extract_text_no_candidates_returns_empty() -> None:
    response = types.GenerateContentResponse(candidates=[])
    assert _extract_text(response) == ""


def test_response_to_dict_is_json_safe() -> None:
    import json

    response = _make_response("(a)", types.FinishReason.STOP)
    dumped = _response_to_dict(response)
    assert isinstance(dumped, dict)
    json.dumps(dumped)  # must not raise
