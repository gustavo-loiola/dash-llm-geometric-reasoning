"""
tests/test_hf_qwen_vl_helpers.py

Unit tests for the model-free helpers of ``HFQwenVLAdapter`` — chat-template
introspection and the ``enable_thinking`` pass-through — plus the shared
``environment_provenance`` helper. The adapter constructor itself is not
unit-tested (loading a vision-LM is too slow for CI; same convention as
``tests/test_hf_transformers_loading.py``), so the helpers are exercised on
instances created via ``object.__new__`` with stub processors.

The ``enable_thinking`` behavior is pre-registered in
``docs/methodology_decisions.md`` (2026-06-12 Qwen3 entry, decision 3):
thinking-capable chat templates must be rendered with
``enable_thinking=False`` so the no-CoT condition stays free of hidden
reasoning; templates without the knob must not receive the kwarg (so the
rendered prompts — and therefore the runner's cache keys — are unchanged
for the existing Qwen2-VL / LLaVA-OneVision caches).
"""

from __future__ import annotations

import platform
import types
from typing import Any

import pytest
import torch
import transformers

from src.llm.adapters import hf_qwen_vl
from src.llm.adapters.hf_qwen_vl import HFQwenVLAdapter, _load_vision_lm
from src.llm.adapters.hf_transformers import (
    _plan_model_load,
    _resolve_dtype,
    environment_provenance,
)
from src.llm.vision_adapter import ContentBlock


class _StubTokenizer:
    def __init__(self, chat_template: str | None) -> None:
        self.chat_template = chat_template


class _StubProcessor:
    """Minimal stand-in for AutoProcessor: a template + a recording renderer."""

    def __init__(
        self,
        chat_template: str | None = None,
        tokenizer_template: str | None = None,
    ) -> None:
        self.chat_template = chat_template
        self.tokenizer = _StubTokenizer(tokenizer_template)
        self.last_template_kwargs: dict[str, Any] | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: Any,
    ) -> str:
        self.last_template_kwargs = kwargs
        return "RENDERED"


def _bare_adapter(processor: _StubProcessor) -> HFQwenVLAdapter:
    """An HFQwenVLAdapter without running __init__ (no model load)."""
    adapter = object.__new__(HFQwenVLAdapter)
    adapter.processor = processor
    return adapter


_TEXT_BLOCKS = [ContentBlock(type="text", text="premises here")]


# ----- environment_provenance -----


def test_environment_provenance_records_live_versions() -> None:
    env = environment_provenance()
    assert env["torch_version"] == torch.__version__
    assert env["transformers_version"] == transformers.__version__
    assert env["python_version"] == platform.python_version()


def test_environment_provenance_keys_are_strings() -> None:
    env = environment_provenance()
    assert set(env) == {"torch_version", "transformers_version", "python_version"}
    assert all(isinstance(v, str) and v for v in env.values())


# ----- chat-template introspection -----


def test_chat_template_source_reads_processor_and_tokenizer() -> None:
    adapter = _bare_adapter(
        _StubProcessor(chat_template="PROC", tokenizer_template="TOK")
    )
    source = adapter._chat_template_source()
    assert "PROC" in source and "TOK" in source


def test_chat_template_source_empty_when_no_template() -> None:
    adapter = _bare_adapter(_StubProcessor(chat_template=None, tokenizer_template=None))
    assert adapter._chat_template_source() == ""


# ----- enable_thinking pass-through -----


def test_thinking_template_gets_enable_thinking_false() -> None:
    processor = _StubProcessor(
        chat_template="{% if enable_thinking %}<think>{% endif %}"
    )
    adapter = _bare_adapter(processor)
    adapter._supports_enable_thinking = "enable_thinking" in (
        adapter._chat_template_source()
    )
    text = adapter._render_prompt_text(_TEXT_BLOCKS, add_generation_prompt=True)
    assert text == "RENDERED"
    assert processor.last_template_kwargs == {"enable_thinking": False}


def test_plain_template_gets_no_extra_kwargs() -> None:
    """Qwen2-VL / LLaVA-OneVision templates have no enable_thinking knob;
    they must not receive the kwarg, so rendered prompts — and the runner's
    image+prompt cache keys — are byte-identical to the validation runs."""
    processor = _StubProcessor(chat_template="{{ messages }}")
    adapter = _bare_adapter(processor)
    adapter._supports_enable_thinking = "enable_thinking" in (
        adapter._chat_template_source()
    )
    text = adapter._render_prompt_text(_TEXT_BLOCKS, add_generation_prompt=True)
    assert text == "RENDERED"
    assert processor.last_template_kwargs == {}


# ----- hardware-placement contract (device_map sharding for the 32B tier) -----
#
# HFQwenVLAdapter.__init__ delegates load planning to the text-side
# _plan_model_load (load_in_4bit fixed False) so single-GPU, CPU, and
# accelerate-sharded placement share one contract. The constructor itself
# loads a real vision-LM (too slow for CI), so we test the planner the
# adapter relies on. Pre-registered in docs/methodology_decisions.md
# (2026-06-18 entry, decision (1): 32B shards with --device-map auto).


def test_vision_load_plan_single_device_moves_to_device() -> None:
    """No device_map → caller must .to(device); no device_map kwarg leaks
    into from_pretrained (the CPU/single-GPU path the adapter takes)."""
    load_kwargs, move_to_device, effective = _plan_model_load(
        torch_dtype="bfloat16",
        device_map=None,
        load_in_4bit=False,
    )
    assert move_to_device is True
    assert effective is None
    assert "device_map" not in load_kwargs
    assert load_kwargs["torch_dtype"] is torch.bfloat16


def test_vision_load_plan_device_map_takes_accelerate_path() -> None:
    """device_map='auto' → accelerate owns placement: from_pretrained gets
    the device_map and the caller must NOT .to(device). This is the 32B
    sharding path."""
    load_kwargs, move_to_device, effective = _plan_model_load(
        torch_dtype="bfloat16",
        device_map="auto",
        load_in_4bit=False,
    )
    assert move_to_device is False
    assert effective == "auto"
    assert load_kwargs["device_map"] == "auto"


def test_vision_dtype_string_contract() -> None:
    """The adapter now accepts dtype strings (driver passes '--dtype'); they
    resolve to the same torch.dtype the text side uses."""
    assert _resolve_dtype("bfloat16") is torch.bfloat16
    assert _resolve_dtype("float32") is torch.float32
    assert _resolve_dtype(torch.float16) is torch.float16
    assert _resolve_dtype("auto") == "auto"


# ----- _load_vision_lm: AutoModelForImageTextToText / Vision2Seq fallback -----
#
# transformers 4.57.1 registers Gemma 3 ONLY under AutoModelForImageTextToText,
# not AutoModelForVision2Seq (the cause of the Gemma-3 smoke failures). The
# loader tries ImageTextToText first, falls back to Vision2Seq for older models
# / the 4.45.2 CPU env. These tests stub the Auto classes (no model load).


class _FakeAuto:
    """Stand-in for an Auto class: succeeds, or raises the 'unrecognized
    configuration' ValueError that triggers the fallback."""

    def __init__(self, recognizes: bool) -> None:
        self.recognizes = recognizes
        self.called = False

    def from_pretrained(self, model_id: str, **_: Any) -> str:
        self.called = True
        if not self.recognizes:
            raise ValueError(f"Unrecognized configuration class for {model_id}")
        return f"MODEL[{model_id}]"


def test_load_vision_lm_prefers_image_text_to_text(monkeypatch) -> None:
    itt, v2s = _FakeAuto(recognizes=True), _FakeAuto(recognizes=True)
    monkeypatch.setattr(
        hf_qwen_vl,
        "transformers",
        types.SimpleNamespace(
            AutoModelForImageTextToText=itt, AutoModelForVision2Seq=v2s
        ),
    )
    assert _load_vision_lm("foo/bar") == "MODEL[foo/bar]"
    assert itt.called and not v2s.called  # first class wins; no needless fallback


def test_load_vision_lm_falls_back_to_vision2seq(monkeypatch) -> None:
    """ImageTextToText doesn't recognize it → fall back to Vision2Seq."""
    itt, v2s = _FakeAuto(recognizes=False), _FakeAuto(recognizes=True)
    monkeypatch.setattr(
        hf_qwen_vl,
        "transformers",
        types.SimpleNamespace(
            AutoModelForImageTextToText=itt, AutoModelForVision2Seq=v2s
        ),
    )
    assert _load_vision_lm("g/3") == "MODEL[g/3]"
    assert itt.called and v2s.called


def test_load_vision_lm_skips_absent_class(monkeypatch) -> None:
    """Older transformers (4.45.2) lacks AutoModelForImageTextToText → the
    loader skips it and uses Vision2Seq."""
    v2s = _FakeAuto(recognizes=True)
    monkeypatch.setattr(
        hf_qwen_vl,
        "transformers",
        types.SimpleNamespace(AutoModelForVision2Seq=v2s),  # no ITT attr
    )
    assert _load_vision_lm("y") == "MODEL[y]"
    assert v2s.called


def test_load_vision_lm_raises_when_none_recognize(monkeypatch) -> None:
    monkeypatch.setattr(
        hf_qwen_vl,
        "transformers",
        types.SimpleNamespace(
            AutoModelForImageTextToText=_FakeAuto(recognizes=False),
            AutoModelForVision2Seq=_FakeAuto(recognizes=False),
        ),
    )
    with pytest.raises(ValueError, match="No transformers Auto class could load"):
        _load_vision_lm("x")
