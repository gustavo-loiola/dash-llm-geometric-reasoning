"""
tests/test_hf_transformers_loading.py

Unit tests for the GPU-readiness loading helpers of
``HFTransformersAdapter`` — the parts that decide *how* a model is
loaded (dtype resolution, single-device vs accelerate placement, the
4-bit guard) without actually loading a model. These run on the CPU-only
validation box; the full GPU/quantization paths can only be exercised on
a CUDA host.

The adapter constructor itself is not unit-tested (loading even a small
LM is too slow for CI — see ``tests/test_adapter_contract.py``), so these
helpers carry the load-time logic that *can* be checked cheaply.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from src.llm.adapters.hf_transformers import (
    _build_4bit_config,
    _plan_model_load,
    _resolve_dtype,
)

_HAS_BITSANDBYTES = importlib.util.find_spec("bitsandbytes") is not None


# ----- _resolve_dtype -----


def test_resolve_dtype_passthrough() -> None:
    assert _resolve_dtype(torch.bfloat16) is torch.bfloat16
    assert _resolve_dtype(torch.float32) is torch.float32


def test_resolve_dtype_aliases_case_insensitive() -> None:
    assert _resolve_dtype("bf16") is torch.bfloat16
    assert _resolve_dtype("BFloat16") is torch.bfloat16
    assert _resolve_dtype("fp16") is torch.float16
    assert _resolve_dtype("float32") is torch.float32


def test_resolve_dtype_auto_is_literal() -> None:
    assert _resolve_dtype("auto") == "auto"


def test_resolve_dtype_unknown_raises() -> None:
    with pytest.raises(ValueError):
        _resolve_dtype("int4")


# ----- _plan_model_load -----


def test_plan_default_single_device() -> None:
    kwargs, move, eff_dm = _plan_model_load(
        torch_dtype=torch.float32,
        device_map=None,
        load_in_4bit=False,
    )
    assert kwargs == {"torch_dtype": torch.float32}
    assert move is True
    assert eff_dm is None


def test_plan_dtype_string_resolved() -> None:
    kwargs, _, _ = _plan_model_load(
        torch_dtype="bfloat16",
        device_map=None,
        load_in_4bit=False,
    )
    assert kwargs["torch_dtype"] is torch.bfloat16


def test_plan_device_map_skips_to_device() -> None:
    kwargs, move, eff_dm = _plan_model_load(
        torch_dtype="bfloat16",
        device_map="auto",
        load_in_4bit=False,
    )
    assert kwargs["device_map"] == "auto"
    assert move is False
    assert eff_dm == "auto"


def test_plan_4bit_defaults_device_map_auto() -> None:
    """4-bit without an explicit device_map must force 'auto' (bnb needs
    accelerate placement) and must not .to(device)."""
    kwargs, move, eff_dm = _plan_model_load(
        torch_dtype="bfloat16",
        device_map=None,
        load_in_4bit=True,
    )
    assert kwargs["device_map"] == "auto"
    assert move is False
    assert eff_dm == "auto"


def test_plan_4bit_respects_explicit_device_map() -> None:
    explicit = {"": 0}
    kwargs, move, eff_dm = _plan_model_load(
        torch_dtype="bfloat16",
        device_map=explicit,
        load_in_4bit=True,
    )
    assert kwargs["device_map"] == explicit
    assert move is False
    assert eff_dm == explicit


def test_plan_does_not_inject_quant_config() -> None:
    """The planner must stay free of the bitsandbytes-dependent config so
    it is importable/testable on a CPU-only box."""
    kwargs, _, _ = _plan_model_load(
        torch_dtype="bfloat16",
        device_map=None,
        load_in_4bit=True,
    )
    assert "quantization_config" not in kwargs


# ----- _build_4bit_config -----


@pytest.mark.skipif(
    _HAS_BITSANDBYTES,
    reason="bitsandbytes installed; the missing-dep guard cannot fire",
)
def test_build_4bit_config_errors_without_bitsandbytes() -> None:
    """On the CPU validation box (no bitsandbytes), the 4-bit path must
    fail with a clear, actionable RuntimeError rather than a bare
    ImportError from deep inside transformers."""
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        _build_4bit_config("bfloat16")


@pytest.mark.skipif(not _HAS_BITSANDBYTES, reason="requires bitsandbytes (GPU host)")
def test_build_4bit_config_builds_when_available() -> None:
    cfg = _build_4bit_config("bfloat16")
    assert getattr(cfg, "load_in_4bit", False) is True
    assert cfg.bnb_4bit_quant_type == "nf4"
    assert cfg.bnb_4bit_compute_dtype is torch.bfloat16
