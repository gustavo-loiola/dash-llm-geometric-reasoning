"""
tests/test_smoke_phase2b_visual.py

Tests for the model-free helpers of ``src.12b_smoke_phase2b_visual``:
placement selection, error classification, and JSONL output inspection. The
subprocess loop itself (``run_one`` / ``main``) needs GPUs + real models and is
not unit-tested, matching the adapter-loading convention.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "12b_smoke_phase2b_visual.py"
)
_SPEC = importlib.util.spec_from_file_location("smoke_phase2b", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
smoke = importlib.util.module_from_spec(_SPEC)
sys.modules["smoke_phase2b"] = smoke
_SPEC.loader.exec_module(smoke)


# ----- placement -----


def test_placement_shards_27b_and_32b() -> None:
    assert smoke.placement_flags("Qwen/Qwen2.5-VL-32B-Instruct") == [
        "--device-map",
        "auto",
    ]
    assert smoke.placement_flags("google/gemma-3-27b-it") == ["--device-map", "auto"]
    assert smoke.placement_label("google/gemma-3-27b-it") == "device-map auto"


def test_placement_single_gpu_for_small_tiers() -> None:
    for mid in (
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "google/gemma-3-4b-it",
        "google/gemma-3-12b-it",
        "mistral-community/pixtral-12b",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    ):
        assert smoke.placement_flags(mid) == ["--device", "cuda"], mid


# ----- classify_error -----


def test_classify_cuda_oom() -> None:
    cat, typ, msg = smoke.classify_error(
        "Traceback...\ntorch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
    )
    assert cat == "cuda_oom"
    assert typ == "torch.cuda.OutOfMemoryError"
    assert "out of memory" in msg.lower()


def test_classify_torchvision_missing() -> None:
    cat, typ, _ = smoke.classify_error(
        "ModuleNotFoundError: No module named 'torchvision'"
    )
    assert cat == "torchvision_missing"
    assert typ == "ModuleNotFoundError"


def test_classify_gated() -> None:
    cat, _, _ = smoke.classify_error(
        "huggingface_hub.errors.GatedRepoError: 403 ... Access to model google/gemma-3-27b-it is restricted"
    )
    assert cat == "gated_auth"


def test_classify_unrecognized_arch() -> None:
    cat, typ, _ = smoke.classify_error(
        "ValueError: Unrecognized configuration class <X> for this kind of AutoModelForVision2Seq"
    )
    assert cat == "unrecognized_arch"
    assert typ == "ValueError"


def test_classify_image_token_mismatch() -> None:
    cat, _, _ = smoke.classify_error(
        "ValueError: Image features and image tokens do not match: 256 vs 257"
    )
    assert cat == "image_token_mismatch"


def test_classify_missing_file_not_misled_by_warning() -> None:
    """The committed-PNG-missing / SVG-missing case. A deprecation warning
    mentioning AutoModelForVision2Seq must NOT relabel it as unrecognized_arch
    — the FileNotFoundError is authoritative."""
    stderr = (
        "FutureWarning: AutoModelForVision2Seq is deprecated, use "
        "AutoModelForImageTextToText.\n"
        "Traceback (most recent call last):\n"
        "FileNotFoundError: No cached PNG at .../PPCC_1_locked_w768.png and the "
        "source SVG is missing: .../img_locked/PPCC_1.svg"
    )
    cat, typ, _ = smoke.classify_error(stderr)
    assert cat == "missing_file"
    assert typ == "FileNotFoundError"


def test_classify_other_falls_back_to_last_line() -> None:
    cat, typ, msg = smoke.classify_error(
        "Traceback...\nRuntimeError: something unexpected happened"
    )
    assert cat == "other"
    assert typ == "RuntimeError"
    assert msg == "something unexpected happened"


# ----- inspect_smoke_output -----


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_inspect_clean_run_has_no_warnings(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "scores.jsonl",
        [
            {"sequence_logprob": -3.2, "image_condition": "none"},
            {"sequence_logprob": -8.5, "image_condition": "locked"},
            {"sequence_logprob": -7.1, "image_condition": "nonlocked"},
        ],
    )
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [
            {
                "image_condition": "locked",
                "finish_reason": "eos_token",
                "parsed_index": 4,
            },
            {
                "image_condition": "nonlocked",
                "finish_reason": "eos_token",
                "parsed_index": None,
            },
        ],
    )
    out = smoke.inspect_smoke_output(tmp_path)
    assert out["n_score_rows"] == 3
    assert out["n_gen_rows"] == 2
    assert out["all_logprobs_nonpositive"] is True
    assert out["image_conditions"] == ["locked", "none", "nonlocked"]
    assert out["n_parsed_generations"] == 1
    assert out["warnings"] == []


def test_inspect_flags_positive_logprob(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "scores.jsonl",
        [{"sequence_logprob": 0.5, "image_condition": "locked"}],
    )
    _write_jsonl(
        tmp_path / "generations.jsonl",
        [
            {
                "image_condition": "locked",
                "finish_reason": "eos_token",
                "parsed_index": 1,
            }
        ],
    )
    out = smoke.inspect_smoke_output(tmp_path)
    assert out["all_logprobs_nonpositive"] is False
    assert any("logprob > 0" in w for w in out["warnings"])


def test_inspect_flags_empty_output(tmp_path: Path) -> None:
    out = smoke.inspect_smoke_output(tmp_path)
    assert out["n_score_rows"] == 0
    assert out["n_gen_rows"] == 0
    assert "no score rows produced" in out["warnings"]
    assert "no generation rows produced" in out["warnings"]
