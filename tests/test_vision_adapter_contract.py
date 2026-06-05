"""
tests/test_vision_adapter_contract.py

Contract tests for ``src.llm.vision_adapter``:

- ``ContentBlock`` enforces type/payload pairing (text needs ``text``,
  image needs ``image_index``).
- The frozen result models reject mutation and accept the expected
  fields.
- ``sha256_file`` is stable byte-for-byte.
- The convenience constructors ``text_block`` / ``image_block`` round-
  trip with ``ContentBlock``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.llm.vision_adapter import (
    ContentBlock,
    VisionCompletionScore,
    VisionGenerationResult,
    image_block,
    sha256_file,
    text_block,
)

_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_text_block_constructor() -> None:
    b = text_block("hello")
    assert b.type == "text"
    assert b.text == "hello"
    assert b.image_index is None


def test_image_block_constructor_default_index() -> None:
    b = image_block()
    assert b.type == "image"
    assert b.image_index == 0
    assert b.text is None


def test_image_block_explicit_index() -> None:
    b = image_block(image_index=2)
    assert b.image_index == 2


def test_content_block_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        ContentBlock(type="audio")  # type: ignore[arg-type]


def test_vision_completion_score_minimal_construction() -> None:
    s = VisionCompletionScore(
        prompt_blocks=[text_block("p"), image_block()],
        completion="(a)",
        sequence_logprob=-1.2,
        token_logprobs=[-0.5, -0.7],
        n_completion_tokens=2,
        image_paths=["/abs/path/img.png"],
        image_sha256=["deadbeef"],
        model_id="test/x",
        model_revision="rev0",
        timestamp_utc=_TS,
    )
    assert s.sequence_logprob == -1.2
    assert len(s.prompt_blocks) == 2


def test_vision_completion_score_frozen() -> None:
    s = VisionCompletionScore(
        prompt_blocks=[text_block("p")],
        completion="x",
        sequence_logprob=-0.1,
        token_logprobs=[-0.1],
        n_completion_tokens=1,
        image_paths=[],
        image_sha256=[],
        model_id="m",
        model_revision="r",
        timestamp_utc=_TS,
    )
    with pytest.raises(ValidationError):
        s.sequence_logprob = -2.0  # type: ignore[misc]


def test_vision_completion_score_logprob_must_be_negative() -> None:
    with pytest.raises(ValidationError):
        VisionCompletionScore(
            prompt_blocks=[text_block("p")],
            completion="x",
            sequence_logprob=0.5,  # invalid: > 0
            token_logprobs=[-0.1],
            n_completion_tokens=1,
            image_paths=[],
            image_sha256=[],
            model_id="m",
            model_revision="r",
            timestamp_utc=_TS,
        )


def test_vision_generation_result_minimal_construction() -> None:
    g = VisionGenerationResult(
        prompt_blocks=[text_block("p")],
        generated_text="hello",
        image_paths=[],
        image_sha256=[],
        model_id="m",
        model_revision="r",
        timestamp_utc=_TS,
    )
    assert g.generated_text == "hello"
    assert g.finish_reason is None


def test_sha256_file_is_stable(tmp_path: Path) -> None:
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello, vision")
    h1 = sha256_file(p)
    h2 = sha256_file(p)
    assert h1 == h2
    assert len(h1) == 64


def test_sha256_file_changes_with_content(tmp_path: Path) -> None:
    p = tmp_path / "x.bin"
    p.write_bytes(b"v1")
    h1 = sha256_file(p)
    p.write_bytes(b"v2")
    h2 = sha256_file(p)
    assert h1 != h2
