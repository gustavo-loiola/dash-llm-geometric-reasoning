"""
src/llm/vision_adapter.py

Abstract interface for multimodal language-model runtimes used in
**Phase 2b** of this project (visual Exp 4 — Hamami & Amalric 2024).

This mirrors ``src/llm/adapter.py`` (text-only) one-for-one and adds an
``images: list[Path]`` argument to both scoring and generation. Each
backend (HF Qwen2.5-VL, LLaVA, Pixtral, hosted multimodal APIs)
implements ``VisionModelAdapter`` so the runner stays backend-agnostic
— exactly the same separation of concerns we use on the text side.

Provenance is identical to the text side (``VisionCompletionScore``
and ``VisionGenerationResult`` extend the text payload with the image
file path(s) and per-image SHA-256). This is enough to recompute every
downstream metric without re-running the model.

The protocol was pre-registered in
``docs/methodology_decisions.md`` (2026-05-30 entry: "Phase 2b
multimodal pivot: visual Exp 4 protocol"). The runner that consumes
this contract is ``src/runners/phase2b_visual.py``.

Backends that genuinely cannot return sequence-level logprobs raise
``LogprobUnavailableError`` (re-exported from ``src.llm.adapter``).
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.llm.adapter import LogprobUnavailableError  # noqa: F401  re-export

# Each content block of a multimodal prompt is either a chunk of text
# or a placeholder for an image. The runner emits the structured form;
# each adapter is responsible for materialising it into its backend's
# native chat-template (Qwen2.5-VL: ``{"role": "user", "content": [
# {"type": "text"}, {"type": "image"}, ...]}``; LLaVA: ``<image>`` tag
# inline; etc.).
ContentBlockType = Literal["text", "image"]


class ContentBlock(BaseModel):
    """One ordered piece of a multimodal prompt — text or image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: ContentBlockType
    # Populated only for ``type == "text"``.
    text: str | None = None
    # Populated only for ``type == "image"`` — index into the
    # ``images`` list passed to the adapter call. Allows the same
    # image to appear twice or for multi-image prompts to keep the
    # ordering explicit.
    image_index: int | None = None


class VisionCompletionScore(BaseModel):
    """
    Vision-conditioned analog of ``CompletionScore``.

    Same payload as the text-side ``CompletionScore``, plus:

    - ``prompt_blocks``: the ordered ``list[ContentBlock]`` the adapter
      received (text + image placeholders).
    - ``image_paths``: the absolute paths the adapter actually loaded,
      in input order. Stored as strings for JSONL portability.
    - ``image_sha256``: SHA-256 of each image's bytes — used both for
      provenance and as part of the runner's cache key (swapping the
      PNG file invalidates the cached row).
    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    prompt_blocks: list[ContentBlock]
    completion: str

    sequence_logprob: float = Field(le=0.0)
    token_logprobs: list[float] = Field(default_factory=list)
    n_completion_tokens: int = Field(ge=0)

    image_paths: list[str]
    image_sha256: list[str]

    model_id: str
    model_revision: str
    timestamp_utc: datetime
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None


class VisionGenerationResult(BaseModel):
    """Vision-conditioned analog of ``GenerationResult``."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    prompt_blocks: list[ContentBlock]
    generated_text: str

    generated_token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None

    finish_reason: str | None = None

    image_paths: list[str]
    image_sha256: list[str]

    model_id: str
    model_revision: str
    timestamp_utc: datetime
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None


class VisionModelAdapter(ABC):
    """
    Abstract base for any vision-capable model runtime in this project.

    Subclasses must set the class attributes ``model_id`` and
    ``model_revision`` so every emitted row is unambiguously
    attributable, exactly as on the text side. Both
    ``score_completions`` and ``generate`` take a structured prompt
    (``list[ContentBlock]``) plus the ordered list of image paths the
    blocks reference.

    Why the structured prompt? Different multimodal backends compose
    text and images differently in their chat templates — Qwen2.5-VL
    wants a list of typed dicts, LLaVA wants ``<image>`` inline,
    Pixtral wants an interleaved sequence. Pushing assembly into each
    adapter keeps the runner backend-agnostic.
    """

    model_id: str
    model_revision: str

    @abstractmethod
    def score_completions(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        completions: list[str],
    ) -> list[VisionCompletionScore]:
        """
        Return one ``VisionCompletionScore`` per candidate, in order.

        Parameters
        ----------
        prompt_blocks : list[ContentBlock]
            Ordered text + image-placeholder blocks. Image blocks carry
            ``image_index`` referencing ``images``.
        images : list[Path]
            Absolute paths to the images the prompt references. Order
            must match the ``image_index`` values used in
            ``prompt_blocks``.
        completions : list[str]
            Candidate continuations to score against the shared prefix.

        Returns
        -------
        list[VisionCompletionScore]
            Same length and order as ``completions``.

        Raises
        ------
        LogprobUnavailableError
            If the underlying runtime cannot return sequence-level
            logprobs.
        """
        ...

    @abstractmethod
    def generate(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> VisionGenerationResult:
        """
        Generate a free-form continuation from a multimodal prompt.

        Greedy / ``temperature=0`` decoding is mandated by the Phase
        2b protocol (see ``docs/methodology_decisions.md``
        2026-05-30 entry). Per-token logprobs and token-ids are
        optional in the return payload — some backends expose them,
        some do not.
        """
        ...


def sha256_file(path: Path, _chunk: int = 1 << 16) -> str:
    """Stream-hash a file's bytes. Used for image provenance + cache key."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_chunk)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def text_block(text: str) -> ContentBlock:
    """Convenience constructor for a text content block."""
    return ContentBlock(type="text", text=text)


def image_block(image_index: int = 0) -> ContentBlock:
    """
    Convenience constructor for an image-placeholder block.

    ``image_index`` references the position of the image in the
    ``images`` list passed alongside ``prompt_blocks``. Default 0
    covers the common single-image case (Phase 2b uses exactly one
    image per trial).
    """
    return ContentBlock(type="image", image_index=image_index)
