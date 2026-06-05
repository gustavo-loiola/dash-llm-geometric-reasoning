"""
src/llm/adapters/hf_qwen_vl.py

``VisionModelAdapter`` implementation backed by the Hugging Face
``transformers`` library for **Qwen-VL family** vision-language models
(Qwen2-VL-{2B,7B}-Instruct now; Qwen2.5-VL-{3B,7B}-Instruct after the
transformers upgrade gate).

Loads a tokenizer/processor and a vision-LM and provides:

- ``score_completions`` — per-candidate sequence logprobs of each
  completion conditioned on a multimodal prompt (text + image blocks).
  Used by regimes 2 (raw logprob) and 3 (DC-PMI) of Phase 2b.
- ``generate`` — greedy free-form generation with provenance. Used
  by regime 1 (verbalized FC) of Phase 2b.

Intended for small CPU-only models (Qwen2-VL-2B-Instruct) at validation
time. The same class accepts larger / different-family models simply
by passing a different ``model_id``; the only model-specific code is
the choice of ``AutoModelForVision2Seq`` (works for the Qwen-VL family
and several others — LLaVA-1.5, BLIP-2).

**Methodological note** (docs/methodology_decisions.md 2026-05-30
entry, decision 2): vision-LM forward passes use the processor's chat
template because the vision token sequence
(``<|vision_start|>...<|image_pad|>...<|vision_end|>``) must be aligned
with the projected image features. The text-side Phase-1 adapter
operates in completion mode (no chat template); the cross-phase
prompt-mode difference is acknowledged and held constant within
Phase 2b.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.llm.vision_adapter import (
    ContentBlock,
    VisionCompletionScore,
    VisionGenerationResult,
    VisionModelAdapter,
    sha256_file,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# Smaller VLMs that work with this same adapter on CPU (validated to
# load via AutoModelForVision2Seq + AutoProcessor in transformers
# 4.45.2). For Phase 2b validation on the i7-12 / 16 GB CPU box,
# prefer the smallest model that still produces usable scoring.
SUPPORTED_MODEL_IDS_CPU = (
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",  # ~0.9B total, smallest
    "Qwen/Qwen2-VL-2B-Instruct",  # ~2.2B total
    "google/paligemma-3b-mix-224",  # ~3B, fixed 224x224 input
)


class HFQwenVLAdapter(VisionModelAdapter):
    """
    Score and generate with a CPU-resident HF vision-language model.

    Despite the class name, this adapter is **not Qwen-VL-specific**.
    Any HF model that loads under ``AutoModelForVision2Seq`` and
    exposes a chat template via ``AutoProcessor`` works with the same
    code path — only the ``model_id`` argument changes. Confirmed
    working in transformers 4.45.2 on:

    - ``Qwen/Qwen2-VL-2B-Instruct`` (default)
    - ``llava-hf/llava-onevision-qwen2-0.5b-ov-hf`` (~0.9B, ~2.4× faster
      than Qwen2-VL-2B on CPU; recommended for the i7-12 validation
      hardware)
    - ``google/paligemma-3b-mix-224`` (fixed 224×224 input)

    The class name is preserved for backward compat with the original
    Phase-2b methodology entry; see
    ``docs/methodology_decisions.md`` (2026-05-31 entry).

    Parameters
    ----------
    model_id : str
        HF Hub model identifier. Default ``"Qwen/Qwen2-VL-2B-Instruct"``.
    device : str
        Torch device string. Default ``"cpu"`` (matches the validation
        hardware spec).
    torch_dtype : torch.dtype
        Compute dtype. Default ``torch.float32``.

        We previously defaulted to ``torch.bfloat16`` for memory savings,
        but the validation CPU (Alder Lake mobile, Intel family 6 model
        154) lacks AMX / AVX-512-BF16, so bf16 ops get emulated through
        fp32 — i.e. *slower* than running fp32 natively. A 2B model at
        fp32 is ~8 GB, well within the 16 GB box. On GPU or
        AMX-capable CPUs (Sapphire Rapids server, etc.), pass
        ``torch_dtype=torch.bfloat16`` explicitly to recover the
        memory savings.
    sampling_params : dict[str, Any] | None
        Recorded into every result for provenance. Greedy /
        ``temperature=0`` is enforced internally regardless of what is
        in this dict.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.sampling_params = sampling_params or {}
        self.model_revision = _resolve_hf_revision(model_id)

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
        ).to(device)
        self.model.eval()

    # ----- shared helpers -----

    def _load_images(self, images: list[Path]) -> list[Image.Image]:
        """Open each image with PIL; convert to RGB to match the
        processor's expected input."""
        return [Image.open(p).convert("RGB") for p in images]

    def _build_messages(
        self,
        prompt_blocks: list[ContentBlock],
    ) -> list[dict[str, Any]]:
        """
        Convert our backend-agnostic ``list[ContentBlock]`` into the
        Qwen-VL chat-template format: a single user message whose
        ``content`` is a typed list of dicts.

        Image blocks are rendered with ``{"type": "image"}``; the
        actual image bytes are passed separately into the processor.
        """
        content: list[dict[str, Any]] = []
        for b in prompt_blocks:
            if b.type == "text":
                content.append({"type": "text", "text": b.text or ""})
            elif b.type == "image":
                content.append({"type": "image"})
            else:
                raise ValueError(f"Unknown block type: {b.type}")
        return [{"role": "user", "content": content}]

    def _render_prompt_text(
        self,
        prompt_blocks: list[ContentBlock],
        add_generation_prompt: bool,
    ) -> str:
        messages = self._build_messages(prompt_blocks)
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return text

    # ----- regime 2 / 3 scoring -----

    @torch.no_grad()
    def score_completions(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        completions: list[str],
    ) -> list[VisionCompletionScore]:
        """
        Score all candidates against the same multimodal prompt.

        **Per-call image caching.** The vision encoder runs ONCE per
        call (not per candidate). Image bytes are read, hashed, opened
        with PIL, and pushed through the processor exactly once; the
        resulting ``pixel_values`` and ``image_grid_thw`` are reused
        for every candidate's forward pass. Candidates are tokenized
        in isolation and concatenated onto the cached ``prompt_ids``,
        so the processor does NOT re-encode the image when scoring
        candidate N > 1. This is the dominant speedup vs the original
        per-candidate implementation (vision encoder is ~600M params
        on Qwen2-VL-2B; running it 5× per (item, condition) was the
        single biggest cost).
        """
        # ---- One-time per-call setup (image work, prompt tokenization) ----
        pil_images = self._load_images(images)
        image_sha = [sha256_file(p) for p in images]
        prompt_text = self._render_prompt_text(
            prompt_blocks,
            add_generation_prompt=True,
        )

        # Single processor call: tokenizes the prompt AND produces all
        # model-specific image-related tensors. We then cache every
        # non-text-related field for reuse across candidates. Different
        # vision-LM families return different field names:
        #
        #   Qwen2-VL:          pixel_values, image_grid_thw
        #   LLaVA-OneVision:   pixel_values, image_sizes
        #   PaliGemma / LLaVA: pixel_values  (no extra fields)
        #
        # We pass through whatever the processor returned rather than
        # hardcoding field names — this keeps the adapter genuinely
        # generic across AutoModelForVision2Seq backbones.
        prompt_inputs = self.processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        prompt_ids = prompt_inputs.input_ids
        n_prompt = prompt_ids.size(1)
        # Everything in prompt_inputs EXCEPT input_ids/attention_mask is
        # cached image-related state to feed each forward pass.
        text_only_keys = {"input_ids", "attention_mask"}
        cached_image_inputs: dict[str, Any] = {
            k: v for k, v in prompt_inputs.items() if k not in text_only_keys
        }

        timestamp = datetime.now(timezone.utc)
        results: list[VisionCompletionScore] = []

        # ---- Per-candidate work (tokenize + one model forward each) ----
        for completion in completions:
            # Tokenize JUST the completion (no special tokens — appending
            # to an existing sequence). Concatenating standalone-tokenized
            # completions onto the cached prompt_ids avoids re-running
            # the vision encoder and sidesteps the prompt+completion
            # boundary-tokenization concern from the text-side adapter
            # (the candidate is tokenized in isolation, so its token IDs
            # are deterministic w.r.t. the candidate text alone).
            completion_ids = self.processor.tokenizer(
                completion,
                add_special_tokens=False,
                return_tensors="pt",
            ).input_ids.to(self.device)
            n_completion = int(completion_ids.size(1))
            if n_completion <= 0:
                raise ValueError(
                    f"Tokenization yielded no completion tokens for "
                    f"completion={completion!r}"
                )

            combined_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.ones_like(combined_ids)

            model_kwargs: dict[str, Any] = {
                "input_ids": combined_ids,
                "attention_mask": attention_mask,
                **cached_image_inputs,
            }

            outputs = self.model(**model_kwargs)
            logits = outputs.logits
            # logits[0, t, :] predicts the token at position t+1.
            completion_logits = logits[0, n_prompt - 1 : n_prompt + n_completion - 1, :]
            log_probs = F.log_softmax(completion_logits.float(), dim=-1)
            token_logprobs_t = log_probs.gather(
                1,
                completion_ids[0].unsqueeze(1),
            ).squeeze(1)
            token_logprobs: list[float] = token_logprobs_t.tolist()
            sequence_logprob = float(sum(token_logprobs))

            results.append(
                VisionCompletionScore(
                    prompt_blocks=prompt_blocks,
                    completion=completion,
                    sequence_logprob=sequence_logprob,
                    token_logprobs=token_logprobs,
                    n_completion_tokens=n_completion,
                    image_paths=[str(p) for p in images],
                    image_sha256=image_sha,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    timestamp_utc=timestamp,
                    sampling_params=self.sampling_params,
                )
            )

        return results

    # ----- regime 1 generation -----

    @torch.no_grad()
    def generate(
        self,
        prompt_blocks: list[ContentBlock],
        images: list[Path],
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> VisionGenerationResult:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        pil_images = self._load_images(images)
        image_sha = [sha256_file(p) for p in images]

        prompt_text = self._render_prompt_text(
            prompt_blocks,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        n_prompt_tokens: int = inputs.input_ids.size(1)

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.processor.tokenizer.eos_token_id

        # output_scores intentionally False: per-step logits cost ~150k
        # floats × max_new_tokens to keep around, and we don't currently
        # consume per-token logprobs in any downstream Phase-2b analysis
        # (the verbalized-FC parse only needs the text). If a future
        # analysis needs them, switch this back on and accept the memory
        # cost.
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=False,
            pad_token_id=pad_id,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
        )
        full_ids: list[int] = outputs.sequences[0].tolist()
        generated_ids: list[int] = full_ids[n_prompt_tokens:]
        token_logprobs: list[float] = []

        generated_text = self.processor.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        eos_id = self.processor.tokenizer.eos_token_id
        if eos_id is not None and eos_id in generated_ids:
            finish_reason: str | None = "eos_token"
        elif len(generated_ids) >= max_new_tokens:
            finish_reason = "max_new_tokens"
        else:
            finish_reason = None

        truncated_text = generated_text
        if stop:
            earliest = len(generated_text) + 1
            for s in stop:
                if not s:
                    continue
                pos = generated_text.find(s)
                if pos != -1 and pos < earliest:
                    earliest = pos
            if earliest <= len(generated_text):
                truncated_text = generated_text[:earliest]
                finish_reason = "stop_sequence"

        return VisionGenerationResult(
            prompt_blocks=prompt_blocks,
            generated_text=truncated_text,
            generated_token_ids=generated_ids,
            token_logprobs=token_logprobs,
            finish_reason=finish_reason,
            image_paths=[str(p) for p in images],
            image_sha256=image_sha,
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=datetime.now(timezone.utc),
            sampling_params={
                **self.sampling_params,
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
            },
        )


def _resolve_hf_revision(model_id: str) -> str:
    """Best-effort: HF Hub revision SHA for provenance."""
    try:
        info = HfApi().model_info(model_id)
        return info.sha or "unknown"
    except (HfHubHTTPError, OSError, ConnectionError):
        return "unknown"


def _smoke_test() -> None:
    """
    End-to-end smoke test for the vision adapter.

    Loads ``Qwen/Qwen2-VL-2B-Instruct``, picks the first locking item
    from the Exp 4 manifest, converts the locked + nonlocked SVGs to
    PNGs, and runs BOTH regime-1 generation and regime-2 logprob
    scoring per image condition. Not a pytest test (loading a 2B
    vision model is too slow for CI); run manually with::

        python -m src.llm.adapters.hf_qwen_vl
    """
    import sys

    import pandas as pd

    from src.config import DATA_PROCESSED
    from src.llm.parse import parse_letter_choice
    from src.llm.prompts import get_option_letters
    from src.llm.visual_prompts import render_full_visual_prompt
    from src.stimuli.exp4_visual import resolve_manifest_path
    from src.stimuli.svg_to_png import ensure_png

    sys.stdout.reconfigure(encoding="utf-8")

    print(f"Loading {DEFAULT_MODEL_ID} (first run downloads ~4 GB)...")
    adapter = HFQwenVLAdapter()
    print(f"  model_id        = {adapter.model_id}")
    print(f"  model_revision  = {adapter.model_revision}")

    stimuli = pd.read_csv(
        DATA_PROCESSED / "stimuli_phase1.csv",
        encoding="utf-8",
        keep_default_na=False,
    )
    manifest = pd.read_csv(
        DATA_PROCESSED / "exp4_visual_manifest.csv",
        encoding="utf-8",
        keep_default_na=False,
    )
    sample_pp = manifest[manifest["is_locking"].astype(str) == "True"].iloc[0][
        "problem_number"
    ]
    sample = stimuli[stimuli["problem_number"] == sample_pp].iloc[0]
    mrow = manifest[manifest["problem_number"] == sample_pp].iloc[0]
    n_conc = int(sample.n_conclusions)
    premises = [sample[f"premise_{i}"] for i in range(1, 5)]
    candidates = [sample[f"conclusion_{i}"] for i in range(1, n_conc + 1)]

    for condition, svg_col in (
        ("locked", "locked_image_path"),
        ("nonlocked", "nonlocked_image_path"),
    ):
        svg_path = resolve_manifest_path(str(mrow[svg_col]))
        png_path = ensure_png(svg_path, condition=condition)
        blocks = render_full_visual_prompt(premises, candidates)
        print("=" * 70)
        print(f"item={sample.item_id}  condition={condition}  png={png_path.name}")
        print("=" * 70)

        scores = adapter.score_completions(blocks, [png_path], candidates)
        argmax_idx = max(range(len(scores)), key=lambda i: scores[i].sequence_logprob)
        correct_idx = int(sample.correct_answer_index)
        print("\n[regime 2: raw logprob scoring]")
        for i, (s, c) in enumerate(zip(scores, candidates)):
            star = "*" if i == correct_idx else " "
            arrow = "  ← argmax" if i == argmax_idx else ""
            print(
                f"  ({chr(ord('a') + i)}){star} "
                f"logp={s.sequence_logprob:>8.2f}  "
                f"ntok={s.n_completion_tokens:>2d}  "
                f"{c[:55]}{arrow}"
            )

        gen = adapter.generate(blocks, [png_path], max_new_tokens=64)
        letters = get_option_letters(n_conc)
        parsed = parse_letter_choice(gen.generated_text, letters)
        print("\n[regime 1: verbalized FC]")
        print(f"  generated_text = {gen.generated_text!r}")
        print(f"  parsed = {parsed}")
        print()


if __name__ == "__main__":
    _smoke_test()
