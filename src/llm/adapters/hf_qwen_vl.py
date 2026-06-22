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
import transformers
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image
from transformers import AutoProcessor

from src.llm.adapters.hf_transformers import (
    _plan_model_load,
    _resolve_dtype,
    environment_provenance,
)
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

# transformers migrated multimodal-generation models from the older
# ``AutoModelForVision2Seq`` to ``AutoModelForImageTextToText``. Newer models
# (Gemma 3, ...) register ONLY under the latter; older ones (and the 4.45.2
# CPU-validation env) under the former; Qwen-VL / LLaVA / Pixtral register
# under both. Try ImageTextToText first, fall back to Vision2Seq.
_VISION_LM_AUTO_CLASSES: tuple[str, ...] = (
    "AutoModelForImageTextToText",
    "AutoModelForVision2Seq",
)


def _load_vision_lm(model_id: str, **load_kwargs: Any) -> Any:
    """
    Load a vision-LM via the first transformers Auto class that recognizes
    its config.

    Only ``ValueError``/``KeyError`` (the "Unrecognized configuration class"
    signal) trigger a fallback to the next class; any other error (OOM, gated
    repo, network) propagates so the smoke test classifies it correctly.

    Raises
    ------
    ValueError
        If no available Auto class recognizes ``model_id``.
    """
    errors: list[str] = []
    for cls_name in _VISION_LM_AUTO_CLASSES:
        auto_cls = getattr(transformers, cls_name, None)
        if auto_cls is None:
            continue
        try:
            return auto_cls.from_pretrained(model_id, **load_kwargs)
        except (ValueError, KeyError) as exc:
            errors.append(f"{cls_name}: {type(exc).__name__}: {exc}")
    raise ValueError(
        f"No transformers Auto class could load {model_id!r}. Tried "
        f"{', '.join(_VISION_LM_AUTO_CLASSES)}:\n" + "\n".join(errors)
    )


class HFQwenVLAdapter(VisionModelAdapter):
    """
    Score and generate with a CPU-resident HF vision-language model.

    Despite the class name, this adapter is **not Qwen-VL-specific**.
    Any HF model that loads under ``AutoModelForImageTextToText`` or
    ``AutoModelForVision2Seq`` (see :func:`_load_vision_lm`) and exposes a
    chat template via ``AutoProcessor`` works with the same code path — only
    the ``model_id`` argument changes. Confirmed working in transformers
    4.45.2 (CPU validation) on:

    - ``Qwen/Qwen2-VL-2B-Instruct`` (default)
    - ``llava-hf/llava-onevision-qwen2-0.5b-ov-hf`` (~0.9B, ~2.4× faster
      than Qwen2-VL-2B on CPU; recommended for the i7-12 validation
      hardware)
    - ``google/paligemma-3b-mix-224`` (fixed 224×224 input)

    The final cross-family panel (transformers 4.57.1 on the cluster;
    docs/methodology_decisions.md 2026-06-18 entries) adds Qwen2.5-VL
    {3B,7B,32B}, Gemma 3 {4b,12b,27b}-it, ``mistral-community/pixtral-12b``,
    and ``llava-hf/llava-onevision-qwen2-7b-ov-hf``.

    **Hard requirement: inline-image-token models only.** The
    ``score_completions`` path appends candidate tokens to the cached
    prompt and reuses the cached image features, which is correct only
    when image features are projected into in-sequence placeholder tokens
    (true for every family above). **Cross-attention VLMs**
    (Llama-3.2-Vision/Mllama, Phi-3.5-vision) tie a cross-attention mask
    to sequence length, so appending completion tokens would misalign the
    image conditioning — they need a per-family scoring path and are not
    supported here. ``generate`` (regime 1) would still work for them.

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
    torch_dtype : torch.dtype or str
        Compute dtype. Default ``torch.float32``. Accepts a ``torch.dtype``
        or one of the strings ``"float32"``/``"fp32"``, ``"float16"``/
        ``"fp16"``, ``"bfloat16"``/``"bf16"``, or ``"auto"`` (resolved via
        the text-side ``_resolve_dtype`` so the two adapters share the
        contract).

        We previously defaulted to ``torch.bfloat16`` for memory savings,
        but the validation CPU (Alder Lake mobile, Intel family 6 model
        154) lacks AMX / AVX-512-BF16, so bf16 ops get emulated through
        fp32 — i.e. *slower* than running fp32 natively. A 2B model at
        fp32 is ~8 GB, well within the 16 GB box. On GPU or
        AMX-capable CPUs (Sapphire Rapids server, etc.), pass
        ``torch_dtype="bfloat16"`` explicitly to recover the memory savings.
    device_map : str or dict, optional
        Passed straight to ``from_pretrained`` for multi-device sharding
        (e.g. ``"auto"``). When given, the model is **not**
        ``.to(device)``-moved; ``accelerate`` owns placement and inputs are
        sent to the embedding device. Required for the Qwen2.5-VL-32B tier,
        which does not fit on a single L40S. Requires ``accelerate``.
    sampling_params : dict[str, Any] | None
        Recorded into every result for provenance. Greedy /
        ``temperature=0`` is enforced internally regardless of what is
        in this dict.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cpu",
        torch_dtype: torch.dtype | str = torch.float32,
        device_map: str | dict[str, Any] | None = None,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.sampling_params = {
            **(sampling_params or {}),
            "torch_dtype": str(_resolve_dtype(torch_dtype)),
            "device": device,
            "device_map": device_map,
            **environment_provenance(),
        }
        self.model_revision = _resolve_hf_revision(model_id)

        # Share the text-side load planner so single-GPU, CPU, and sharded
        # placement follow one contract. 4-bit is not used for vision (not
        # pre-registered), so load_in_4bit is fixed False.
        load_kwargs, move_to_device, _ = _plan_model_load(
            torch_dtype=torch_dtype,
            device_map=device_map,
            load_in_4bit=False,
        )

        self.processor = AutoProcessor.from_pretrained(model_id)
        # Some tokenizers (e.g. Pixtral's) ship no pad token; the processor's
        # padding=True then errors. Reuse EOS as PAD — scoring masks padded
        # positions and only consumes prompt-length logits, so this changes
        # no logprob.
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None and tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.model = _load_vision_lm(model_id, **load_kwargs)
        if move_to_device:
            self.model = self.model.to(device)
        self.model.eval()

        # Under accelerate sharding (device_map) the requested ``device``
        # is not where the input embeddings live. Send all inputs to the
        # embedding device so the CPU, single-GPU, and sharded paths share
        # one code path. Mirrors the text-side adapter.
        self.input_device = next(self.model.parameters()).device
        self.sampling_params["effective_device"] = str(self.input_device)

        # Thinking-capable chat templates (Qwen3-VL-style) default to
        # emitting a hidden <think>...</think> trace, which would
        # contaminate the no-CoT condition. Detect support once and pass
        # enable_thinking=False at render time; templates without the
        # knob (Qwen2-VL, LLaVA-OneVision) are untouched, so existing
        # caches stay valid. See docs/methodology_decisions.md
        # (2026-06-12 Qwen3 entry, decision 3).
        self._supports_enable_thinking = "enable_thinking" in (
            self._chat_template_source()
        )

    # ----- shared helpers -----

    def _chat_template_source(self) -> str:
        """
        Concatenated chat-template source text of the processor and its
        tokenizer (either may carry the template, depending on the model
        family). Used only to detect whether the template accepts the
        ``enable_thinking`` kwarg; returns ``""`` when no template is
        exposed.
        """
        parts: list[str] = []
        for owner in (self.processor, getattr(self.processor, "tokenizer", None)):
            template = getattr(owner, "chat_template", None)
            if isinstance(template, str):
                parts.append(template)
        return "\n".join(parts)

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
        generic HF multimodal chat format: a single user message whose
        ``content`` is a typed list of dicts. This format is shared across
        the panel families (Qwen-VL, LLaVA/-OneVision, Gemma 3, Pixtral) —
        each processor's chat template iterates the same ``content`` list.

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
        # Disable template-level hidden reasoning where the template
        # supports it (Qwen3-VL-style enable_thinking). Phase 2b has no
        # CoT condition yet; when one is added, this becomes a parameter
        # and the choice gets its own methodology entry.
        template_kwargs: dict[str, Any] = (
            {"enable_thinking": False} if self._supports_enable_thinking else {}
        )
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        return text

    def _cast_float_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Cast floating-point processor outputs (e.g. ``pixel_values``) to the
        model's compute dtype, in place.

        Some vision towers do not auto-cast their image branch: Pixtral's
        patch-conv raises ``Input type (FloatTensor) and weight type
        (BFloat16) should be the same`` because the processor emits float32
        ``pixel_values`` while the model is bf16. Qwen-VL / LLaVA cast
        internally, so this is a no-op there. Integer tensors (``image_grid_thw``,
        ``image_sizes``, ``token_type_ids``) are left untouched.
        """
        model_dtype = self.model.dtype
        for key, value in inputs.items():
            if torch.is_tensor(value) and value.is_floating_point():
                inputs[key] = value.to(model_dtype)
        return inputs

    @staticmethod
    def _extend_token_type_ids(
        prompt_token_type_ids: torch.Tensor, n_completion: int
    ) -> torch.Tensor:
        """
        Extend Gemma 3's ``token_type_ids`` over the appended completion
        tokens (all plain text → type 0) so it spans the full ``input_ids``.

        Gemma 3 builds a bidirectional image-block attention mask indexed by
        ``token_type_ids`` (1 = image token). The scoring path concatenates
        completion tokens onto the prompt, so the prompt-length token-type map
        must grow to the combined length or the mask indexes out of bounds and
        the model dies with a device-side assert (see
        ``gemma3/modeling_gemma3.py`` ``inner_mask``).
        """
        completion_tt = torch.zeros(
            (prompt_token_type_ids.size(0), n_completion),
            dtype=prompt_token_type_ids.dtype,
            device=prompt_token_type_ids.device,
        )
        return torch.cat([prompt_token_type_ids, completion_tt], dim=1)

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
        ).to(self.input_device)
        prompt_ids = prompt_inputs.input_ids
        n_prompt = prompt_ids.size(1)
        # Everything in prompt_inputs EXCEPT input_ids/attention_mask/
        # token_type_ids is cached image-related state reused across forwards.
        # token_type_ids is per-token (prompt-length) and must be re-extended
        # for each candidate, so it is handled separately below.
        text_only_keys = {"input_ids", "attention_mask", "token_type_ids"}
        cached_image_inputs: dict[str, Any] = {
            k: v for k, v in prompt_inputs.items() if k not in text_only_keys
        }
        cached_image_inputs = self._cast_float_inputs(cached_image_inputs)
        prompt_token_type_ids = (
            prompt_inputs["token_type_ids"]
            if "token_type_ids" in prompt_inputs
            else None
        )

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
            ).input_ids.to(self.input_device)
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
            if prompt_token_type_ids is not None:
                model_kwargs["token_type_ids"] = self._extend_token_type_ids(
                    prompt_token_type_ids, n_completion
                )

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
        ).to(self.input_device)
        # Match the model's compute dtype (Pixtral's vision tower won't auto-cast
        # float32 pixel_values). token_type_ids here is prompt-length, which is
        # correct for generate's initial forward; generate extends it internally.
        inputs = self._cast_float_inputs(inputs)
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
