"""
src/llm/adapters/hf_transformers.py

ModelAdapter implementation backed by the Hugging Face ``transformers``
library. Loads a tokenizer and a causal language model and provides:

- ``score_completions(prompt, completions)`` — sum-of-per-token logprobs
  of each completion's tokens, conditioned on the prompt tokens. Used by
  regimes 2 (raw max-likelihood) and 3 (DC-PMI) of the Phase 1 evaluation.
- ``generate(prompt, max_new_tokens, stop)`` — greedy free-form
  generation with full provenance (per-token logprobs and token ids
  optionally exposed). Used by regime 1 (verbalized forced choice).

Loading is hardware-agnostic via three knobs (see :class:`HFTransformersAdapter`):

- ``device`` / ``torch_dtype`` — CPU + fp32 by default (the validation
  setup); pass ``device="cuda"`` + ``torch_dtype="bfloat16"`` to run the
  scale-up models on a single GPU.
- ``device_map="auto"`` — let ``accelerate`` shard a model across
  multiple GPUs (or GPU+CPU offload) when it does not fit on one device.
  When set, the model is **not** ``.to(device)``-moved; accelerate owns
  placement and inputs are sent to the embedding device.
- ``load_in_4bit=True`` — NF4 quantization via ``bitsandbytes`` (GPU-only,
  lazily imported). This is the **pre-registered exception** for tiers
  that do not fit in full precision; it perturbs logprobs, so DC-PMI /
  raw-logprob numbers from a quantized run are not directly comparable to
  full-precision ones. See ``docs/methodology_decisions.md`` (2026-06-04
  scale-up entry).

Reference: standard log-likelihood scoring recipe used by lm-evaluation
-harness and Lampinen et al. (2024). For each completion token at
position ``p`` in the combined prompt+completion sequence, the logprob
is the ``log_softmax`` of the model's logits at position ``p - 1``.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.llm.adapter import CompletionScore, GenerationResult, ModelAdapter


def environment_provenance() -> dict[str, str]:
    """
    Library/interpreter versions for per-row provenance.

    Logprobs are not bit-identical across torch / transformers versions
    (or Python builds), so every raw JSONL row must be self-describing
    about the environment that produced it — the runs span a CPU
    validation box and the ALAMBIC GPU cluster. Recorded into
    ``sampling_params``; **not** part of any cache key, so adding these
    fields does not invalidate existing caches. See
    ``docs/methodology_decisions.md`` (2026-06-12 environment-policy
    entry, decision 4).

    Returns
    -------
    dict[str, str]
        ``torch_version``, ``transformers_version``, ``python_version``.
    """
    return {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
    }


class HFTransformersAdapter(ModelAdapter):
    """
    Score and generate with an HF causal LM on CPU or GPU.

    Parameters
    ----------
    model_id : str
        HF Hub model identifier (e.g. "Qwen/Qwen2.5-1.5B-Instruct").
    device : str, optional
        torch device string for single-device placement. Default "cpu".
        Ignored when ``device_map`` is set or ``load_in_4bit`` is True
        (accelerate / bitsandbytes own placement in those cases).
    torch_dtype : torch.dtype or str, optional
        Compute dtype. Default ``torch.float32``. Accepts a ``torch.dtype``
        or one of the strings ``"float32"``/``"fp32"``, ``"float16"``/
        ``"fp16"``, ``"bfloat16"``/``"bf16"``, or ``"auto"`` (infer from
        the model config). Use ``"bfloat16"`` on GPU for the scale-up
        models.
    device_map : str or dict, optional
        Passed straight to ``from_pretrained`` for multi-device sharding
        (e.g. ``"auto"``). When given, the model is not ``.to(device)``-
        moved. Requires ``accelerate``.
    load_in_4bit : bool, optional
        Load NF4-quantized via ``bitsandbytes`` (GPU-only). Defaults
        ``device_map`` to ``"auto"`` when not otherwise set. **Pre-
        registered exception** for the largest tiers only — quantization
        changes logprobs (see module docstring). Raises a clear error if
        ``bitsandbytes`` is not installed.
    sampling_params : dict, optional
        Recorded into every ``CompletionScore`` and ``GenerationResult``
        for provenance. For scoring, this has no effect on the math
        (sum-of-logprobs is deterministic given the weights). For
        generation, this adapter always runs greedy / ``temperature=0``;
        ``temperature`` and ``max_new_tokens`` are added at call time
        and override anything in ``sampling_params`` with the same key.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        torch_dtype: torch.dtype | str = torch.float32,
        device_map: str | dict[str, Any] | None = None,
        load_in_4bit: bool = False,
        sampling_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        # Record the precision/placement knobs into provenance so every
        # raw row is self-describing. These are NOT part of the runner's
        # cache key (hash of prompt + completion / max_new_tokens), so
        # enriching them does not invalidate existing caches — but it does
        # mean a both-precisions comparison of the SAME model_id must use a
        # distinct --output-dir, or the second run is wrongly cache-skipped.
        self.sampling_params = {
            **(sampling_params or {}),
            "torch_dtype": str(_resolve_dtype(torch_dtype)),
            "device": device,
            "device_map": device_map,
            "load_in_4bit": load_in_4bit,
            **environment_provenance(),
        }
        self.model_revision = _resolve_hf_revision(model_id)

        load_kwargs, move_to_device, _ = _plan_model_load(
            torch_dtype=torch_dtype,
            device_map=device_map,
            load_in_4bit=load_in_4bit,
        )
        if load_in_4bit:
            load_kwargs["quantization_config"] = _build_4bit_config(torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        if move_to_device:
            self.model = self.model.to(device)
        self.model.eval()

        # When accelerate shards the model (device_map / 4-bit), the
        # requested ``device`` string is not where the input embeddings
        # live. Send inputs to the embedding device in all cases so the
        # CPU, single-GPU, and sharded paths share one code path.
        self.input_device = next(self.model.parameters()).device
        # The requested ``device`` is ignored under device_map placement,
        # so a sharded GPU run would otherwise record ``device='cpu'``.
        # Record where the model actually landed.
        self.sampling_params["effective_device"] = str(self.input_device)

    # ----- regime 2 / 3 scoring -----

    @torch.no_grad()
    def score_completions(
        self,
        prompt: str,
        completions: list[str],
    ) -> list[CompletionScore]:
        return [self._score_one(prompt, completion) for completion in completions]

    def _score_one(self, prompt: str, completion: str) -> CompletionScore:
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        combined_ids = self.tokenizer(
            prompt + completion, return_tensors="pt"
        ).input_ids
        n_prompt = prompt_ids.size(1)
        n_combined = combined_ids.size(1)
        n_completion = n_combined - n_prompt

        if n_completion <= 0:
            raise ValueError(
                f"Tokenization yielded no completion tokens for "
                f"completion={completion!r}"
            )

        if not torch.equal(combined_ids[0, :n_prompt], prompt_ids[0]):
            raise ValueError(
                "Prompt+completion tokenization does not preserve the "
                "prompt-alone tokens at the boundary; logprob alignment "
                "would be wrong. Choose a prompt that ends at a clean "
                "tokenization boundary (e.g. after a newline)."
            )

        combined_ids = combined_ids.to(self.input_device)
        outputs = self.model(input_ids=combined_ids)
        # logits[0, t, :] predicts the token at position t + 1.
        # The completion occupies positions [n_prompt, n_combined - 1],
        # so we need the logits at positions [n_prompt - 1, n_combined - 2].
        completion_logits = outputs.logits[0, n_prompt - 1 : n_combined - 1, :]
        log_probs = F.log_softmax(completion_logits, dim=-1)
        completion_token_ids = combined_ids[0, n_prompt:n_combined]
        token_logprobs_t = log_probs.gather(
            1, completion_token_ids.unsqueeze(1)
        ).squeeze(1)
        token_logprobs: list[float] = token_logprobs_t.tolist()
        sequence_logprob = float(sum(token_logprobs))

        return CompletionScore(
            prompt=prompt,
            completion=completion,
            sequence_logprob=sequence_logprob,
            token_logprobs=token_logprobs,
            n_completion_tokens=n_completion,
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=datetime.now(timezone.utc),
            sampling_params=self.sampling_params,
        )

    # ----- regime 1 generation -----

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.input_device)
        n_prompt_tokens: int = inputs.input_ids.size(1)

        # HF emits a "no pad_token_id specified" warning otherwise; for
        # batch=1 greedy decoding this is a cosmetic fix only.
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        # Override the model's shipped sampling defaults (Qwen 2.5 ships
        # with temperature=0.7, top_p=0.8, top_k=20 in its generation_config)
        # with the HF-canonical no-op values. These are ignored in greedy
        # mode (do_sample=False) but otherwise trigger one warning per call,
        # which would flood the runner output. See
        # transformers.generation.configuration_utils._validate_default_values.
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=pad_id,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
        )

        full_ids: list[int] = outputs.sequences[0].tolist()
        generated_ids: list[int] = full_ids[n_prompt_tokens:]

        # Per-token logprobs of each generated token, computed against the
        # logits HF emitted at that step. outputs.scores has the same
        # length as generated_ids for greedy decoding.
        token_logprobs: list[float] = []
        for step, score_tensor in enumerate(outputs.scores):
            if step >= len(generated_ids):
                break
            log_probs = F.log_softmax(score_tensor[0], dim=-1)
            token_logprobs.append(float(log_probs[generated_ids[step]].item()))

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Default finish_reason from HF's native stopping behavior. EOS
        # detection uses presence-in-sequence rather than last-token because
        # some tokenizers append a trailing newline after EOS.
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None and eos_id in generated_ids:
            finish_reason: str | None = "eos_token"
        elif len(generated_ids) >= max_new_tokens:
            finish_reason = "max_new_tokens"
        else:
            finish_reason = None

        # Override with stop-sequence truncation, performed in text space.
        # The returned token-id list and per-token logprobs cover the
        # full pre-truncation generation; the regime-1 use case parses
        # the text, so this asymmetry is documented but not material.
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

        return GenerationResult(
            prompt=prompt,
            generated_text=truncated_text,
            generated_token_ids=generated_ids,
            token_logprobs=token_logprobs,
            finish_reason=finish_reason,
            model_id=self.model_id,
            model_revision=self.model_revision,
            timestamp_utc=datetime.now(timezone.utc),
            sampling_params={
                **self.sampling_params,
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
            },
        )


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _resolve_dtype(torch_dtype: torch.dtype | str) -> torch.dtype | str:
    """
    Normalize a dtype argument to a ``torch.dtype`` (or the literal
    string ``"auto"``, which ``from_pretrained`` interprets as "infer
    from the model config").

    Parameters
    ----------
    torch_dtype : torch.dtype or str
        A ``torch.dtype`` (returned as-is), ``"auto"``, or one of the
        aliases in ``_DTYPE_ALIASES`` (case-insensitive).

    Returns
    -------
    torch.dtype or str
        The resolved dtype, or ``"auto"``.

    Raises
    ------
    ValueError
        If a string is given that is neither ``"auto"`` nor a known alias.
    """
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    key = str(torch_dtype).lower()
    if key == "auto":
        return "auto"
    if key not in _DTYPE_ALIASES:
        raise ValueError(
            f"Unknown torch_dtype {torch_dtype!r}; expected a torch.dtype, "
            f"'auto', or one of {sorted(_DTYPE_ALIASES)}."
        )
    return _DTYPE_ALIASES[key]


def _plan_model_load(
    *,
    torch_dtype: torch.dtype | str,
    device_map: str | dict[str, Any] | None,
    load_in_4bit: bool,
) -> tuple[dict[str, Any], bool, str | dict[str, Any] | None]:
    """
    Pure planner for ``from_pretrained``: decide the load kwargs and
    whether the caller must ``.to(device)`` afterwards.

    Kept free of any heavy / GPU-only object (no ``BitsAndBytesConfig``
    here) so it can be unit-tested on a CPU-only box. The quantization
    config itself is built separately in :func:`_build_4bit_config`,
    behind the ``bitsandbytes`` guard, only when actually loading.

    Parameters
    ----------
    torch_dtype : torch.dtype or str
        Forwarded to :func:`_resolve_dtype`.
    device_map : str or dict or None
        Multi-device placement map (e.g. ``"auto"``), or None for
        single-device.
    load_in_4bit : bool
        Whether NF4 quantization is requested. Forces ``device_map`` to
        ``"auto"`` when none was given (bitsandbytes requires accelerate
        placement).

    Returns
    -------
    load_kwargs : dict
        Kwargs for ``from_pretrained`` (``torch_dtype`` always; plus
        ``device_map`` when sharding/quantizing). The ``quantization_config``
        is added by the caller.
    move_to_device : bool
        True when the caller should ``.to(device)`` the loaded model
        (single-device path); False when accelerate owns placement.
    effective_device_map : str or dict or None
        The device_map actually in effect after the 4-bit default.
    """
    effective_device_map = device_map
    if load_in_4bit and effective_device_map is None:
        effective_device_map = "auto"

    load_kwargs: dict[str, Any] = {"torch_dtype": _resolve_dtype(torch_dtype)}
    if effective_device_map is not None:
        load_kwargs["device_map"] = effective_device_map

    move_to_device = effective_device_map is None
    return load_kwargs, move_to_device, effective_device_map


def _build_4bit_config(torch_dtype: torch.dtype | str) -> Any:
    """
    Build a 4-bit NF4 ``BitsAndBytesConfig``, importing ``bitsandbytes``
    lazily so the rest of the adapter works on a CPU-only install.

    The 4-bit *compute* dtype is the resolved ``torch_dtype`` when it is a
    real ``torch.dtype``; ``"auto"`` falls back to ``bfloat16`` (the
    standard recommendation for NF4 compute).

    Raises
    ------
    RuntimeError
        If ``bitsandbytes`` is not installed (it is GPU-only).
    """
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "load_in_4bit=True requires the 'bitsandbytes' package, which is "
            "GPU-only. Install it on the GPU host: pip install bitsandbytes "
            "(and a CUDA build of torch)."
        ) from exc

    from transformers import BitsAndBytesConfig

    compute_dtype = _resolve_dtype(torch_dtype)
    if not isinstance(compute_dtype, torch.dtype):
        compute_dtype = torch.bfloat16

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def _resolve_hf_revision(model_id: str) -> str:
    """
    Best-effort: query the HF Hub for the current main-branch commit
    hash of ``model_id``. Returns ``"unknown"`` if offline or the
    lookup fails. This is used only for provenance — the actual
    weights loaded by ``from_pretrained`` are whatever is cached
    locally or downloaded.
    """
    try:
        info = HfApi().model_info(model_id)
        return info.sha or "unknown"
    except (HfHubHTTPError, OSError, ConnectionError):
        return "unknown"


def _smoke_test() -> None:
    """
    End-to-end smoke test exercising BOTH score_completions and generate.

    Loads Qwen 2.5 1.5B Instruct, picks one item per family from
    ``stimuli_phase1.csv`` (one circle-conclusion, one point-conclusion),
    renders the Phase-1 prompt with ``src.llm.prompts.render_full_prompt``,
    and runs both:

    - regime-2 logprob scoring on the option contents (argmax pick),
    - regime-1 generation + letter-choice parse.

    Not a pytest test (loading 1.5B parameters is too slow for CI);
    run manually with::

        python -m src.llm.adapters.hf_transformers
    """
    import sys

    import pandas as pd

    from src.config import DATA_PROCESSED
    from src.llm.parse import parse_letter_choice
    from src.llm.prompts import get_option_letters, render_full_prompt

    sys.stdout.reconfigure(encoding="utf-8")

    print("Loading Qwen/Qwen2.5-1.5B-Instruct (first run downloads ~3 GB)...")
    adapter = HFTransformersAdapter(model_id="Qwen/Qwen2.5-1.5B-Instruct")
    print(f"  model_id        = {adapter.model_id}")
    print(f"  model_revision  = {adapter.model_revision}")

    df = pd.read_csv(
        DATA_PROCESSED / "stimuli_phase1.csv",
        encoding="utf-8",
        keep_default_na=False,
    )
    # One item per family: inv_001 is circle-conclusion (5 options),
    # inv_019 is the first point-conclusion item (4 options).
    sample = df[df.item_id.isin(["inv_001", "inv_019"])]

    for _, row in sample.iterrows():
        n_conc = int(row.n_conclusions)
        premises = [row[f"premise_{i}"] for i in range(1, 5)]
        candidates = [row[f"conclusion_{i}"] for i in range(1, n_conc + 1)]

        prompt = render_full_prompt(premises, candidates)

        print("=" * 70)
        print(
            f"item_id={row.item_id}  validity={row.validity}  "
            f"family={row.inference_family}  PPCC={row.problem_number}"
        )
        print("=" * 70)

        # Regime 2: logprob scoring on option contents.
        scores = adapter.score_completions(prompt, candidates)
        argmax_idx = max(range(len(scores)), key=lambda i: scores[i].sequence_logprob)
        correct_idx = int(row.correct_answer_index)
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
        verdict = "CORRECT" if argmax_idx == correct_idx else "WRONG"
        print(
            f"  → correct=({chr(ord('a') + correct_idx)})  "
            f"model=({chr(ord('a') + argmax_idx)})  {verdict}"
        )

        # Regime 1: free-form generation + parse.
        gen = adapter.generate(prompt, max_new_tokens=32)
        letters = get_option_letters(n_conc)
        parsed = parse_letter_choice(gen.generated_text, letters)
        print("\n[regime 1: verbalized FC]")
        print(f"  generated_text = {gen.generated_text!r}")
        print(f"  finish_reason  = {gen.finish_reason}")
        if parsed is not None:
            verdict = "CORRECT" if parsed == correct_idx else "WRONG"
            print(
                f"  parsed = {parsed} ({letters[parsed]})  "
                f"correct=({letters[correct_idx]})  {verdict}"
            )
        else:
            print("  parsed = None  → PARSE FAILURE")
        print()


if __name__ == "__main__":
    _smoke_test()
