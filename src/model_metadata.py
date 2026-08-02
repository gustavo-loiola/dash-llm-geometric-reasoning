"""
src/model_metadata.py

Curated, hand-maintained metadata for the evaluated models: family, nominal
parameter count, base-vs-instruct status, access (local vs hosted), modality,
and best-effort public release month.

Why curated (not parsed from the id). The reasoning-structure analysis
(``src/18_fit_reasoning_models.py``) enters model **size** and **family** as
*formal fixed-effect predictors*, so the values must be honest rather than
regex-guessed: hosted models carry no size in their id, the exact-vs-nominal
parameter count matters for ``log`` scaling only weakly but the base-vs-instruct
flag and the family label cannot be inferred reliably from a regex alone. The
heuristic ``model_size_b()`` in ``src/14e_phase2b_visual_cross_model_bias.py``
stays the *presentation-only* size parser; this table is the source of truth for
statistics. A unit test (``tests/test_model_metadata.py``) cross-checks the two
wherever the heuristic resolves, and asserts every discovered model id has a row
here — so a newly added run (e.g. the pending GPT / Claude / extra-Google models)
fails the test loudly until its row is added.

Nominal parameter count. ``n_params_b`` is the **nominal/marketing** size — the
conventional family-ladder axis (``Qwen2.5-7B`` → 7.0, not the 7.61 B from the
weight count). Undisclosed for hosted models (``gemini-2.5-flash``) → ``NaN``;
those rows drop from the ``log_n_params`` predictor (reported by the consumer).

Release month. ``release`` is a best-effort public-release ``YYYY-MM`` string,
**descriptive only** (no statistic depends on it). Sources: each vendor's model
card / technical report on the Hugging Face Hub (accessed 2026-06). It is
recorded for ordering/plot context and may be approximate.

See ``docs/methodology_decisions.md`` (2026-06-24 reasoning-text entry,
decision 3) and ``docs/data_sources.md``.
"""

from __future__ import annotations

import math

import pandas as pd

# One row per evaluated model id. ``n_params_b`` is nominal billions (NaN when
# the vendor does not disclose it). ``is_instruct`` is True for any post-trained
# / chat / instruction-tuned checkpoint, False for a pretrained base checkpoint.
# Sources: vendor model cards / technical reports on the HF Hub (accessed 2026-06).
_METADATA_ROWS: list[dict] = [
    # --- DeepSeek LLM (2023-11) ---
    {
        "model_id": "deepseek-ai/deepseek-llm-7b-base",
        "family": "deepseek",
        "generation": "deepseek-llm",
        "n_params_b": 7.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2023-11",
    },
    {
        "model_id": "deepseek-ai/deepseek-llm-7b-chat",
        "family": "deepseek",
        "generation": "deepseek-llm",
        "n_params_b": 7.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2023-11",
    },
    # --- DeepSeek-R1-Distill-Qwen (2025-01); Phase 3 always-thinking family ---
    # Distilled reasoning models: Qwen2.5 backbones fine-tuned on R1 traces, so
    # the chat template always emits <think> (no enable_thinking toggle). Tagged
    # family="deepseek-r1-distill" — distinct from both base "deepseek" (LLM) and
    # "qwen" — so a family covariate never silently pools a distilled R1 model
    # with either. They contribute only the `think` (variant="full_think")
    # cell of the within-model reasoning factor (no genuine none/prompted
    # counterpart); see docs/methodology_decisions.md (2026-07-08 Phase 3 entry,
    # D1, and the 2026-07-16 rename amendment). n_params_b is the nominal
    # backbone size (7/14/32 B).
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "family": "deepseek-r1-distill",
        "generation": "deepseek-r1-distill",
        "n_params_b": 7.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "family": "deepseek-r1-distill",
        "generation": "deepseek-r1-distill",
        "n_params_b": 14.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "family": "deepseek-r1-distill",
        "generation": "deepseek-r1-distill",
        "n_params_b": 32.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    # 2026-07-23 reopen (docs/methodology_decisions.md 2026-07-23 entry; extends
    # the 2026-07-08 Phase 3 D1). A LLAMA-backbone R1-Distill: same distillation
    # recipe and family label as the three Qwen distills above (the recipe, not
    # the backbone, defines the family), so it never pools with base Llama, base
    # DeepSeek-LLM, or Qwen in a family covariate. Added to break the all-Qwen
    # backbone confound in the think slice; low-risk (same always-thinking
    # template that appends <think>). NOT YET RUN — pending the smoke.
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "family": "deepseek-r1-distill",
        "generation": "deepseek-r1-distill",
        "n_params_b": 8.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    # --- Qwen2.5 (2024-09); base + instruct at each rung ---
    {
        "model_id": "Qwen/Qwen2.5-1.5B",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 1.5,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 1.5,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-3B",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 3.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 3.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-7B",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 7.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 7.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-14B",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 14.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 14.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-32B",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 32.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "Qwen/Qwen2.5-32B-Instruct",
        "family": "qwen",
        "generation": "qwen2.5",
        "n_params_b": 32.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    # --- Qwen3 (2025-04); the unsuffixed checkpoints are the post-trained models,
    #     "-Base" is the pretrained one ---
    {
        "model_id": "Qwen/Qwen3-0.6B",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 0.6,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-4B",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 4.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-4B-Base",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 4.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-8B",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 8.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-8B-Base",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 8.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-14B",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 14.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    {
        "model_id": "Qwen/Qwen3-32B",
        "family": "qwen",
        "generation": "qwen3",
        "n_params_b": 32.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    # --- Google Gemma 2 (2024-06); nominal 2/9/27 B ---
    {
        "model_id": "google/gemma-2-2b-it",
        "family": "gemma",
        "generation": "gemma2",
        "n_params_b": 2.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-06",
    },
    {
        "model_id": "google/gemma-2-9b",
        "family": "gemma",
        "generation": "gemma2",
        "n_params_b": 9.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-06",
    },
    {
        "model_id": "google/gemma-2-9b-it",
        "family": "gemma",
        "generation": "gemma2",
        "n_params_b": 9.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-06",
    },
    {
        "model_id": "google/gemma-2-27b",
        "family": "gemma",
        "generation": "gemma2",
        "n_params_b": 27.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-06",
    },
    {
        "model_id": "google/gemma-2-27b-it",
        "family": "gemma",
        "generation": "gemma2",
        "n_params_b": 27.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-06",
    },
    # --- Meta Llama 3.1 (2024-07) / 3.2 (2024-09) ---
    {
        "model_id": "meta-llama/Llama-3.1-8B",
        "family": "llama",
        "generation": "llama3.1",
        "n_params_b": 8.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-07",
    },
    {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "family": "llama",
        "generation": "llama3.1",
        "n_params_b": 8.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-07",
    },
    {
        "model_id": "meta-llama/Llama-3.2-1B",
        "family": "llama",
        "generation": "llama3.2",
        "n_params_b": 1.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "meta-llama/Llama-3.2-1B-Instruct",
        "family": "llama",
        "generation": "llama3.2",
        "n_params_b": 1.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B",
        "family": "llama",
        "generation": "llama3.2",
        "n_params_b": 3.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "family": "llama",
        "generation": "llama3.2",
        "n_params_b": 3.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-09",
    },
    # --- Microsoft Phi ---
    {
        "model_id": "microsoft/Phi-3.5-mini-instruct",
        "family": "phi",
        "generation": "phi3.5",
        "n_params_b": 3.8,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-08",
    },
    # phi-4 ships as a single SFT+DPO checkpoint (no separate base release);
    # classed instruct per the phi-4 technical report (post-trained, chat-formatted).
    {
        "model_id": "microsoft/phi-4",
        "family": "phi",
        "generation": "phi4",
        "n_params_b": 14.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-12",
    },
    # 2026-07-23 reopen (docs/methodology_decisions.md 2026-07-23 entry; extends
    # the 2026-07-08 Phase 3 D1). A reasoning-native model on a NON-Qwen, non-
    # DeepSeek backbone — the primary value of the reopen, giving the think slice
    # backbone diversity so the effort/H2 mechanism is not a Qwen-family artifact.
    # generation="phi4-reasoning" is DELIBERATELY distinct from plain phi-4
    # ("phi4"): src/26 groups on (family, generation, n_params_b) and both are
    # 14B, so a shared generation would pool the reasoning post-train with the
    # non-reasoning phi-4 in one size-generation cell. family stays "phi" (honest
    # vendor lineage; the reasoning-vs-not split is carried by generation + think-
    # slice membership, unlike the cross-vendor R1-Distill which needed its own
    # family). NOT YET RUN — pending the smoke.
    {
        "model_id": "microsoft/Phi-4-reasoning",
        "family": "phi",
        "generation": "phi4-reasoning",
        "n_params_b": 14.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-04",
    },
    # --- Mistral ---
    {
        "model_id": "mistralai/Mistral-7B-v0.3",
        "family": "mistral",
        "generation": "mistral-7b",
        "n_params_b": 7.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2024-05",
    },
    {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "mistral",
        "generation": "mistral-7b",
        "n_params_b": 7.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2024-05",
    },
    {
        "model_id": "mistralai/Mistral-Small-24B-Base-2501",
        "family": "mistral",
        "generation": "mistral-small-3",
        "n_params_b": 24.0,
        "is_instruct": False,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    {
        "model_id": "mistralai/Mistral-Small-24B-Instruct-2501",
        "family": "mistral",
        "generation": "mistral-small-3",
        "n_params_b": 24.0,
        "is_instruct": True,
        "access": "local",
        "modality": "text",
        "release": "2025-01",
    },
    # --- Hosted (size undisclosed → NaN; spontaneous-CoT, regime-1 only) ---
    {
        "model_id": "gemini-2.5-flash",
        "family": "gemini",
        "generation": "gemini2.5",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": "2025-06",
    },
    # --- Hosted frontier tier (results/raw-frontier/; 2026-07-15 entry) ---
    #
    # `release` is None where no vendor page states a public release month.
    # Fabricating one is not an option (CLAUDE.md §13) and nothing depends on
    # it — the field is descriptive only. Fill it in if a vendor publishes it.
    #
    # `modality` is "text" throughout: these are the TEXT-arm runs. qwen3.7-plus
    # is natively multimodal, but the adapter sends text-only messages, so the
    # row describes what we actually ran.
    #
    # Model ids verified against live vendor docs on 2026-07-15; see
    # docs/data_sources.md.
    {
        # Genuine frontier reasoner with a READABLE trace (reasoning_content),
        # so it — not the R1-Distill proxies — anchors the Phase-3 tier.
        "model_id": "deepseek-v4-pro",
        "family": "deepseek",
        "generation": "deepseek-v4",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        "model_id": "deepseek-v4-flash",
        "family": "deepseek",
        "generation": "deepseek-v4",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        # Extends the project's own Qwen ladder to the closed frontier with
        # family held constant.
        "model_id": "qwen3.7-plus",
        "family": "qwen",
        "generation": "qwen3.7",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        # 2026-07-22: new Qwen "-max" flagship added at the supervisor's request,
        # one more rung on the Qwen ladder (family held constant). ACCESS
        # UNVERIFIED when added — the id is not yet confirmed live on the Model
        # Studio console; see docs/data_sources.md. n_params_b is NaN: hosted size
        # is undisclosed, and although a "~2.4T" figure circulated second-hand, it
        # is unverified and CLAUDE.md §13 forbids recording it as fact. release is
        # None for the same reason (no vendor page confirmed). modality="text"
        # describes the text-arm run; the vision arm is deferred (no Qwen vision
        # adapter yet, and this id's image support is unconfirmed).
        "model_id": "qwen3.8-max-preview",
        "family": "qwen",
        "generation": "qwen3.8",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    # Anthropic versions each line separately, so Opus 4.8 and Sonnet 5 are
    # contemporaries with different generation numbers. Kept as distinct
    # generations rather than forced into one label.
    {
        "model_id": "claude-opus-4-8",
        "family": "claude",
        "generation": "claude-opus-4.8",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        "model_id": "claude-sonnet-5",
        "family": "claude",
        "generation": "claude-sonnet-5",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    # terra and luna are cost/capability tiers of ONE generation, so they share
    # a generation label (the tier is not recoverable from n_params_b, which is
    # NaN for every hosted model).
    {
        "model_id": "gpt-5.6-terra",
        "family": "gpt",
        "generation": "gpt5.6",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": "2026-07",
    },
    {
        "model_id": "gpt-5.6-luna",
        "family": "gpt",
        "generation": "gpt5.6",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": "2026-07",
    },
    {
        # NOTE thinking cannot be disabled on Gemini 3.x (thinking_level has no
        # "off"), so this model's no-CoT rows are "minimal thinking". See
        # docs/methodology_decisions.md (2026-07-15, D-a).
        "model_id": "gemini-3.5-flash",
        "family": "gemini",
        "generation": "gemini3.5",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        # 2026-07-22: Gemini "pro" preview added at the supervisor's request.
        # Accuracy-only downstream (Group A): Gemini exposes only a thinking
        # SUMMARY, not a native trace. D-a applies with a STRONGER floor: this
        # model rejects MINIMAL (live API accepts only LOW/MEDIUM/HIGH, verified
        # 2026-07-22), so its no-CoT floor is LOW — more forced thinking than
        # gemini-3.5-flash's MINIMAL. `generation` is "gemini3.1", distinct from
        # "gemini3.5": src/26 groups on (family, generation, n_params_b), and these
        # are different model versions. Text access CONFIRMED (a parameter-level 400
        # means the id is valid); n_params_b NaN and release None per CLAUDE.md §13.
        # modality="text" (text arm); the vision arm shares this one row by id. See
        # docs/data_sources.md.
        "model_id": "gemini-3.1-pro-preview",
        "family": "gemini",
        "generation": "gemini3.1",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
    {
        # 2026-07-23: Gemini 3.6 Flash, just released. Group A (thinking summary,
        # not a native trace). Genuine D-a floor: MINIMAL is supported
        # (thinking_level MINIMAL/LOW/MEDIUM/HIGH, default MEDIUM), so unlike
        # gemini-3.1-pro-preview its no-CoT floor is MINIMAL, same as
        # gemini-3.5-flash. `generation` "gemini3.6", distinct from 3.5/3.1.
        # Documented breaking changes do not affect us: GeminiAdapter sends no
        # frequency/presence penalty (the error-throwing case), and temperature=0
        # is merely ignored (a determinism caveat, see docs/data_sources.md).
        # ACCESS pending the smoke; n_params_b NaN and release None per §13.
        "model_id": "gemini-3.6-flash",
        "family": "gemini",
        "generation": "gemini3.6",
        "n_params_b": float("nan"),
        "is_instruct": True,
        "access": "hosted",
        "modality": "text",
        "release": None,
    },
]

_COLUMNS: list[str] = [
    "model_id",
    "family",
    "generation",
    "n_params_b",
    "log_n_params",
    "is_instruct",
    "access",
    "modality",
    "release",
]


def load_model_metadata() -> pd.DataFrame:
    """
    Return the curated model-metadata table.

    Returns
    -------
    pandas.DataFrame
        One row per ``model_id``, columns ``family``, ``generation``,
        ``n_params_b`` (nominal billions; ``NaN`` for hosted), ``log_n_params``
        (natural log of ``n_params_b``; ``NaN`` when size is undisclosed),
        ``is_instruct`` (bool), ``access``, ``modality``, ``release``. Sorted by
        ``family`` then ``n_params_b`` then ``model_id`` for stable display.

    Raises
    ------
    ValueError
        If the static table carries a duplicate ``model_id`` (a maintenance bug).
    """
    df = pd.DataFrame(_METADATA_ROWS)
    dupes = df["model_id"][df["model_id"].duplicated()].tolist()
    if dupes:
        raise ValueError(
            f"Duplicate model_id(s) in model metadata: {sorted(set(dupes))}"
        )
    df["log_n_params"] = df["n_params_b"].apply(
        lambda v: math.log(v) if pd.notna(v) and v > 0 else float("nan")
    )
    df = df[_COLUMNS].sort_values(
        ["family", "n_params_b", "model_id"], na_position="last"
    )
    return df.reset_index(drop=True)


def known_model_ids() -> set[str]:
    """Return the set of model ids that have a curated metadata row."""
    return {row["model_id"] for row in _METADATA_ROWS}


def attach_model_metadata(
    df: pd.DataFrame,
    *,
    model_col: str = "model_id",
    warn: bool = True,
) -> pd.DataFrame:
    """
    Left-join the curated metadata onto ``df`` by ``model_col``.

    Rows whose model id is absent from the metadata table keep ``NaN`` in the
    metadata columns; their ids are returned to the caller's attention via a
    printed warning (so a missing entry surfaces rather than silently dropping a
    model from a size/family analysis).

    Parameters
    ----------
    df : pandas.DataFrame
        Any table carrying a model-id column.
    model_col : str, default ``"model_id"``
        The column to join on.
    warn : bool, default True
        When True, print the unknown model ids (if any) to stdout.

    Returns
    -------
    pandas.DataFrame
        ``df`` with the metadata columns appended.

    Raises
    ------
    KeyError
        If ``model_col`` is not a column of ``df``.
    """
    if model_col not in df.columns:
        raise KeyError(f"{model_col!r} is not a column of the input frame")
    meta = load_model_metadata()
    unknown = sorted(set(df[model_col].dropna().unique()) - set(meta["model_id"]))
    if unknown and warn:
        print(
            "WARNING: no model_metadata row for "
            f"{len(unknown)} model id(s); they will have NaN size/family and "
            "drop from size/family analyses. Add them to "
            f"src/model_metadata.py:\n  " + "\n  ".join(unknown)
        )
    return df.merge(
        meta, how="left", left_on=model_col, right_on="model_id", suffixes=("", "_meta")
    )
