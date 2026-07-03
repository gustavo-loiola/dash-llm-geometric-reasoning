"""
src/16_extract_reasoning_features.py

Extract deterministic surface features of each model's free-text reasoning from
the raw ``generations.jsonl`` files. The Phase-1 aggregator (``03``) keeps only
the parsed letter from these generations and discards the reasoning text; this
script recovers it and turns it into a per-generation feature row, so the
reasoning *structure* — not just the final option — can be analysed against
model size and family.

All features are regex/lexical over ``generated_text``: no API call, no
randomness, fully reproducible. They are **surface proxies** for cognitive
moves (counterexample search, coordinate model-building, hedging, …), not
semantic judgments — see the caveats in ``docs/methodology_decisions.md``
(2026-06-24 reasoning-text entry, decision 2), where the lexicons below are
frozen.

Each output row is keyed by ``(model_id, item_id, cot_condition)`` and carries
``gen_text_sha256`` (fingerprint of the exact ``generated_text`` it was computed
on, via ``src.utils.text_fingerprint``) so it joins to ``phase1_responses.csv``'s
regime-1 rows and to the human parse-audit labels. Features are computed for
**both** generation variants: ``variant="full"`` → ``cot_condition="no_cot"``
and ``variant="full_cot"`` → ``cot_condition="cot"`` (the headline analyses use
the CoT slice; no-CoT is carried for a descriptive contrast).

Usage
-----
    python -m src.16_extract_reasoning_features

Inputs
------
    data/processed/stimuli_phase1.csv
    results/raw-tok1024/**/generations.jsonl   (canonical bucket; see
        docs/methodology_decisions.md 2026-07-02 canonical-switch entry)

Outputs
-------
    data/processed/reasoning_features.csv
        One row per (model_id, item_id, cot_condition). Columns: provenance
        (item_id, problem_number, inference_family, validity, is_locking,
        locked_config_index), model_id, model_revision, cot_condition, variant,
        finish_reason, gen_text_sha256, n_conclusions, and the reasoning
        features (lengths, truncation, commitment, option enumeration, the
        counterexample/definitional/connective/hedging/self-correction marker
        counts, the coordinate-instantiation flag, and the think-tag flag —
        the latter added by the 2026-07-02 tolerate-and-describe amendment).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESULTS_RAW_CANONICAL, ROOT
from src.llm.parse import explain_letter_choice
from src.llm.prompts import get_option_letters
from src.utils import (
    assert_unique_model_ids,
    dedupe_generations,
    discover_model_dirs,
    read_jsonl,
    text_fingerprint,
)

DEFAULT_OUTPUT = DATA_PROCESSED / "reasoning_features.csv"
DEFAULT_RESULTS_RAW = RESULTS_RAW_CANONICAL
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"

# variant → cot_condition (mirrors src/03). Only these two generation variants
# exist; anything else (there is no "baseline" generation) is skipped.
VARIANT_TO_COT: dict[str, str] = {"full": "no_cot", "full_cot": "cot"}


def _compile(patterns: list[str]) -> tuple[re.Pattern[str], ...]:
    """Compile a lexicon to case-insensitive patterns."""
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


# --- Frozen lexicons (docs/methodology_decisions.md 2026-06-24, decision 2) ---

# Counterexample search / hypothetical model construction — the Hamami, Mumma &
# Amalric (2021) scanning-operations mechanism.
_COUNTEREXAMPLE = _compile(
    [
        r"counter-?examples?",
        r"\bsuppose\b",
        r"\bassume\b",
        r"\bimagine\b",
        r"\bwhat if\b",
        r"\bfor (?:example|instance)\b",
        r"\bconsider\b",
        r"\bscenario\b",
    ]
)

# Formal geometric definition usage. Deliberately excludes inside/outside/
# intersect — those are stimulus/option lexemes, so counting them would measure
# prompt restatement, not reasoning.
_DEFINITIONAL = _compile(
    [
        r"\bmeans that\b",
        r"\bby definition\b",
        r"\bdefined as\b",
        r"\bdistance (?:from|between)\b",
        r"\binterior\b",
        r"\bboundary\b",
        r"\bin other words\b",
    ]
)

# Deductive connectives.
_CONNECTIVES = _compile(
    [
        r"\btherefore\b",
        r"\bthus\b",
        r"\bhence\b",
        r"\bbecause\b",
        r"\bsince\b",
        r"\bif\b[^.]*?\bthen\b",
        r"\bmust\b",
        r"\bnecessarily\b",
        r"\bit follows\b",
        r"\bimplies\b",
    ]
)

# Low-confidence / hedging language.
_HEDGING = _compile(
    [
        r"\buncertain\b",
        r"\bplausible\b",
        r"\bi think\b",
        r"\bprobably\b",
        r"\bperhaps\b",
        r"\bmaybe\b",
        r"\bmight\b",
        r"\bnot sure\b",
        r"\bseems? (?:to|like)\b",
        r"\bguess\b",
    ]
)

# Backtracking / revision.
_SELF_CORRECTION = _compile(
    [
        r"\bwait\b",
        r"\bactually\b",
        r"\bhowever\b",
        r"\bon second thought\b",
        r"\b(?:let me )?reconsider\b",
        r"\bcorrection\b",
        r"\bre-?examine\b",
        r"\bhold on\b",
        r"\bmy mistake\b",
        r"\bon reflection\b",
    ]
)

# Concrete model-building: coordinates, radii, centres, numeric assignment.
_COORDINATE = _compile(
    [
        r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)",  # an (x, y) pair
        r"\bradius\b",
        r"\bcent(?:er|re)",  # center / centre / centered / centred
        r"\bcoordinates?\b",
        r"=\s*\(\s*-?\d",  # "A = (0, 0)" style assignment
        r"\bunit circle\b",
    ]
)

# Thinking-format delimiters. Post-trained Qwen3 models drift into their
# trained <think> format spontaneously at the 1024-token canonical budget;
# the registered decision is to keep those generations and *describe* the
# behavior, so its presence is a feature, not a filter. Amendment to the
# frozen 2026-06-24 feature set — see docs/methodology_decisions.md
# (2026-07-02 tolerate-and-describe entry).
_THINK_TAG = _compile([r"</?think>"])

# Parenthesised option letter, e.g. "(c)" — used to count option enumeration.
_OPTION_LETTER = re.compile(r"\(\s*([a-z])\s*\)", re.IGNORECASE)

# explain_letter_choice status → commitment tier (None when not committed).
_COMMIT_TIER: dict[str, int] = {
    "tier1_commit": 1,
    "answer_first_commit": 1,
    "tier2_commit": 2,
}

# Column order for the output table (provenance first, then features).
ORDERED_COLS: list[str] = [
    "item_id",
    "problem_number",
    "inference_family",
    "validity",
    "is_locking",
    "locked_config_index",
    "model_id",
    "model_revision",
    "cot_condition",
    "variant",
    "finish_reason",
    "gen_text_sha256",
    "n_conclusions",
    "reasoning_char_len",
    "reasoning_word_len",
    "reasoning_token_len",
    "truncated",
    "committed",
    "commit_status",
    "commit_tier",
    "option_enumeration_count",
    "option_enumeration_coverage",
    "counterexample_markers",
    "definitional_moves",
    "logical_connectives",
    "hedging",
    "self_correction",
    "coordinate_instantiation",
    "think_tag",
]


def count_markers(text: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    """Total number of regex hits over a lexicon (sum of per-pattern findall)."""
    return sum(len(pattern.findall(text)) for pattern in patterns)


def extract_features(
    text: str,
    finish_reason: object,
    generated_token_ids: object,
    n_conclusions: int,
) -> dict:
    """
    Compute the deterministic reasoning features for one generation.

    Parameters
    ----------
    text : str
        The model's ``generated_text`` (``None``/empty allowed).
    finish_reason : object
        The generation's ``finish_reason``; ``"max_new_tokens"`` marks a
        truncation (disables the Tier-2 parse fallback, mirroring the runner).
    generated_token_ids : object
        The token-id list when present (local backends), else ``None``/empty
        (hosted backends) → ``reasoning_token_len`` is ``NaN``.
    n_conclusions : int
        Number of options for this item (selects the allowed-letter set).

    Returns
    -------
    dict
        The feature mapping (see module docstring / ORDERED_COLS).
    """
    text = text or ""
    n_conclusions = int(n_conclusions)
    allowed = get_option_letters(n_conclusions)
    allow_fallback = str(finish_reason) != "max_new_tokens"
    trace = explain_letter_choice(text, allowed, allow_fallback=allow_fallback)

    option_letters = {m.lower() for m in _OPTION_LETTER.findall(text)} & set(allowed)
    enum_count = len(option_letters)

    if isinstance(generated_token_ids, (list, tuple)) and len(generated_token_ids) > 0:
        token_len: float = float(len(generated_token_ids))
    else:
        token_len = float("nan")

    return {
        "reasoning_char_len": len(text),
        "reasoning_word_len": len(text.split()),
        "reasoning_token_len": token_len,
        "truncated": int(str(finish_reason) == "max_new_tokens"),
        "committed": bool(trace.decision_index is not None),
        "commit_status": trace.status,
        "commit_tier": _COMMIT_TIER.get(trace.status),
        "option_enumeration_count": enum_count,
        "option_enumeration_coverage": enum_count / n_conclusions,
        "counterexample_markers": count_markers(text, _COUNTEREXAMPLE),
        "definitional_moves": count_markers(text, _DEFINITIONAL),
        "logical_connectives": count_markers(text, _CONNECTIVES),
        "hedging": count_markers(text, _HEDGING),
        "self_correction": count_markers(text, _SELF_CORRECTION),
        "coordinate_instantiation": int(any(p.search(text) for p in _COORDINATE)),
        "think_tag": int(any(p.search(text) for p in _THINK_TAG)),
    }


def compute_features_for_model(
    model_dir: Path,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract reasoning features for every generation of one model.

    Reads ``generations.jsonl``, applies the same ``(item_id, variant)`` dedup as
    the Phase-1 aggregator, and computes one feature row per surviving
    generation (both ``full`` and ``full_cot`` variants), joined to the stimulus
    provenance columns.

    Parameters
    ----------
    model_dir : Path
        Directory containing ``generations.jsonl`` for a single model.
    stimuli : pd.DataFrame
        The Phase-1 stimuli table (provides ``n_conclusions`` and the
        provenance columns merged onto each row).

    Returns
    -------
    pd.DataFrame
        One row per surviving generation; empty when the model has no
        generations.
    """
    gen_rows = read_jsonl(model_dir / "generations.jsonl")
    if not gen_rows:
        return pd.DataFrame()

    gens = pd.DataFrame(gen_rows)
    if "variant" not in gens.columns:
        gens["variant"] = "full"
    else:
        gens["variant"] = gens["variant"].fillna("full")
    gens = dedupe_generations(gens)

    n_by_item = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))

    out_rows: list[dict] = []
    for rec in gens.to_dict("records"):
        cot_condition = VARIANT_TO_COT.get(str(rec.get("variant")))
        item_id = rec.get("item_id")
        if cot_condition is None or item_id not in n_by_item:
            continue
        text = rec.get("generated_text") or ""
        features = extract_features(
            text,
            rec.get("finish_reason"),
            rec.get("generated_token_ids"),
            int(n_by_item[item_id]),
        )
        row = {
            "item_id": item_id,
            "model_id": rec.get("model_id"),
            "model_revision": rec.get("model_revision"),
            "cot_condition": cot_condition,
            "variant": rec.get("variant"),
            "finish_reason": rec.get("finish_reason"),
            "gen_text_sha256": text_fingerprint(text),
            "n_conclusions": int(n_by_item[item_id]),
        }
        row.update(features)
        out_rows.append(row)

    if not out_rows:
        return pd.DataFrame()

    df = pd.DataFrame(out_rows)
    stim_cols = [
        "item_id",
        "problem_number",
        "inference_family",
        "validity",
        "is_locking",
        "locked_config_index",
    ]
    df = df.merge(stimuli[stim_cols], on="item_id", how="left")
    for col in ORDERED_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[ORDERED_COLS]


def _summary(features: pd.DataFrame) -> pd.DataFrame:
    """Per (cot_condition): n_models, n_rows, and mean of the headline features."""
    rows: list[dict] = []
    for cot_condition, sub in features.groupby("cot_condition", sort=True):
        rows.append(
            {
                "cot_condition": cot_condition,
                "n_models": int(sub["model_id"].nunique()),
                "n_rows": int(len(sub)),
                "mean_word_len": float(sub["reasoning_word_len"].mean()),
                "truncation_rate": float(sub["truncated"].mean()),
                "commit_rate": float(sub["committed"].mean()),
                "mean_counterexample_markers": float(
                    sub["counterexample_markers"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help="Root with one subdir per model holding generations.jsonl "
        "(default: results/raw/).",
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Phase 1 stimuli CSV (default: data/processed/stimuli_phase1.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV (default: data/processed/reasoning_features.csv).",
    )
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli_csv, encoding="utf-8", keep_default_na=False)
    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No model output directories found under {args.results_raw}")
        return
    assert_unique_model_ids(model_dirs)

    frames = [compute_features_for_model(d, stimuli) for d in model_dirs]
    frames = [f for f in frames if not f.empty]
    if not frames:
        print("No generations found; nothing to extract.")
        return
    features = pd.concat(frames, ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False, encoding="utf-8")

    try:
        out_disp = args.output.relative_to(ROOT)
    except ValueError:
        out_disp = args.output
    print(f"Wrote {len(features)} reasoning-feature rows to {out_disp}")
    print("\nSummary by CoT condition:")
    print(_summary(features).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
