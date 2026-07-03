"""
src/03_compute_phase1_responses.py

Aggregate the raw Phase 1 and Phase 2 outputs (``scores.jsonl`` +
``generations.jsonl``) into a clean per-(item, model, regime,
cot_condition) responses table.

Three regimes are produced per item per model:

- ``verbalized_fc`` — parsed letter index from the regime-1 generation
  (may be missing when the model failed to commit; see
  ``docs/methodology_decisions.md``).
- ``raw_logprob`` — argmax over candidates of ``log P(candidate | full_prompt)``.
- ``dc_pmi`` — argmax over candidates of
  ``log P(candidate | full_prompt) − log P(candidate | baseline_prompt)``.

Each regime is reported under one or both ``cot_condition`` values:

- ``no_cot`` — uses ``variant="full"`` for scoring and the regime-1
  ``variant="full"`` generation for parsing.
- ``cot`` — uses ``variant="full_cot"`` for scoring (against the
  CoT-extended prompt) and the ``variant="full_cot"`` generation for
  parsing. DC-PMI under CoT subtracts the **unchanged no-CoT baseline**
  (per ``docs/methodology_decisions.md`` 2026-05-29 Phase 2 entry,
  decision (4)): no ``baseline_cot`` variant exists.

The baseline join is by ``(inference_family, candidate_text)``, not by
``item_id``: the baseline prompt strips the premises, which are the only
per-item-varying piece, so within a family the baseline scores are
shared across all items. The runner's hash-cache exploits this — only
one set of baseline scores per family is stored — and this script reads
that intentional dedup.

Usage
-----
    # Canonical bucket (results/raw-tok1024/ -> phase1_responses_tok1024.csv):
    python -m src.03_compute_phase1_responses
    # Demoted 256-token robustness bucket:
    python -m src.03_compute_phase1_responses --results-raw results/raw \
        --output data/processed/phase1_responses.csv

Inputs
------
    data/processed/stimuli_phase1.csv
    results/raw-tok1024/**/scores.jsonl   (canonical default; see
    results/raw-tok1024/**/generations.jsonl   docs/methodology_decisions.md 2026-07-02)

Outputs
-------
    data/processed/phase1_responses_tok1024.csv
        One row per (item_id, model_id, regime, cot_condition). Columns:
        item-level provenance (item_id, problem_number, inference_family,
        validity, n_conclusions, correct_answer_index), model id/revision,
        regime, cot_condition, predicted_index, predicted_letter,
        correct_bool, and regime-specific score fields (logprob_full,
        logprob_baseline, dcpmi). When the runner was invoked without
        ``--include-cot``, every row has ``cot_condition="no_cot"`` and
        the output is identical to the Phase 1 layout modulo the new
        column.
"""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESPONSES, RESULTS_RAW_CANONICAL, ROOT
from src.llm.parse import parse_letter_choice
from src.llm.prompts import get_option_letters
from src.utils import (
    assert_unique_model_ids,
    dedupe_generations,
    discover_model_dirs,
    read_jsonl,
    text_fingerprint,
)

__all__ = [
    "assert_unique_model_ids",
    "compute_responses_for_model",
    "discover_model_dirs",
    "main",
]

DEFAULT_OUTPUT = RESPONSES
DEFAULT_RESULTS_RAW = RESULTS_RAW_CANONICAL
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"

REGIME_VERBALIZED = "verbalized_fc"
REGIME_RAW = "raw_logprob"
REGIME_DCPMI = "dc_pmi"

COT_NO = "no_cot"
COT_YES = "cot"

# Hidden-reasoning markers that must never appear in a no-CoT generation.
# Thinking mode is a chat-template artifact; Phase 1 scores text models in
# raw completion mode, so these tags are structurally absent at the
# 256-token budget — verified on the cluster panel and locked by the
# tripwire below. See docs/methodology_decisions.md (2026-06-12 Qwen3 entry).
THINK_TAGS = ("<think>", "</think>")

# Post-trained Qwen3 family: at the 1024-token canonical budget these models
# drift spontaneously into their trained thinking format even in completion
# mode (no chat template involved). Registered decision: keep them as they
# are and describe the behavior, so the tripwire downgrades to
# count-and-report for exactly this set; it stays a hard error for every
# other model. See docs/methodology_decisions.md (2026-07-02 entry).
THINK_TAG_TOLERATED_MODELS = frozenset(
    {
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-32B",
    }
)


def _check_think_contamination(gens: pd.DataFrame, model_dir: Path) -> None:
    """
    Guard the no-CoT condition against hidden-reasoning tags.

    A ``<think>``/``</think>`` tag in a ``variant="full"`` row means the
    model produced thinking-format output in the no-CoT condition. For
    models in ``THINK_TAG_TOLERATED_MODELS`` (post-trained Qwen3, per the
    2026-07-02 tolerate-and-describe decision) this is counted and
    reported to stdout but the rows are kept as-is. For every other
    model it is a hard error: the locked completion-mode protocol makes
    template-triggered thinking structurally impossible, so a hit from a
    new family is a protocol violation that must force an explicit
    decision, not pass silently. CoT traces (``variant="full_cot"``) are
    exempt — visible reasoning is the point of that condition.

    Parameters
    ----------
    gens : pd.DataFrame
        Generation rows for one model, with ``variant`` already
        normalized (missing → ``"full"``).
    model_dir : Path
        The model directory, for the report / error message.

    Raises
    ------
    ValueError
        For non-tolerated models, naming the model directory and the
        offending item ids.
    """
    if gens.empty or "generated_text" not in gens.columns:
        return
    no_cot = gens[gens["variant"] == "full"]
    text = no_cot["generated_text"].fillna("")
    contaminated_mask = False
    for tag in THINK_TAGS:
        contaminated_mask = contaminated_mask | text.str.contains(tag, regex=False)
    contaminated = no_cot[contaminated_mask]
    if contaminated.empty:
        return
    model_id = (
        str(gens["model_id"].iloc[0]) if "model_id" in gens.columns else "<unknown>"
    )
    item_ids = sorted(contaminated["item_id"].astype(str).unique())
    preview = ", ".join(item_ids[:10]) + ("…" if len(item_ids) > 10 else "")
    if model_id in THINK_TAG_TOLERATED_MODELS:
        print(
            f"  NOTE: {len(contaminated)} no-CoT generation(s) of {model_id} "
            f"contain {'/'.join(THINK_TAGS)} (items [{preview}]) — tolerated "
            "and kept as-is per docs/methodology_decisions.md (2026-07-02 "
            "tolerate-and-describe entry)."
        )
        return
    raise ValueError(
        f"Think-tag contamination in no-CoT generations under {model_dir}: "
        f"{len(contaminated)} row(s) across items [{preview}] contain "
        f"{'/'.join(THINK_TAGS)}. The no-CoT condition must be free of "
        "hidden reasoning; exclude or re-run this model, or register a "
        "tolerate decision (see docs/methodology_decisions.md, 2026-06-12 "
        "Qwen3 entry and 2026-07-02 amendment)."
    )


def _dedupe_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per ``(item_id, variant, candidate_index)`` — the one
    with the latest ``timestamp_utc``.

    Score rows don't depend on ``max_new_tokens``, but a re-run could
    produce duplicates if the cache key ever changes (e.g. a prompt
    edit that re-hashes everything). Most-recent wins to keep the
    aggregator deterministic.
    """
    if scores.empty:
        return scores
    # Baseline rows share across items, so dedupe baseline on
    # (variant, inference_family, candidate_text) instead of item_id.
    is_baseline = scores["variant"] == "baseline"
    non_baseline = scores[~is_baseline].copy()
    baseline = scores[is_baseline].copy()

    if not non_baseline.empty:
        non_baseline = non_baseline.sort_values(
            ["item_id", "variant", "candidate_index", "timestamp_utc"],
            ascending=[True, True, True, False],
        )
        non_baseline = non_baseline.drop_duplicates(
            ["item_id", "variant", "candidate_index"],
            keep="first",
        )
    if not baseline.empty:
        baseline = baseline.sort_values(
            ["inference_family", "candidate_text", "timestamp_utc"],
            ascending=[True, True, False],
        )
        baseline = baseline.drop_duplicates(
            ["inference_family", "candidate_text"],
            keep="first",
        )
    return pd.concat([non_baseline, baseline], ignore_index=True)


def _argmax_predictions(
    scores_df: pd.DataFrame,
    value_col: str,
    n_conclusions_by_item: dict[str, int],
) -> pd.DataFrame:
    """
    For each item, return the candidate_index that maximises ``value_col``.

    Items whose score rows are incomplete (fewer rows than the item's
    ``n_conclusions``) are dropped — argmax over a partial set would give
    a misleading "winner".
    """
    out_rows: list[dict] = []
    for item_id, sub in scores_df.groupby("item_id", sort=False):
        expected = n_conclusions_by_item[item_id]
        if len(sub) < expected:
            continue
        idx = sub[value_col].idxmax()
        winner = sub.loc[idx]
        out_rows.append(
            {
                "item_id": item_id,
                "predicted_index": int(winner["candidate_index"]),
                "predicted_score": float(winner[value_col]),
            }
        )
    return pd.DataFrame(out_rows)


def _reparse_verbalized_indices(
    gens: pd.DataFrame, n_by_item: dict[str, int]
) -> list[int | None]:
    """
    Re-parse each generation's free-text answer with the *current* parser.

    Replicates ``src/runners/phase1.py`` exactly: the allowed-letter set is
    taken from each item's ``n_conclusions`` and the Tier-2 fallback is disabled
    on ``max_new_tokens`` truncations (see docs/methodology_decisions.md,
    2026-05-28 entry). Recomputing here — rather than trusting the runner's
    stored ``parsed_index`` — keeps ``phase1_responses.csv`` in lockstep with
    ``src.llm.parse`` so a parser improvement is reflected on the next rebuild.

    Parameters
    ----------
    gens : pd.DataFrame
        Generation rows for one CoT condition; must carry ``item_id``,
        ``generated_text``, and ``finish_reason``.
    n_by_item : dict[str, int]
        ``{item_id: n_conclusions}`` — selects the allowed-letter set per item.

    Returns
    -------
    list[int | None]
        The parsed answer index per row (``None`` for ambiguous/unparsed),
        aligned to ``gens`` row order.
    """
    indices: list[int | None] = []
    for item_id, text, finish_reason in zip(
        gens["item_id"], gens["generated_text"], gens["finish_reason"]
    ):
        allowed = get_option_letters(int(n_by_item[str(item_id)]))
        allow_fallback = str(finish_reason) != "max_new_tokens"
        indices.append(
            parse_letter_choice(text or "", allowed, allow_fallback=allow_fallback)
        )
    return indices


def _compute_regimes_for_condition(
    scores: pd.DataFrame,
    gens: pd.DataFrame,
    baseline_lookup: dict[tuple[str, str], float],
    n_by_item: dict[str, int],
    *,
    full_variant: str,
    cot_condition: str,
) -> pd.DataFrame:
    """
    Compute the three regimes for one CoT condition.

    Parameters
    ----------
    scores, gens : pd.DataFrame
        Already filtered to the variant rows for this CoT condition
        (``variant == full_variant``).
    baseline_lookup : dict
        ``{(inference_family, candidate_text): logprob_baseline}`` —
        always built from the no-CoT ``variant="baseline"`` rows, shared
        across CoT and no-CoT conditions (decision (4) of the Phase 2
        methodology entry).
    n_by_item : dict[str, int]
        ``{item_id: n_conclusions}`` for argmax completeness checks.
    full_variant : str
        ``"full"`` for the no-CoT condition, ``"full_cot"`` for CoT.
    cot_condition : str
        ``"no_cot"`` or ``"cot"`` — stamped onto every output row.

    Returns
    -------
    pd.DataFrame
        Long-format rows with ``item_id``, ``regime``, ``cot_condition``,
        ``predicted_index``, regime-specific score fields, and
        ``finish_reason`` (regime 1 only).
    """
    if scores.empty:
        regime2 = pd.DataFrame(columns=["item_id", "predicted_index", "logprob_full"])
        regime3 = pd.DataFrame(
            columns=[
                "item_id",
                "predicted_index",
                "dcpmi",
                "logprob_baseline",
            ]
        )
    else:
        regime2 = _argmax_predictions(scores, "sequence_logprob", n_by_item).rename(
            columns={"predicted_score": "logprob_full"}
        )

        full_with_baseline = scores.copy()
        full_with_baseline["logprob_baseline"] = full_with_baseline.apply(
            lambda r: baseline_lookup.get((r["inference_family"], r["candidate_text"])),
            axis=1,
        )
        full_with_baseline = full_with_baseline.dropna(subset=["logprob_baseline"])
        full_with_baseline["dcpmi"] = (
            full_with_baseline["sequence_logprob"]
            - full_with_baseline["logprob_baseline"]
        )
        regime3 = _argmax_predictions(full_with_baseline, "dcpmi", n_by_item).rename(
            columns={"predicted_score": "dcpmi"}
        )

    regime2["regime"] = REGIME_RAW
    regime3["regime"] = REGIME_DCPMI

    if not gens.empty:
        regime1 = gens[["item_id", "finish_reason"]].copy()
        # The verbalized-FC answer index is recomputed from ``generated_text``
        # with the *current* parser, NOT copied from the runner's
        # generation-time ``parsed_index`` (which freezes whatever parser
        # version produced the run). ``phase1_responses.csv`` is the
        # "parser-only baseline" the human-label overlay sits on
        # (src/03c_apply_human_labels.py); copying a stale parse here silently
        # propagates an old parser into every verbalized_fc analysis, so a
        # later parser improvement never reaches the responses table.
        if "generated_text" in gens.columns:
            regime1["predicted_index"] = _reparse_verbalized_indices(gens, n_by_item)
            # Fingerprint of the exact generation backing this row, so human
            # parse-audit verdicts can be tied to it (and refused after a
            # re-run changes the text). See docs/methodology_decisions.md
            # (2026-06-12 fingerprint amendment).
            regime1["gen_text_sha256"] = (
                gens["generated_text"].fillna("").map(text_fingerprint).values
            )
        else:
            # No ``generated_text`` to re-parse (legacy/malformed file): fall
            # back to the stored parse rather than silently blanking the row.
            regime1["predicted_index"] = gens["parsed_index"].to_numpy()
        regime1["regime"] = REGIME_VERBALIZED
    else:
        regime1 = pd.DataFrame(
            columns=["item_id", "predicted_index", "regime", "finish_reason"]
        )

    # Concatenate only the regimes that actually produced rows. A
    # generate-only model (no logprob scores) yields empty regime2/regime3;
    # an empty frame's object-dtype columns would otherwise be excluded from
    # dtype inference and trip pandas' "concatenation with empty or all-NA
    # entries" FutureWarning. Excluding them up front is the fix pandas
    # itself recommends; the canonical column set is restored downstream by
    # ``compute_responses_for_model``'s ``ordered_cols`` reindex.
    #
    # When *every* regime is empty (e.g. an item whose score rows are all
    # incomplete and which has no generations) we fall back to the full
    # all-empty list, which concatenates without the warning and preserves
    # the original empty-with-columns result so the item drops out cleanly.
    regimes = (regime1, regime2, regime3)
    nonempty_regimes = [frame for frame in regimes if not frame.empty]
    out = pd.concat(nonempty_regimes or list(regimes), ignore_index=True)
    out["cot_condition"] = cot_condition
    return out


def compute_responses_for_model(
    model_dir: Path,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate one model's raw outputs into the responses table.

    Produces rows for both ``cot_condition`` values whenever the
    corresponding raw variants are present. The no-CoT condition uses
    ``variant="full"`` scores + ``variant="full"`` generations. The CoT
    condition uses ``variant="full_cot"`` scores + ``variant="full_cot"``
    generations and subtracts the no-CoT ``variant="baseline"`` from the
    full-CoT logprob for the DC-PMI regime (per
    ``docs/methodology_decisions.md`` 2026-05-29 entry, decision (4)).

    Parameters
    ----------
    model_dir : Path
        Directory containing ``scores.jsonl`` and ``generations.jsonl``
        for a single model.
    stimuli : pd.DataFrame
        The Phase 1 stimuli table (provides ``correct_answer_index`` and
        ``n_conclusions`` per item).

    Returns
    -------
    pd.DataFrame
        One row per (item_id, regime, cot_condition) for this model.
    """
    score_rows = read_jsonl(model_dir / "scores.jsonl")
    gen_rows = read_jsonl(model_dir / "generations.jsonl")
    if not score_rows and not gen_rows:
        return pd.DataFrame()

    scores = pd.DataFrame(score_rows)
    gens = pd.DataFrame(gen_rows)

    # Legacy rows that pre-date the ``variant`` column on generations
    # are by construction the no-CoT regime-1 generation.
    if not gens.empty and "variant" not in gens.columns:
        gens["variant"] = "full"
    elif not gens.empty:
        gens["variant"] = gens["variant"].fillna("full")

    _check_think_contamination(gens, model_dir)

    # ---- Deduplicate cache-coexisting rows ----
    # The runner's cache key includes ``max_new_tokens`` for generations
    # and is per-(prompt, completion) for scores. If a model was re-run
    # at a different ``--max-new-tokens`` budget (e.g. 256 then 512),
    # both rows survive in the JSONL — by design, so the smaller budget
    # is recoverable. But the aggregator must pick one. Policy: prefer
    # the row with the **larger ``max_new_tokens``** (more headroom →
    # more likely to reach a commitment); ties broken by latest
    # ``timestamp_utc``.
    gens = dedupe_generations(gens)
    scores = _dedupe_scores(scores)

    model_id = (
        scores["model_id"].iloc[0] if not scores.empty else gens["model_id"].iloc[0]
    )
    model_revision = (
        scores["model_revision"].iloc[0]
        if not scores.empty
        else gens["model_revision"].iloc[0]
    )

    n_by_item = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))

    # Build the shared baseline lookup once: the runner's hash-cache
    # stores one baseline row per (family, candidate), shared across all
    # items in the family. Both CoT and no-CoT DC-PMI subtract this
    # same baseline (no baseline_cot variant exists).
    if scores.empty:
        baseline_lookup: dict[tuple[str, str], float] = {}
    else:
        baseline_scores = scores[scores["variant"] == "baseline"]
        baseline_lookup = (
            baseline_scores.drop_duplicates(["inference_family", "candidate_text"])
            .set_index(["inference_family", "candidate_text"])["sequence_logprob"]
            .to_dict()
        )

    pieces: list[pd.DataFrame] = []

    # No-CoT condition.
    full_scores = (
        scores[scores["variant"] == "full"].copy()
        if not scores.empty
        else pd.DataFrame()
    )
    full_gens = (
        gens[gens["variant"] == "full"].copy() if not gens.empty else pd.DataFrame()
    )
    if not full_scores.empty or not full_gens.empty:
        pieces.append(
            _compute_regimes_for_condition(
                full_scores,
                full_gens,
                baseline_lookup,
                n_by_item,
                full_variant="full",
                cot_condition=COT_NO,
            )
        )

    # CoT condition: emit rows only when the runner actually produced
    # full_cot raw outputs. This keeps responses tables backwards-
    # compatible with pre-Phase-2 caches.
    cot_scores = (
        scores[scores["variant"] == "full_cot"].copy()
        if not scores.empty
        else pd.DataFrame()
    )
    cot_gens = (
        gens[gens["variant"] == "full_cot"].copy() if not gens.empty else pd.DataFrame()
    )
    if not cot_scores.empty or not cot_gens.empty:
        pieces.append(
            _compute_regimes_for_condition(
                cot_scores,
                cot_gens,
                baseline_lookup,
                n_by_item,
                full_variant="full_cot",
                cot_condition=COT_YES,
            )
        )

    if not pieces:
        return pd.DataFrame()

    combined = pd.concat(pieces, ignore_index=True)
    combined["model_id"] = model_id
    combined["model_revision"] = model_revision

    stim_cols = [
        "item_id",
        "problem_number",
        "inference_family",
        "validity",
        "n_conclusions",
        "correct_answer_index",
        "is_locking",
        "locked_config_index",
    ]
    combined = combined.merge(stimuli[stim_cols], on="item_id", how="left")

    def _letter(idx: object) -> str | None:
        if pd.isna(idx):
            return None
        return string.ascii_lowercase[int(idx)]

    combined["predicted_letter"] = combined["predicted_index"].apply(_letter)
    combined["correct_bool"] = combined.apply(
        lambda r: None
        if pd.isna(r["predicted_index"])
        else bool(int(r["predicted_index"]) == int(r["correct_answer_index"])),
        axis=1,
    )

    ordered_cols = [
        "item_id",
        "problem_number",
        "inference_family",
        "validity",
        "n_conclusions",
        "correct_answer_index",
        "is_locking",
        "locked_config_index",
        "model_id",
        "model_revision",
        "regime",
        "cot_condition",
        "predicted_index",
        "predicted_letter",
        "correct_bool",
        "finish_reason",
        "gen_text_sha256",
        "logprob_full",
        "logprob_baseline",
        "dcpmi",
    ]
    for col in ordered_cols:
        if col not in combined.columns:
            combined[col] = pd.NA
    # Force the score columns to float64 even when a model populated none of
    # them (e.g. a generate-only backend), so every per-model frame exposes
    # the same dtype. Otherwise an all-NA score column stays ``object`` and
    # concatenating it with a float64 column from a logprob model trips
    # pandas' "empty or all-NA entries" FutureWarning in ``main``.
    score_cols = ["logprob_full", "logprob_baseline", "dcpmi"]
    for col in score_cols:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    return combined[ordered_cols]


def _summary_table(responses: pd.DataFrame) -> pd.DataFrame:
    """Per (model, regime, cot_condition, validity): n_items, n_parsed, accuracy."""
    rows: list[dict] = []
    grouped = responses.groupby(
        ["model_id", "regime", "cot_condition", "validity"],
        sort=False,
        dropna=False,
    )
    for (model_id, regime, cot_condition, validity), sub in grouped:
        n = len(sub)
        n_pred = int(sub["predicted_index"].notna().sum())
        n_correct = int(sum(1 for v in sub["correct_bool"] if v is True))
        acc = n_correct / n_pred if n_pred else float("nan")
        rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "cot_condition": cot_condition,
                "validity": validity,
                "n_items": n,
                "n_predicted": n_pred,
                "n_correct": n_correct,
                "accuracy_over_predicted": acc,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help=(
            "Root directory containing one subdir per model with "
            "scores.jsonl + generations.jsonl (default: results/raw-tok1024/, "
            "the canonical bucket — 2026-07-02 methodology entry). Pass "
            "results/raw to aggregate the 256-token robustness bucket."
        ),
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Path to the Phase 1 stimuli CSV (default: data/processed/stimuli_phase1.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Destination CSV (default: data/processed/"
            "phase1_responses_tok1024.csv, matching the canonical bucket)."
        ),
    )
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli_csv, encoding="utf-8", keep_default_na=False)
    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No model output directories found under {args.results_raw}")
        return

    print(f"Found {len(model_dirs)} model dir(s) under {args.results_raw}:")
    for d in model_dirs:
        try:
            print(f"  {d.relative_to(ROOT)}")
        except ValueError:
            print(f"  {d}")

    assert_unique_model_ids(model_dirs)

    frames = [compute_responses_for_model(d, stimuli) for d in model_dirs]
    responses = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    responses.to_csv(args.output, index=False, encoding="utf-8")

    try:
        out_disp = args.output.relative_to(ROOT)
    except ValueError:
        out_disp = args.output
    print(f"\nWrote {len(responses)} rows to {out_disp}")

    print("\nSummary (accuracy is over items that produced a prediction):")
    summary = _summary_table(responses)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
