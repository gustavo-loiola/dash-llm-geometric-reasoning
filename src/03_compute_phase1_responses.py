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
    python -m src.03_compute_phase1_responses

Inputs
------
    data/processed/stimuli_phase1.csv
    results/raw/**/scores.jsonl
    results/raw/**/generations.jsonl

Outputs
-------
    data/processed/phase1_responses.csv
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
import json
import string
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESULTS, ROOT

DEFAULT_OUTPUT = DATA_PROCESSED / "phase1_responses.csv"
DEFAULT_RESULTS_RAW = RESULTS / "raw"
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"

REGIME_VERBALIZED = "verbalized_fc"
REGIME_RAW = "raw_logprob"
REGIME_DCPMI = "dc_pmi"

COT_NO = "no_cot"
COT_YES = "cot"


def _read_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file as a list of dicts; empty list if absent."""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def discover_model_dirs(root: Path) -> list[Path]:
    """
    Find every **direct** subdir of ``root`` that contains a Phase-1
    ``scores.jsonl``.

    Restricted to one level deep on purpose: Phase 2b (visual Exp 4)
    writes its own ``scores.jsonl`` under
    ``<model_slug>/exp4_visual/`` with a different column set
    (``prompt_blocks`` / ``image_*`` / no ``inference_family``).
    A recursive scan would mix the two and crash the Phase-1
    aggregator. Phase-2b outputs are consumed by a separate Phase-2b
    aggregator (TBD) so the contract stays clean.
    """
    if not root.exists():
        return []
    return sorted(p.parent for p in root.glob("*/scores.jsonl"))


def _max_new_tokens_of(row: pd.Series) -> int:
    """Pull ``max_new_tokens`` out of the ``sampling_params`` payload.
    Defaults to 0 so a row without the field always loses to a row that has it."""
    sp = row.get("sampling_params")
    if not isinstance(sp, dict):
        return 0
    return int(sp.get("max_new_tokens", 0) or 0)


def _dedupe_generations(gens: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per ``(item_id, variant)`` — the one with the largest
    ``max_new_tokens``; tie-broken by latest ``timestamp_utc``.

    Rationale: when ``--max-new-tokens`` was bumped between runs (256 →
    512 → 1024), the cache stores all variants as separate rows on
    purpose. The aggregator picks the most informative one.
    """
    if gens.empty:
        return gens
    gens = gens.copy()
    gens["_mnt"] = gens.apply(_max_new_tokens_of, axis=1)
    gens = gens.sort_values(
        ["item_id", "variant", "_mnt", "timestamp_utc"],
        ascending=[True, True, False, False],
    )
    gens = gens.drop_duplicates(["item_id", "variant"], keep="first")
    return gens.drop(columns=["_mnt"]).reset_index(drop=True)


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
        regime1 = gens[["item_id", "parsed_index", "finish_reason"]].copy()
        regime1 = regime1.rename(columns={"parsed_index": "predicted_index"})
        regime1["regime"] = REGIME_VERBALIZED
    else:
        regime1 = pd.DataFrame(
            columns=["item_id", "predicted_index", "regime", "finish_reason"]
        )

    out = pd.concat([regime1, regime2, regime3], ignore_index=True)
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
    score_rows = _read_jsonl(model_dir / "scores.jsonl")
    gen_rows = _read_jsonl(model_dir / "generations.jsonl")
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

    # ---- Deduplicate cache-coexisting rows ----
    # The runner's cache key includes ``max_new_tokens`` for generations
    # and is per-(prompt, completion) for scores. If a model was re-run
    # at a different ``--max-new-tokens`` budget (e.g. 256 then 512),
    # both rows survive in the JSONL — by design, so the smaller budget
    # is recoverable. But the aggregator must pick one. Policy: prefer
    # the row with the **larger ``max_new_tokens``** (more headroom →
    # more likely to reach a commitment); ties broken by latest
    # ``timestamp_utc``.
    gens = _dedupe_generations(gens)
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
        "logprob_full",
        "logprob_baseline",
        "dcpmi",
    ]
    for col in ordered_cols:
        if col not in combined.columns:
            combined[col] = pd.NA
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
            "scores.jsonl + generations.jsonl (default: results/raw/). "
            "Pass results/raw/_smoketest to aggregate the smoke-test cache."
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
        help="Destination CSV (default: data/processed/phase1_responses.csv).",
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
