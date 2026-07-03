"""
src/13_compute_phase2b_visual_responses.py

Phase 2b aggregator: join the per-model ``exp4_visual/scores.jsonl``
and ``exp4_visual/generations.jsonl`` files into a single long-format
responses CSV with one row per ``(item_id, model_id, regime,
image_condition)``.

Mirrors ``src/03_compute_phase1_responses.py`` but for the multimodal
Exp 4 paradigm. Three regimes per ``(item, image_condition)``:

- ``verbalized_fc``: parsed letter index from the regime-1
  generation against the full visual prompt.
- ``raw_logprob``: argmax of the candidate sequence-logprobs against
  the full visual prompt.
- ``dc_pmi``: argmax of ``logp_full - logp_baseline`` where the
  baseline is the image-stripped, premises-stripped prompt
  (per ``docs/methodology_decisions.md`` 2026-05-30 entry,
  decision (4) — symmetric stripping).

Inputs
------
    results/raw/<model_slug>/exp4_visual/scores.jsonl
    results/raw/<model_slug>/exp4_visual/generations.jsonl
    data/processed/stimuli_phase1.csv

Outputs
-------
    data/processed/exp4_visual_responses.csv

Usage
-----
    python -m src.13_compute_phase2b_visual_responses
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, RESULTS, ROOT
from src.utils import text_fingerprint

DEFAULT_RESULTS_RAW = RESULTS / "raw"
DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"
DEFAULT_OUTPUT = DATA_PROCESSED / "exp4_visual_responses.csv"

REGIME_VERBALIZED = "verbalized_fc"
REGIME_RAW = "raw_logprob"
REGIME_DCPMI = "dc_pmi"

IMAGE_LOCKED = "locked"
IMAGE_NONLOCKED = "nonlocked"


def _read_jsonl(path: Path) -> list[dict]:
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
    Find every ``<model_slug>/exp4_visual/`` directory under ``root``
    that contains a ``scores.jsonl``. Mirrors the Phase-1 discovery
    helper but specifically targets the Phase-2b output layout.
    """
    if not root.exists():
        return []
    return sorted(p.parent for p in root.glob("*/exp4_visual/scores.jsonl"))


def _argmax_predictions(
    scores_df: pd.DataFrame,
    value_col: str,
    n_conclusions: int,
) -> pd.DataFrame:
    """For each (item, image_condition): the candidate_index that
    maximises ``value_col``. Drops items whose score rows are
    incomplete (fewer rows than the option count)."""
    out_rows: list[dict] = []
    grouped = scores_df.groupby(["item_id", "image_condition"], sort=False)
    for (item_id, cond), sub in grouped:
        if len(sub) < n_conclusions:
            continue
        idx = sub[value_col].idxmax()
        winner = sub.loc[idx]
        out_rows.append(
            {
                "item_id": item_id,
                "image_condition": cond,
                "predicted_index": int(winner["candidate_index"]),
                "predicted_score": float(winner[value_col]),
            }
        )
    return pd.DataFrame(out_rows)


def compute_responses_for_model(
    model_dir: Path,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate one model's Phase-2b raw outputs into long-form rows."""
    score_rows = _read_jsonl(model_dir / "scores.jsonl")
    gen_rows = _read_jsonl(model_dir / "generations.jsonl")
    if not score_rows and not gen_rows:
        return pd.DataFrame()

    scores = pd.DataFrame(score_rows)
    gens = pd.DataFrame(gen_rows)

    model_id = (
        scores["model_id"].iloc[0] if not scores.empty else gens["model_id"].iloc[0]
    )
    model_revision = (
        scores["model_revision"].iloc[0]
        if not scores.empty
        else gens["model_revision"].iloc[0]
    )

    # Baseline lookup: image-stripped + premise-stripped prompt scored
    # once per candidate string (shared across items + conditions).
    if scores.empty:
        baseline_lookup: dict[str, float] = {}
    else:
        baseline = (
            scores[scores["variant"] == "baseline"]
            .drop_duplicates("candidate_text")
            .set_index("candidate_text")["sequence_logprob"]
            .to_dict()
        )
        baseline_lookup = baseline

    n_by_item = dict(zip(stimuli["item_id"], stimuli["n_conclusions"]))

    pieces: list[pd.DataFrame] = []

    # --- Regime 2 + 3: full-prompt-with-image scoring rows ---
    full_scores = (
        scores[scores["variant"] == "full"].copy()
        if not scores.empty
        else pd.DataFrame()
    )
    if not full_scores.empty:
        # raw logprob
        for cond in (IMAGE_LOCKED, IMAGE_NONLOCKED):
            sub = full_scores[full_scores["image_condition"] == cond]
            if sub.empty:
                continue
            n_conc = max(n_by_item.get(i, 5) for i in sub["item_id"].unique())
            preds = _argmax_predictions(sub, "sequence_logprob", n_conc)
            if preds.empty:
                continue
            preds["regime"] = REGIME_RAW
            pieces.append(preds)

        # DC-PMI: subtract baseline by candidate_text, then argmax
        dcpmi = full_scores.copy()
        dcpmi["baseline_logprob"] = dcpmi["candidate_text"].map(baseline_lookup)
        dcpmi = dcpmi.dropna(subset=["baseline_logprob"])
        if not dcpmi.empty:
            dcpmi["dc_pmi_score"] = (
                dcpmi["sequence_logprob"] - dcpmi["baseline_logprob"]
            )
            for cond in (IMAGE_LOCKED, IMAGE_NONLOCKED):
                sub = dcpmi[dcpmi["image_condition"] == cond]
                if sub.empty:
                    continue
                n_conc = max(n_by_item.get(i, 5) for i in sub["item_id"].unique())
                preds = _argmax_predictions(sub, "dc_pmi_score", n_conc)
                if preds.empty:
                    continue
                preds["regime"] = REGIME_DCPMI
                pieces.append(preds)

    # --- Regime 1: verbalized FC from the generations file ---
    if not gens.empty:
        vfc = gens[
            ["item_id", "image_condition", "parsed_index", "generated_text"]
        ].copy()
        # Fingerprint ties a human parse-audit verdict to the EXACT generation
        # it was made on, so 13c applies a verdict only when it still matches
        # (mirrors src/03's 2026-06-12 fingerprint amendment; the vision
        # pairing axis is image_condition rather than cot_condition/variant).
        vfc["gen_text_sha256"] = vfc["generated_text"].fillna("").map(text_fingerprint)
        vfc = vfc.drop(columns=["generated_text"])
        # Keep only one row per (item, condition); rename for the schema.
        vfc = vfc.drop_duplicates(["item_id", "image_condition"])
        vfc = vfc.rename(columns={"parsed_index": "predicted_index"})
        vfc["predicted_score"] = float("nan")
        vfc["regime"] = REGIME_VERBALIZED
        pieces.append(vfc)

    if not pieces:
        return pd.DataFrame()

    combined = pd.concat(pieces, ignore_index=True)
    combined["model_id"] = model_id
    combined["model_revision"] = model_revision

    # Join stimulus-level context (validity, is_locking, paper_number,
    # locked_config_index, correct_answer_index).
    stim_cols = [
        "item_id",
        "problem_number",
        "validity",
        "is_locking",
        "paper_number",
        "locked_config_index",
        "n_conclusions",
        "correct_answer_index",
        "inference_family",
    ]
    out = combined.merge(stimuli[stim_cols], on="item_id", how="left")

    # correct_bool: NaN-safe so parser-failures don't get coerced to False
    def _is_correct(row: pd.Series) -> bool | None:
        if pd.isna(row["predicted_index"]):
            return None
        return int(row["predicted_index"]) == int(row["correct_answer_index"])

    out["correct_bool"] = out.apply(_is_correct, axis=1)
    return out


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help="Root containing <model_slug>/exp4_visual/ subdirs.",
    )
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Path to data/processed/stimuli_phase1.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV.",
    )
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli_csv, encoding="utf-8", keep_default_na=False)
    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No Phase-2b vision output dirs found under {args.results_raw}")
        return

    print(f"Found {len(model_dirs)} Phase-2b model dir(s):")
    for d in model_dirs:
        print(f"  {_display(d)}")

    frames = [compute_responses_for_model(d, stimuli) for d in model_dirs]
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if out.empty:
        print("No responses produced.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8")
    print(f"\nWrote {len(out)} rows to {_display(args.output)}")

    # Quick accuracy summary
    print(
        "\nPer (model, regime, image_condition, validity): n / n_predicted / accuracy"
    )
    grouped = out.groupby(
        ["model_id", "regime", "image_condition", "validity"],
        sort=False,
    )
    for (mid, regime, cond, validity), sub in grouped:
        n_total = len(sub)
        n_pred = sub["predicted_index"].notna().sum()
        n_correct = (sub["correct_bool"] == True).sum()  # noqa: E712
        acc = n_correct / n_pred if n_pred > 0 else float("nan")
        print(
            f"  {mid:60s} {regime:14s} {cond:10s} {validity:8s} "
            f"n={n_total:2d} pred={n_pred:2d} acc={acc:.3f}"
        )


if __name__ == "__main__":
    main()
