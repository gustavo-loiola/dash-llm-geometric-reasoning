"""
13b_sample_parse_audit_visual.py

Build the human-labeling worklist for the Phase-2b (Exp 4) **vision**
verbalized-FC generations. The vision analog of
``03b_sample_parse_audit.py`` (pre-registered in
docs/methodology_decisions.md, 2026-06-22 vision-labeling entry); the
*only* schema difference is that the pairing axis is
``image_condition ∈ {locked, nonlocked}`` rather than the text
``cot_condition``/``variant``.

Per model, the vision verbalized-FC generations split into:
  * failures (``parsed_index`` null)  -> CENSUS: every failure is labeled.
  * successes (parser committed)      -> a SEEDED RANDOM SAMPLE sized to
    estimate parser precision to +/-``margin`` at ``confidence`` (default
    +/-5pp @ 95%) with a finite-population correction; if the required n
    reaches N the model's successes are censused.

Sampling is deterministic: each model draws from its own seed derived from
RANDOM_SEED and the model id, so a model's sample does not change when another
model's data changes. The sizing formula and per-model seeding are identical to
``03b`` (reimplemented here rather than cross-imported: ``03b``'s module name
starts with a digit and is not importable, and the worklist key differs).

Usage
-----
    python -m src.13b_sample_parse_audit_visual
    python -m src.13b_sample_parse_audit_visual --assumed-precision 0.95 --margin 0.05

Inputs
------
    results/raw/<model_slug>/exp4_visual/generations.jsonl   (regime-1 outputs)

Outputs
-------
    data/processed/parse_audit_worklist_visual.csv
        One row per (model_id, item_id, image_condition) to label, with
        parse_outcome in {success, failure} and worklist_reason in
        {failure_census, precision_sample}. Carries gen_text_sha256 so the
        dashboard can stamp each verdict with the generation it was made on.
        Also prints a per-model summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import RANDOM_SEED, RESULTS, VISUAL_PARSE_AUDIT_WORKLIST
from src.utils import text_fingerprint

DEFAULT_RESULTS_RAW = RESULTS / "raw"

WORKLIST_COLUMNS = [
    "model_id",
    "item_id",
    "image_condition",
    "validity",
    "is_locking",
    "parsed_letter",
    "finish_reason",
    "gen_text_sha256",
    "parse_outcome",
    "worklist_reason",
]


def required_sample_size(
    n_success: int, assumed_precision: float, margin: float, z: float
) -> int:
    """
    Sample size to estimate a proportion to +/-``margin`` at the z-level,
    with a finite-population correction; capped at the population size.

    Identical to ``03b_sample_parse_audit.required_sample_size`` (see that
    module for the parameter rationale).

    Returns
    -------
    int
        ``min(N, ceil(n0 * N / (n0 + N - 1)))``; 0 if ``N == 0``.
    """
    assert 0.0 < assumed_precision < 1.0, "assumed_precision must be in (0, 1)"
    assert 0.0 < margin < 1.0, "margin must be in (0, 1)"
    if n_success <= 0:
        return 0
    n0 = z * z * assumed_precision * (1.0 - assumed_precision) / (margin * margin)
    n = math.ceil(n0 * n_success / (n0 + n_success - 1.0))
    return int(min(n, n_success))


def _model_rng(model_id: str, seed: int) -> np.random.Generator:
    """Per-model RNG: independent across models, reproducible across runs."""
    digest = hashlib.sha256(model_id.encode("utf-8")).digest()[:8]
    model_hash = int.from_bytes(digest, "big")
    return np.random.default_rng([seed, model_hash])


def _sample_success_rows(
    successes: pd.DataFrame, n: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw ``n`` rows from ``successes`` after a canonical sort (determinism)."""
    ordered = successes.sort_values(["item_id", "image_condition"]).reset_index(
        drop=True
    )
    if n >= len(ordered):
        return ordered
    picks = rng.permutation(len(ordered))[:n]
    return ordered.iloc[sorted(picks.tolist())].reset_index(drop=True)


def load_visual_generations(results_raw: Path) -> pd.DataFrame:
    """
    Read every ``<model_slug>/exp4_visual/generations.jsonl`` under
    ``results_raw`` into a long DataFrame of regime-1 (verbalized-FC) rows,
    one per (model_id, item_id, image_condition).

    Adds a ``gen_text_sha256`` fingerprint of ``generated_text`` so worklist
    rows can be tied to the exact generation (see ``src.utils.text_fingerprint``).
    Returns an empty DataFrame when ``results_raw`` has no vision outputs.
    """
    if not results_raw.exists():
        return pd.DataFrame()
    rows: list[dict] = []
    for gen_path in sorted(results_raw.glob("*/exp4_visual/generations.jsonl")):
        with gen_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append(
                    {
                        "model_id": rec.get("model_id"),
                        "item_id": rec.get("item_id"),
                        "image_condition": rec.get("image_condition"),
                        "validity": rec.get("validity"),
                        "is_locking": rec.get("is_locking"),
                        "parsed_index": rec.get("parsed_index"),
                        "parsed_letter": rec.get("parsed_letter"),
                        "finish_reason": rec.get("finish_reason"),
                        "gen_text_sha256": text_fingerprint(
                            rec.get("generated_text") or ""
                        ),
                    }
                )
    if not rows:
        return pd.DataFrame()
    gens = pd.DataFrame(rows)
    # One generation per (model, item, condition) by the runner's construction;
    # guard against accidental duplicate appends (keep the last write).
    return gens.drop_duplicates(
        ["model_id", "item_id", "image_condition"], keep="last"
    ).reset_index(drop=True)


def build_worklist(
    generations: pd.DataFrame,
    *,
    assumed_precision: float,
    margin: float,
    confidence: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the vision worklist and a per-model summary.

    Parameters
    ----------
    generations : pd.DataFrame
        Regime-1 vision generations (one row per model/item/condition);
        needs at least ``model_id``, ``item_id``, ``image_condition`` and
        ``parsed_index``.

    Returns
    -------
    (worklist, summary) : tuple of DataFrame
        ``worklist`` has WORKLIST_COLUMNS; ``summary`` has per-model
        N_success, n_sampled, N_failure.
    """
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    if generations.empty:
        return pd.DataFrame(columns=WORKLIST_COLUMNS), pd.DataFrame()

    work_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for model_id in sorted(generations["model_id"].dropna().unique()):
        sub = generations[generations["model_id"] == model_id]
        successes = sub[sub["parsed_index"].notna()]
        failures = sub[sub["parsed_index"].isna()]
        n_sampled = required_sample_size(len(successes), assumed_precision, margin, z)
        sampled = _sample_success_rows(successes, n_sampled, _model_rng(model_id, seed))

        sampled = sampled.assign(
            parse_outcome="success", worklist_reason="precision_sample"
        )
        failed = failures.assign(
            parse_outcome="failure", worklist_reason="failure_census"
        )
        work_parts.extend([sampled, failed])
        summary_rows.append(
            {
                "model_id": model_id,
                "N_success": int(len(successes)),
                "n_sampled": int(len(sampled)),
                "N_failure": int(len(failures)),
            }
        )

    if work_parts:
        worklist = pd.concat(work_parts, ignore_index=True)
        for col in WORKLIST_COLUMNS:
            if col not in worklist.columns:
                worklist[col] = pd.NA
        worklist = (
            worklist[WORKLIST_COLUMNS]
            .sort_values(
                ["model_id", "worklist_reason", "item_id", "image_condition"]
            )
            .reset_index(drop=True)
        )
    else:
        worklist = pd.DataFrame(columns=WORKLIST_COLUMNS)
    return worklist, pd.DataFrame(summary_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-raw", type=Path, default=DEFAULT_RESULTS_RAW)
    parser.add_argument(
        "--output", type=str, default=str(VISUAL_PARSE_AUDIT_WORKLIST)
    )
    parser.add_argument(
        "--assumed-precision", type=float, default=0.5,
        help="Prior precision p for sizing (0.5 = conservative; 0.95 ~ halves n).",
    )
    parser.add_argument("--margin", type=float, default=0.05, help="Half-width E.")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generations = load_visual_generations(args.results_raw)
    if generations.empty:
        print(f"No Phase-2b vision generations found under {args.results_raw}")
        return
    worklist, summary = build_worklist(
        generations,
        assumed_precision=args.assumed_precision,
        margin=args.margin,
        confidence=args.confidence,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    worklist.to_csv(out_path, index=False, encoding="utf-8")

    print(
        f"Vision worklist: {len(worklist)} generation(s) to label "
        f"(assumed_p={args.assumed_precision}, margin={args.margin}, "
        f"confidence={args.confidence}, seed={args.seed})"
    )
    if not summary.empty:
        summary = summary.assign(to_label=summary["n_sampled"] + summary["N_failure"])
        print(summary.to_string(index=False))
        print(f"Total to label: {int(summary['to_label'].sum())}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
