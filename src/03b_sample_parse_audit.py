"""
03b_sample_parse_audit.py

Build the human-labeling worklist for parse auditing, with statistically
justified per-model coverage (pre-registered in docs/methodology_decisions.md,
2026-06-09).

Per model, the verbalized-FC responses split into:
  * failures (predicted_index null)  -> CENSUS: every failure is labeled.
  * successes (parser committed)     -> a SEEDED RANDOM SAMPLE sized to
    estimate parser precision to a +/-`margin` margin at `confidence`
    (default +/-5pp @ 95%), with a finite-population correction; if the
    required n reaches N the model's successes are censused.

Sampling is deterministic: each model draws from its own seed derived from
RANDOM_SEED and the model id, so a model's sample does not change when another
model's data changes.

Usage
-----
    python -m src.03b_sample_parse_audit
    python -m src.03b_sample_parse_audit --assumed-precision 0.95 --margin 0.05

Inputs
------
    data/processed/phase1_responses.csv   (parser-only baseline)

Outputs
-------
    data/processed/parse_audit_worklist.csv
        One row per (model_id, item_id, variant, cot_condition) to label, with
        parse_outcome in {success, failure}, worklist_reason in
        {failure_census, precision_sample}, and the gen_text_sha256
        fingerprint of the backing generation (so previously saved verdicts
        only count when the generation is unchanged). Also prints a
        per-model summary.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import PARSE_AUDIT_WORKLIST, RANDOM_SEED, RESPONSES

REGIME_VERBALIZED = "verbalized_fc"
VARIANT_OF_COT = {"no_cot": "full", "cot": "full_cot"}

WORKLIST_COLUMNS = [
    "model_id",
    "item_id",
    "variant",
    "cot_condition",
    "inference_family",
    "validity",
    "predicted_letter",
    "finish_reason",
    # Fingerprint of the generation the row was sampled from: lets the
    # dashboard treat a saved verdict as valid only for the generation it
    # was recorded against (same rule as 03c_apply_human_labels).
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

    Parameters
    ----------
    n_success : int
        Population of parsed successes for the model (N).
    assumed_precision : float
        Prior precision p used for sizing (conservative default 0.5).
    margin : float
        Target half-width E (e.g. 0.05).
    z : float
        Normal quantile for the confidence level.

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
    ordered = successes.sort_values(["item_id", "variant"]).reset_index(drop=True)
    if n >= len(ordered):
        return ordered
    picks = rng.permutation(len(ordered))[:n]
    return ordered.iloc[sorted(picks.tolist())].reset_index(drop=True)


def build_worklist(
    responses: pd.DataFrame,
    *,
    assumed_precision: float,
    margin: float,
    confidence: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the worklist and a per-model summary.

    Returns
    -------
    (worklist, summary) : tuple of DataFrame
        ``worklist`` has WORKLIST_COLUMNS; ``summary`` has per-model
        N_success, n_sampled, N_failure.
    """
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    verb = responses[responses["regime"] == REGIME_VERBALIZED].copy()
    verb["variant"] = verb["cot_condition"].map(VARIANT_OF_COT)
    verb = verb[verb["variant"].notna()]

    work_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for model_id in sorted(verb["model_id"].dropna().unique()):
        sub = verb[verb["model_id"] == model_id]
        successes = sub[sub["predicted_index"].notna()]
        failures = sub[sub["predicted_index"].isna()]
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
        worklist = worklist[WORKLIST_COLUMNS].sort_values(
            ["model_id", "worklist_reason", "item_id", "variant"]
        ).reset_index(drop=True)
    else:
        worklist = pd.DataFrame(columns=WORKLIST_COLUMNS)
    return worklist, pd.DataFrame(summary_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default=str(RESPONSES))
    parser.add_argument("--output", type=str, default=str(PARSE_AUDIT_WORKLIST))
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
    responses = pd.read_csv(args.input, encoding="utf-8")
    worklist, summary = build_worklist(
        responses,
        assumed_precision=args.assumed_precision,
        margin=args.margin,
        confidence=args.confidence,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    worklist.to_csv(out_path, index=False, encoding="utf-8")

    print(
        f"Worklist: {len(worklist)} item(s) to label "
        f"(assumed_p={args.assumed_precision}, margin={args.margin}, "
        f"confidence={args.confidence}, seed={args.seed})"
    )
    if not summary.empty:
        summary = summary.assign(
            to_label=summary["n_sampled"] + summary["N_failure"]
        )
        print(summary.to_string(index=False))
        print(f"Total to label: {int(summary['to_label'].sum())}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
