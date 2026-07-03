"""
03c_apply_human_labels.py

Overlay human parse-audit verdicts onto the Phase-1 responses table and report
parser quality. Pre-registered in docs/methodology_decisions.md (2026-06-09).

Only the ``verbalized_fc`` regime is affected (the logprob regimes have no
parse step). Every row gets an ``answer_source`` provenance value:
``parser`` (untouched), ``human_confirmed`` (reviewer agreed with the parser),
or ``human_corrected`` (reviewer overrode it). The parser-only
``phase1_responses.csv`` remains the reproducible baseline; this writes an
explicit overlay so corrections are auditable and reversible.

A verdict is applied only when its ``gen_text_sha256`` fingerprint matches the
generation backing the current responses row; stale or unverifiable verdicts
are skipped and reported by reason (2026-06-12 fingerprint amendment in
docs/methodology_decisions.md). Parser quality (table08) is computed on
verified labels only.

Run AFTER ``03_compute_phase1_responses.py`` (it reads that script's output and
the dashboard-written labels). Re-run it whenever either input changes.

Usage
-----
    python -m src.03c_apply_human_labels

Inputs
------
    data/processed/phase1_responses.csv          (parser-only baseline)
    results/parse_audit/parse_audit_labels.csv   (dashboard verdicts)

Outputs
-------
    data/processed/phase1_responses_labeled.csv  (+ answer_source column)
    results/tables/table08_parser_quality.csv    (per-model precision + CI)
"""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import PARSE_AUDIT_LABELS, RESPONSES, RESPONSES_LABELED, TABLES

REGIME_VERBALIZED = "verbalized_fc"
VARIANT_OF_COT = {"no_cot": "full", "cot": "full_cot"}
COT_OF_VARIANT = {v: k for k, v in VARIANT_OF_COT.items()}
TABLE08 = TABLES / "table08_parser_quality.csv"


def _clean_answer(value: object) -> str:
    """Normalise a stored ``human_answer``; '' for missing / 'none'."""
    s = "" if value is None else str(value).strip().lower()
    return "" if s in ("", "nan", "none") else s


def _letter_to_index(letter: str, n_conclusions: object) -> int:
    idx = ord(letter[0].lower()) - ord("a")
    n = int(n_conclusions) if pd.notna(n_conclusions) else 5
    if not 0 <= idx < n:
        raise ValueError(f"human_answer '{letter}' out of range for n_conclusions={n}")
    return idx


def partition_labels(
    responses: pd.DataFrame,
    labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split labels into fingerprint-verified vs skipped (with a reason).

    A verdict is applied only when its stored ``gen_text_sha256`` matches
    the fingerprint of the generation backing the current responses row —
    a verdict given on one generation must never silently apply to a
    *different* generation produced by a later re-run. Pre-registered in
    ``docs/methodology_decisions.md`` (2026-06-12 fingerprint amendment).

    Parameters
    ----------
    responses : pd.DataFrame
        The parser-only responses table (needs the ``gen_text_sha256``
        column on its ``verbalized_fc`` rows; produced by step 03).
    labels : pd.DataFrame
        The dashboard verdicts.

    Returns
    -------
    (verified, skipped) : tuple of pd.DataFrame
        ``verified`` — label rows safe to apply. ``skipped`` — the rest,
        with a ``skip_reason`` column:
        ``no_matching_row`` (key absent from the responses table),
        ``label_fingerprint_missing`` (verdict predates the fingerprint
        scheme), ``row_fingerprint_missing`` (responses table predates
        it), or ``fingerprint_mismatch`` (the generation changed since
        the verdict — the stale-label case this guard exists for).
    """
    if labels.empty:
        return labels.copy(), labels.iloc[0:0].assign(skip_reason=[])

    verb = responses[responses["regime"] == REGIME_VERBALIZED]
    row_sha: dict[tuple, str] = {}
    for r in verb.itertuples():
        variant = VARIANT_OF_COT.get(r.cot_condition)
        sha = getattr(r, "gen_text_sha256", None)
        row_sha[(r.model_id, r.item_id, variant)] = "" if pd.isna(sha) else str(sha)

    reasons: list[str | None] = []
    for r in labels.itertuples():
        key = (r.model_id, r.item_id, getattr(r, "variant", None))
        label_sha = getattr(r, "gen_text_sha256", None)
        label_sha = "" if pd.isna(label_sha) else str(label_sha)
        if key not in row_sha:
            reasons.append("no_matching_row")
        elif not label_sha:
            reasons.append("label_fingerprint_missing")
        elif not row_sha[key]:
            reasons.append("row_fingerprint_missing")
        elif label_sha != row_sha[key]:
            reasons.append("fingerprint_mismatch")
        else:
            reasons.append(None)

    keep_mask = pd.Series([reason is None for reason in reasons], index=labels.index)
    skipped = labels[~keep_mask].copy()
    skipped["skip_reason"] = [reason for reason in reasons if reason is not None]
    return labels[keep_mask].copy(), skipped


def _label_map(labels: pd.DataFrame) -> dict[tuple, tuple[str, str]]:
    """(model_id, item_id, variant) -> (label, cleaned human_answer)."""
    if labels.empty:
        return {}
    return {
        (r.model_id, r.item_id, r.variant): (
            str(r.label),
            _clean_answer(r.human_answer),
        )
        for r in labels.itertuples()
        if pd.notna(getattr(r, "label", None))
    }


def _override_for_row(row: pd.Series, label_map: dict) -> tuple[object, str]:
    """Return (final predicted_index, answer_source) for one response row."""
    if row["regime"] != REGIME_VERBALIZED:
        return row["predicted_index"], "parser"
    entry = label_map.get(
        (row["model_id"], row["item_id"], VARIANT_OF_COT.get(row["cot_condition"]))
    )
    if entry is None:
        return row["predicted_index"], "parser"
    label, answer = entry
    if label == "correct":
        return row["predicted_index"], "human_confirmed"
    if label == "wrong":
        if not answer:
            return pd.NA, "human_corrected"
        return _letter_to_index(answer, row["n_conclusions"]), "human_corrected"
    return row["predicted_index"], "parser"  # unknown verdict: leave as parser


def apply_labels(responses: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Apply the override policy and recompute predicted_letter / correct_bool."""
    label_map = _label_map(labels)
    out = responses.copy()
    overrides = out.apply(lambda r: _override_for_row(r, label_map), axis=1)
    out["predicted_index"] = [idx for idx, _ in overrides]
    out["answer_source"] = [src for _, src in overrides]

    out["predicted_letter"] = out["predicted_index"].apply(
        lambda i: None if pd.isna(i) else string.ascii_lowercase[int(i)]
    )
    out["correct_bool"] = out.apply(
        lambda r: None
        if pd.isna(r["predicted_index"])
        else bool(int(r["predicted_index"]) == int(r["correct_answer_index"])),
        axis=1,
    )
    return out


def build_parser_quality(responses: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """
    Per-model parser precision on labeled successes (Clopper-Pearson 95% CI),
    plus failure-census recall context. Adds a pooled row.
    """
    verb = responses[responses["regime"] == REGIME_VERBALIZED]
    orig_outcome = {
        (r.model_id, r.item_id, r.cot_condition): pd.notna(r.predicted_index)
        for r in verb.itertuples()
    }
    records = []
    for r in labels.itertuples():
        cot = COT_OF_VARIANT.get(getattr(r, "variant", None))
        was_success = orig_outcome.get((r.model_id, r.item_id, cot))
        if was_success is None or pd.isna(getattr(r, "label", None)):
            continue
        records.append(
            {
                "model_id": r.model_id,
                "was_success": bool(was_success),
                "label": str(r.label),
                "has_letter": bool(_clean_answer(r.human_answer)),
            }
        )
    labeled = pd.DataFrame(records)
    if labeled.empty:
        return pd.DataFrame()

    rows = [_quality_row(m, sub) for m, sub in labeled.groupby("model_id")]
    rows.append(_quality_row("ALL (pooled)", labeled))
    return pd.DataFrame(rows)


def _quality_row(model_id: str, sub: pd.DataFrame) -> dict:
    successes = sub[sub["was_success"]]
    failures = sub[~sub["was_success"]]
    n_succ = len(successes)
    n_correct = int((successes["label"] == "correct").sum())
    if n_succ:
        precision = n_correct / n_succ
        ci_lower, ci_upper = proportion_confint(
            count=n_correct, nobs=n_succ, alpha=0.05, method="beta"
        )
    else:
        precision = ci_lower = ci_upper = float("nan")
    n_missed = int(((failures["label"] == "wrong") & failures["has_letter"]).sum())
    return {
        "model_id": model_id,
        "n_success_labeled": n_succ,
        "n_correct": n_correct,
        "precision": precision,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "realized_margin": (ci_upper - ci_lower) / 2.0 if n_succ else float("nan"),
        "n_failure_labeled": len(failures),
        "n_missed_answer": n_missed,
        "n_true_nonanswer": len(failures) - n_missed,
    }


def _load_labels(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            columns=["model_id", "item_id", "variant", "label", "human_answer"]
        )
    return pd.read_csv(path, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=str, default=str(RESPONSES))
    parser.add_argument("--labels", type=str, default=str(PARSE_AUDIT_LABELS))
    parser.add_argument("--output", type=str, default=str(RESPONSES_LABELED))
    args = parser.parse_args()

    responses = pd.read_csv(args.responses, encoding="utf-8")
    labels = _load_labels(Path(args.labels))

    verified, skipped = partition_labels(responses, labels)
    if not skipped.empty:
        print(
            f"SKIPPED {len(skipped)} label(s) — NOT applied "
            "(fingerprint rule, docs/methodology_decisions.md 2026-06-12):"
        )
        report = (
            skipped.groupby(["skip_reason", "model_id"])
            .size()
            .rename("n")
            .reset_index()
        )
        print(report.to_string(index=False))
        print("These verdicts stay in the labels CSV; re-review the items in the")
        print("dashboard against the current generations to refresh them.")

    labeled = apply_labels(responses, verified)
    RESPONSES_LABELED.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(args.output, index=False, encoding="utf-8")

    counts = labeled["answer_source"].value_counts().to_dict()
    print(f"Applied labels: {counts}")
    print(f"Wrote {args.output}")

    quality = build_parser_quality(responses, verified)
    if quality.empty:
        print("No labeled verbalized-FC rows yet; skipped table08_parser_quality.csv.")
        return
    TABLE08.parent.mkdir(parents=True, exist_ok=True)
    quality.to_csv(TABLE08, index=False, encoding="utf-8")
    print(f"Wrote {TABLE08}")
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
