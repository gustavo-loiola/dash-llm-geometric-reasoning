"""
src/01_build_stimuli_phase1.py

Build the canonical Phase 1 stimuli table from the Hamami & Amalric (2024)
canonical JSON drop in ``data/raw/``.

Usage
-----
    python -m src.01_build_stimuli_phase1

Inputs
------
    data/raw/hamami_amalric_2024/list_of_inferences.json

Outputs
-------
    data/processed/stimuli_phase1.csv
        70 rows: 60 invalid + 10 valid inferences from Experiment 1, with
        problem_number (PPCC_N), inference_family, and (where applicable)
        paper_number columns. See docs/data_sources.md for provenance.
"""

from __future__ import annotations

from src.config import DATA_PROCESSED, DATA_RAW, ROOT
from src.stimuli.load_canonical import items_to_dataframe, load_items

CANONICAL_JSON = DATA_RAW / "hamami_amalric_2024" / "list_of_inferences.json"
OUTPUT_CSV = DATA_PROCESSED / "stimuli_phase1.csv"


def main() -> None:
    items = load_items(CANONICAL_JSON)

    n_invalid = sum(1 for it in items if it.validity == "invalid")
    n_valid = sum(1 for it in items if it.validity == "valid")
    # Union of Exp 1 (60 inv + 10 val) ∪ Exp 2 (18 inv + 18 val, 8 valid
    # are Exp-2-only) ∪ Exp 4 (subset). Net: 60 unique invalid, 18 unique
    # valid. See docs/methodology_decisions.md (2026-05-29 entry).
    assert n_invalid == 60, f"expected 60 invalid items, got {n_invalid}"
    assert n_valid == 18, f"expected 18 valid items, got {n_valid}"

    n_in_exp2 = sum(1 for it in items if it.in_exp2)
    n_in_exp4 = sum(1 for it in items if it.in_exp4)
    assert n_in_exp2 == 36, f"expected 36 items in Exp 2, got {n_in_exp2}"
    assert n_in_exp4 == 16, f"expected 16 items in Exp 4, got {n_in_exp4}"

    df = items_to_dataframe(items)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {OUTPUT_CSV.relative_to(ROOT)}")
    print(
        f"  by experiment: Exp1={sum(1 for it in items if it.in_exp1)}, "
        f"Exp2={n_in_exp2}, Exp4={n_in_exp4}"
    )


if __name__ == "__main__":
    main()
