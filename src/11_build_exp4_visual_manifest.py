"""
src/11_build_exp4_visual_manifest.py

Build the **Phase 2b multimodal-pivot manifest** for Experiment 4.

This is the data-layer foundation for the multimodal Exp 4 workstream
the user proposed on 2026-05-29: pair each Exp 4 PPCC item with its
two diagram-condition images (locked vs non-locked) so a future
vision-capable adapter can be fed the same trials humans saw.

The script does **not** load any model. It produces a manifest CSV
that a follow-up runner (TBD; depends on vision-model choice — Qwen2.5-VL,
LLaVA, etc.) will consume.

Usage
-----
    python -m src.11_build_exp4_visual_manifest

Inputs
------
    data/processed/stimuli_phase1.csv
    experiments/Hamami and Amalric 2024 - Open Mind/Experiment 4 .../img_locked/
    experiments/Hamami and Amalric 2024 - Open Mind/Experiment 4 .../img_nonlocked/

Outputs
-------
    data/processed/exp4_visual_manifest.csv
        One row per (item_id, problem_number, paper_number, validity,
        is_locking, locked_image_path, nonlocked_image_path).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DATA_PROCESSED, ROOT
from src.stimuli.exp4_visual import (
    DEFAULT_LOCKED_DIR,
    DEFAULT_NONLOCKED_DIR,
    DEFAULT_STIMULI_CSV,
    build_manifest,
    manifest_to_dataframe,
)

DEFAULT_OUTPUT = DATA_PROCESSED / "exp4_visual_manifest.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stimuli-csv",
        type=Path,
        default=DEFAULT_STIMULI_CSV,
        help="Path to data/processed/stimuli_phase1.csv.",
    )
    parser.add_argument(
        "--locked-dir",
        type=Path,
        default=DEFAULT_LOCKED_DIR,
        help="Directory containing the locked-condition diagram SVGs.",
    )
    parser.add_argument(
        "--nonlocked-dir",
        type=Path,
        default=DEFAULT_NONLOCKED_DIR,
        help="Directory containing the non-locked-condition diagram SVGs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV.",
    )
    args = parser.parse_args()

    items = build_manifest(
        stimuli_csv=args.stimuli_csv,
        locked_dir=args.locked_dir,
        nonlocked_dir=args.nonlocked_dir,
    )
    df = manifest_to_dataframe(items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")

    try:
        out_disp = args.output.relative_to(ROOT)
    except ValueError:
        out_disp = args.output

    n_invalid = (df["validity"] == "invalid").sum()
    n_valid = (df["validity"] == "valid").sum()
    n_locking = (df["is_locking"].astype(str) == "True").sum()
    n_non_locking = (df["is_locking"].astype(str) == "False").sum()
    print(f"Wrote {len(df)} rows to {out_disp}")
    print(
        f"  invalid={n_invalid} (locking={n_locking}, "
        f"non-locking={n_non_locking}), valid={n_valid}"
    )


if __name__ == "__main__":
    main()
