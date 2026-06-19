"""
Project-wide configuration: paths and constants.

All filesystem paths are resolved from a single ROOT anchored at the
repository top, so no script in this project hard-codes an absolute
path. Every stochastic operation in the project must use RANDOM_SEED.
"""

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent

DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"

RESULTS: Path = ROOT / "results"
FIGURES: Path = RESULTS / "figures"
TABLES: Path = RESULTS / "tables"

# Phase-1 responses table. The parser-only file is the reproducible baseline;
# the labeled file is an explicit human-adjudication overlay (see
# docs/methodology_decisions.md, 2026-06-09). Use load_responses_table()
# (src/utils.py) to read whichever is current.
RESPONSES: Path = DATA_PROCESSED / "phase1_responses.csv"
RESPONSES_LABELED: Path = DATA_PROCESSED / "phase1_responses_labeled.csv"

# Parse-audit human-labeling artifacts.
PARSE_AUDIT_DIR: Path = RESULTS / "parse_audit"
PARSE_AUDIT_LABELS: Path = PARSE_AUDIT_DIR / "parse_audit_labels.csv"
PARSE_AUDIT_WORKLIST: Path = DATA_PROCESSED / "parse_audit_worklist.csv"

RANDOM_SEED: int = 42
