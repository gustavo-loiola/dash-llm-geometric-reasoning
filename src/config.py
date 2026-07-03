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

# Canonical Phase-1 text bucket: results/raw-tok1024/ (no-CoT 1024 / CoT 4096
# token budgets), per docs/methodology_decisions.md (2026-07-02 canonical-
# switch entry). The 256-token bucket results/raw/ is the pre-registered
# before/after robustness comparison (2026-06-25 entry) — aggregated
# separately, never pooled.
RESULTS_RAW_CANONICAL: Path = RESULTS / "raw-tok1024"

# Phase-1 responses table (canonical bucket). The parser-only file is the
# reproducible baseline; the labeled file is an explicit human-adjudication
# overlay (see docs/methodology_decisions.md, 2026-06-09). Use
# load_responses_table() (src/utils.py) to read whichever is current.
RESPONSES: Path = DATA_PROCESSED / "phase1_responses_tok1024.csv"
RESPONSES_LABELED: Path = DATA_PROCESSED / "phase1_responses_tok1024_labeled.csv"

# The demoted 256-token tables (results/raw/): robustness-comparison inputs
# for src/19 (4-bit anchors) and src/22 (token-budget contrast).
RESPONSES_TOK256: Path = DATA_PROCESSED / "phase1_responses.csv"
RESPONSES_TOK256_LABELED: Path = DATA_PROCESSED / "phase1_responses_labeled.csv"

# Parse-audit human-labeling artifacts.
PARSE_AUDIT_DIR: Path = RESULTS / "parse_audit"
PARSE_AUDIT_LABELS: Path = PARSE_AUDIT_DIR / "parse_audit_labels.csv"
PARSE_AUDIT_WORKLIST: Path = DATA_PROCESSED / "parse_audit_worklist.csv"

# Phase-2b vision (Exp 4) responses + its parallel parse-audit artifacts.
# The pairing axis is image_condition (locked/nonlocked), not cot_condition;
# otherwise this mirrors the Phase-1 trio above. See
# docs/methodology_decisions.md (2026-06-22 vision-labeling entry). Use
# load_visual_responses_table() (src/utils.py) to read whichever is current.
VISUAL_RESPONSES: Path = DATA_PROCESSED / "exp4_visual_responses.csv"
VISUAL_RESPONSES_LABELED: Path = DATA_PROCESSED / "exp4_visual_responses_labeled.csv"
VISUAL_PARSE_AUDIT_LABELS: Path = PARSE_AUDIT_DIR / "parse_audit_labels_visual.csv"
VISUAL_PARSE_AUDIT_WORKLIST: Path = DATA_PROCESSED / "parse_audit_worklist_visual.csv"

RANDOM_SEED: int = 42
