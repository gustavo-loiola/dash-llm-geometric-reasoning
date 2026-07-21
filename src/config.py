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

# Hosted frontier-model bucket, kept separate from the local buckets above so
# the two tiers are never pooled by accident: frontier models are regime-1 only
# (no DC-PMI), carry no parameter count, and run under their own raised token
# budgets. See docs/methodology_decisions.md (2026-07-15 frontier entry).
RESULTS_RAW_FRONTIER: Path = RESULTS / "raw-frontier"
RESPONSES_FRONTIER: Path = DATA_PROCESSED / "phase1_responses_frontier.csv"
RESPONSES_FRONTIER_LABELED: Path = (
    DATA_PROCESSED / "phase1_responses_frontier_labeled.csv"
)

# Native-effort arm bucket (2026-07-17): the frontier models re-run on the plain
# `full` prompt with provider reasoning turned ON, labelled `full_native_effort`.
# Kept separate from RESULTS_RAW_FRONTIER because it measures a different
# condition (native reasoning at the no-CoT prompt) and is scored on effort, not
# accuracy. See docs/methodology_decisions.md (H-a..H-h).
RESULTS_RAW_FRONTIER_NATIVE_EFFORT: Path = RESULTS / "raw-frontier-native-effort"
RESPONSES_NATIVE_EFFORT: Path = DATA_PROCESSED / "phase1_responses_native_effort.csv"

# Reasoning-feature tables (src/16), one per bucket. Named here rather than
# typed at the command line, because src/16's --output defaults to the canonical
# file: a `--results-raw results/raw-frontier` run without a matching --output
# would silently overwrite the local panel's features with 8 hosted models.
REASONING_FEATURES: Path = DATA_PROCESSED / "reasoning_features.csv"
REASONING_FEATURES_FRONTIER: Path = DATA_PROCESSED / "reasoning_features_frontier.csv"
REASONING_FEATURES_NATIVE_EFFORT: Path = (
    DATA_PROCESSED / "reasoning_features_native_effort.csv"
)

# Parse-audit human-labeling artifacts.
PARSE_AUDIT_DIR: Path = RESULTS / "parse_audit"
PARSE_AUDIT_LABELS: Path = PARSE_AUDIT_DIR / "parse_audit_labels.csv"
PARSE_AUDIT_WORKLIST: Path = DATA_PROCESSED / "parse_audit_worklist.csv"
# Separate worklist for the frontier panel (built from RESPONSES_FRONTIER). Kept
# in its own file, never merged into the local worklist on disk, so the two
# panels' sampling frames stay independent and reproducible; the dashboard
# concatenates them at load time (the join scopes each to its own panel).
PARSE_AUDIT_WORKLIST_FRONTIER: Path = (
    DATA_PROCESSED / "parse_audit_worklist_frontier.csv"
)

# Phase-2b vision (Exp 4) responses + its parallel parse-audit artifacts.
# The pairing axis is image_condition (locked/nonlocked), not cot_condition;
# otherwise this mirrors the Phase-1 trio above. See
# docs/methodology_decisions.md (2026-06-22 vision-labeling entry). Use
# load_visual_responses_table() (src/utils.py) to read whichever is current.
VISUAL_RESPONSES: Path = DATA_PROCESSED / "exp4_visual_responses.csv"
VISUAL_RESPONSES_LABELED: Path = DATA_PROCESSED / "exp4_visual_responses_labeled.csv"
VISUAL_PARSE_AUDIT_LABELS: Path = PARSE_AUDIT_DIR / "parse_audit_labels_visual.csv"
VISUAL_PARSE_AUDIT_WORKLIST: Path = DATA_PROCESSED / "parse_audit_worklist_visual.csv"

# Frontier (hosted-API) vision tier, the Exp-4 analogue of RESULTS_RAW_FRONTIER.
# Kept in its own bucket and never pooled with the open-weights vision runs
# (results/raw): hosted chat APIs are verbalized-FC only (no candidate scoring,
# so no raw_logprob / DC-PMI regimes) and carry no parameter count, so the
# scale- and regime-based Exp-4 analyses are undefined for them. The dashboard
# shows them under a separate Local/Frontier panel toggle. See
# docs/methodology_decisions.md (2026-07-21 frontier-vision entry).
RESULTS_RAW_FRONTIER_VISUAL: Path = RESULTS / "raw-frontier-visual"
VISUAL_RESPONSES_FRONTIER: Path = DATA_PROCESSED / "exp4_visual_responses_frontier.csv"
VISUAL_RESPONSES_FRONTIER_LABELED: Path = (
    DATA_PROCESSED / "exp4_visual_responses_frontier_labeled.csv"
)
VISUAL_PARSE_AUDIT_WORKLIST_FRONTIER: Path = (
    DATA_PROCESSED / "parse_audit_worklist_visual_frontier.csv"
)

RANDOM_SEED: int = 42

#: The replicate index of a single draw, and of every row written before
#: replicates existed (2026-07-17, G-d). Lives here because the runner (which
#: writes it into the cache key) and src/utils (which must not dedupe replicates
#: away) both need it and must never disagree; src/utils is imported by the
#: runner's consumers, so the constant cannot live in the runner.
#:
#: Rows at this index hash exactly as they did before the amendment, which is
#: what lets an n=3 run re-use the draw already on disk instead of re-billing it.
DEFAULT_REPLICATE: int = 0
