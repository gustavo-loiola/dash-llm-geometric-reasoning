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

RANDOM_SEED: int = 42
