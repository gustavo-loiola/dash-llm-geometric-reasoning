"""
tests/test_config.py

Sanity checks for the project-wide paths and constants. These verify
that ROOT is anchored correctly and that the path constants compose
from it as expected. They do not assert that any data folder is
populated, only that the path objects point where they should.
"""

from src import config


def test_data_paths_under_root() -> None:
    """DATA_RAW and DATA_PROCESSED must sit under ROOT/data."""
    assert config.DATA_RAW == config.ROOT / "data" / "raw"
    assert config.DATA_PROCESSED == config.ROOT / "data" / "processed"


def test_results_paths_under_root() -> None:
    """RESULTS, FIGURES, TABLES must sit under ROOT/results."""
    assert config.RESULTS == config.ROOT / "results"
    assert config.FIGURES == config.RESULTS / "figures"
    assert config.TABLES == config.RESULTS / "tables"


def test_random_seed_is_int() -> None:
    """The project seed must be a concrete int (not None, not float)."""
    assert isinstance(config.RANDOM_SEED, int)
