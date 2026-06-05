"""
tests/test_exp4_visual.py

Tests for ``src.stimuli.exp4_visual``: the Exp 4 multimodal pivot
manifest builder. Skipped automatically when the per-experiment image
directory is not present locally (gitignored on full clones).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.stimuli.exp4_visual import (
    DEFAULT_LOCKED_DIR,
    DEFAULT_NONLOCKED_DIR,
    DEFAULT_STIMULI_CSV,
    build_manifest,
    manifest_to_dataframe,
    resolve_manifest_path,
)


def _data_present() -> bool:
    return (
        DEFAULT_STIMULI_CSV.exists()
        and DEFAULT_LOCKED_DIR.exists()
        and DEFAULT_NONLOCKED_DIR.exists()
    )


pytestmark = pytest.mark.skipif(
    not _data_present(),
    reason="Exp 4 image directories not present locally (gitignored).",
)


def test_manifest_has_16_items() -> None:
    """Exp 4 tested 8 invalid + 8 valid items."""
    items = build_manifest()
    assert len(items) == 16


def test_manifest_invalid_split_matches_paper() -> None:
    """4 locking + 4 non-locking on the invalid side."""
    items = build_manifest()
    invalid = [it for it in items if it.validity == "invalid"]
    locking = [it for it in invalid if it.is_locking is True]
    non_locking = [it for it in invalid if it.is_locking is False]
    assert len(invalid) == 8
    assert len(locking) == 4
    assert len(non_locking) == 4


def test_manifest_valid_items_have_no_locking_flag() -> None:
    """Locking property is undefined on valid items per the paper."""
    items = build_manifest()
    valid = [it for it in items if it.validity == "valid"]
    assert all(it.is_locking is None for it in valid)


def test_manifest_image_paths_exist() -> None:
    """Every item points to a real SVG on disk in BOTH directories."""
    items = build_manifest()
    for it in items:
        assert it.locked_image_path.exists(), it.locked_image_path
        assert it.nonlocked_image_path.exists(), it.nonlocked_image_path
        assert it.locked_image_path.suffix == ".svg"
        assert it.nonlocked_image_path.suffix == ".svg"


def test_manifest_paper_number_coverage() -> None:
    """Invalid items carry paper #1, 2, 4, 5, 12, 13, 14, 17;
    valid items carry paper #1-8."""
    items = build_manifest()
    invalid_papers = sorted(it.paper_number for it in items if it.validity == "invalid")
    valid_papers = sorted(it.paper_number for it in items if it.validity == "valid")
    assert invalid_papers == [1, 2, 4, 5, 12, 13, 14, 17]
    assert valid_papers == [1, 2, 3, 4, 5, 6, 7, 8]


def test_manifest_to_dataframe_columns() -> None:
    items = build_manifest()
    df = manifest_to_dataframe(items)
    expected = {
        "item_id",
        "problem_number",
        "paper_number",
        "validity",
        "is_locking",
        "locked_image_path",
        "nonlocked_image_path",
    }
    assert expected.issubset(set(df.columns))
    assert len(df) == 16


def test_build_manifest_raises_on_missing_image(tmp_path: Path) -> None:
    """If the image directory is missing a PPCC, the builder must
    fail with a clear FileNotFoundError listing the missing pair."""
    # Build a minimal stub stimuli CSV pointing at PPCC_99 which has
    # no diagram.
    fake_csv = tmp_path / "stub_stimuli.csv"
    pd.DataFrame(
        [
            {
                "item_id": "inv_999",
                "problem_number": "PPCC_99",
                "in_exp4": True,
                "paper_number": 99,
                "validity": "invalid",
                "is_locking": "True",
            }
        ]
    ).to_csv(fake_csv, index=False)
    with pytest.raises(FileNotFoundError, match=r"Missing Exp 4 diagram"):
        build_manifest(stimuli_csv=fake_csv)


def test_manifest_csv_roundtrips(tmp_path: Path) -> None:
    """The dataframe-form manifest survives a CSV round-trip and the
    relative paths resolve back to real files via
    ``resolve_manifest_path``. Used downstream by the vision runner."""
    items = build_manifest()
    df = manifest_to_dataframe(items)
    path = tmp_path / "manifest.csv"
    df.to_csv(path, index=False)
    reread = pd.read_csv(path, keep_default_na=False)
    assert len(reread) == len(df)
    # Stored paths must be relative (no drive letter, no leading slash).
    stored = str(reread.iloc[0]["locked_image_path"])
    assert not stored.startswith("/")
    assert ":" not in stored.split("/")[0]
    # And must resolve to a real file on disk.
    resolved = resolve_manifest_path(stored)
    assert resolved.exists(), resolved
