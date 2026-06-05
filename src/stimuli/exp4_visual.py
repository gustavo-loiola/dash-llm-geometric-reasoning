"""
src/stimuli/exp4_visual.py

Stimulus manifest for the **Phase 2b multimodal pivot on Experiment 4**.

Experiment 4 paired each verbal trial with a diagram representing one
possible configuration of the premises. Subjects were assigned to two
groups: the *locked* group saw locked configurations on the
locking-property invalid items; the *non-locked* group saw non-locked
configurations. The H&A 2024 paper's hypothesis is that being shown a
non-locked starting configuration helps participants find counter-
examples by translating circles rather than scaling them — and that
this should reduce the locking bias.

This module builds the **manifest of (PPCC, locked_image_path,
nonlocked_image_path)** tuples for the 16 Exp 4 items (8 invalid, 8
valid). The actual multimodal runner (which needs a vision-capable
adapter — Qwen2.5-VL, LLaVA, or similar) is a separate workstream;
this module is the data layer it will consume.

Images are SVG files in
``experiments/Hamami and Amalric 2024 - Open Mind/Experiment 4 .../img_locked/``
and ``img_nonlocked/``, both keyed on PPCC name (``PPCC_<N>.svg``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.config import DATA_PROCESSED, ROOT

DEFAULT_IMG_DIR = (
    ROOT
    / "experiments"
    / "Hamami and Amalric 2024 - Open Mind"
    / "Experiment 4 (which also contains the imagination task B23 as its second part)"
)
DEFAULT_LOCKED_DIR = DEFAULT_IMG_DIR / "img_locked"
DEFAULT_NONLOCKED_DIR = DEFAULT_IMG_DIR / "img_nonlocked"
DEFAULT_STIMULI_CSV = DATA_PROCESSED / "stimuli_phase1.csv"


class Exp4VisualItem(BaseModel):
    """One Exp 4 item paired with its two diagram images."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    problem_number: str
    paper_number: int
    validity: str
    is_locking: bool | None  # True/False on the 8 invalid, None on valids
    locked_image_path: Path
    nonlocked_image_path: Path


def build_manifest(
    stimuli_csv: Path = DEFAULT_STIMULI_CSV,
    locked_dir: Path = DEFAULT_LOCKED_DIR,
    nonlocked_dir: Path = DEFAULT_NONLOCKED_DIR,
) -> list[Exp4VisualItem]:
    """
    Build the (PPCC → locked + non-locked image-path) manifest for the
    16 Exp 4 items.

    Validates that each PPCC has a corresponding ``PPCC_<N>.svg`` in
    both image directories; raises ``FileNotFoundError`` listing any
    missing pairs so the manifest fails closed.

    Parameters
    ----------
    stimuli_csv : Path
        Path to ``data/processed/stimuli_phase1.csv``. The manifest is
        derived by filtering this table to ``in_exp4 == True``.
    locked_dir, nonlocked_dir : Path
        Directories containing the SVG diagrams.

    Returns
    -------
    list[Exp4VisualItem]
        16 items (8 invalid + 8 valid) in canonical PPCC order. Use
        :func:`manifest_to_dataframe` to serialise.
    """
    if not stimuli_csv.exists():
        raise FileNotFoundError(
            f"Stimuli CSV not found at {stimuli_csv}. Run "
            "`python -m src.01_build_stimuli_phase1` first."
        )
    if not locked_dir.exists():
        raise FileNotFoundError(f"Locked-image dir not found: {locked_dir}")
    if not nonlocked_dir.exists():
        raise FileNotFoundError(f"Non-locked-image dir not found: {nonlocked_dir}")

    stimuli = pd.read_csv(stimuli_csv, encoding="utf-8", keep_default_na=False)
    exp4 = stimuli[stimuli["in_exp4"].astype(str).isin({"True", "true", "1"})]
    if exp4.empty:
        raise ValueError("No Exp 4 items found in the stimuli CSV — check `in_exp4`.")

    items: list[Exp4VisualItem] = []
    missing: list[str] = []
    for _, row in exp4.iterrows():
        pp = row["problem_number"]
        locked = locked_dir / f"{pp}.svg"
        nonlocked = nonlocked_dir / f"{pp}.svg"
        if not locked.exists():
            missing.append(str(locked))
        if not nonlocked.exists():
            missing.append(str(nonlocked))
        if not (locked.exists() and nonlocked.exists()):
            continue

        is_locking_raw = row.get("is_locking", "")
        if isinstance(is_locking_raw, str):
            is_locking: bool | None = (
                True
                if is_locking_raw == "True"
                else (False if is_locking_raw == "False" else None)
            )
        elif pd.isna(is_locking_raw):
            is_locking = None
        else:
            is_locking = bool(is_locking_raw)

        items.append(
            Exp4VisualItem(
                item_id=row["item_id"],
                problem_number=pp,
                paper_number=int(row["paper_number"]),
                validity=row["validity"],
                is_locking=is_locking,
                locked_image_path=locked,
                nonlocked_image_path=nonlocked,
            )
        )

    if missing:
        raise FileNotFoundError(
            "Missing Exp 4 diagram images:\n  " + "\n  ".join(missing)
        )
    # Canonical order: paper_number ascending within validity, invalid first.
    items.sort(key=lambda it: (it.validity, it.paper_number))
    return items


def manifest_to_dataframe(items: list[Exp4VisualItem]) -> pd.DataFrame:
    """
    Flatten the manifest to a wide DataFrame for CSV export.

    Image paths are stored **relative to ``ROOT``** (using forward
    slashes) so the CSV is portable across machines and OSes. Consumers
    must resolve them via ``resolve_manifest_path`` before opening.
    """
    rows: list[dict] = []
    for it in items:
        rows.append(
            {
                "item_id": it.item_id,
                "problem_number": it.problem_number,
                "paper_number": it.paper_number,
                "validity": it.validity,
                "is_locking": ("" if it.is_locking is None else bool(it.is_locking)),
                "locked_image_path": _to_relative_posix(it.locked_image_path),
                "nonlocked_image_path": _to_relative_posix(it.nonlocked_image_path),
            }
        )
    return pd.DataFrame(rows)


def _to_relative_posix(path: Path) -> str:
    """
    Convert an absolute path to a forward-slash POSIX string relative to
    ``ROOT``. Falls back to the absolute string when the path is outside
    ``ROOT`` (e.g. user-supplied dir for an ad-hoc run); the fallback is
    flagged with a leading marker so consumers can detect non-portable
    entries.
    """
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        # Outside ROOT — preserve absolute, mark as non-portable.
        return "!ABS:" + path.resolve().as_posix()
    return rel.as_posix()


def resolve_manifest_path(stored: str, root: Path = ROOT) -> Path:
    """
    Resolve a path stored in the manifest back to an absolute ``Path``.

    Inverse of :func:`_to_relative_posix`. Handles the non-portable
    ``!ABS:`` prefix as well, so manifests written with an out-of-tree
    image dir still round-trip.
    """
    if stored.startswith("!ABS:"):
        return Path(stored[len("!ABS:") :])
    return root / stored
