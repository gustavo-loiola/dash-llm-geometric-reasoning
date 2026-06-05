"""
src/stimuli/load_canonical.py

Loader for the canonical Hamami & Amalric (2024) inference dataset.

Reads ``data/raw/hamami_amalric_2024/list_of_inferences.json`` — a clean,
authoritative drop of the original jsPsych ``set_of_problems`` array —
strips HTML markup, filters to the items actually tested in Experiment 1
(60 invalid + 10 valid), and exposes:

- ``Item`` pydantic model with provenance + family annotations.
- ``load_items(json_path)`` → list of Items in canonical PPCC-ascending
  order (matching the original supplementary-PDF ordering of inv_NNN /
  val_NNN identifiers).
- ``items_to_dataframe(items)`` → wide-form DataFrame ready for CSV.

The Experiment-1 tested set is hard-coded from the published index
arrays (``shuffled_indices_invalid_problems`` + ``indices_valid_problems
_tested`` in the experiment HTML). The Experiment-4 paper-numbering
cross-walk is hard-coded from ``indices_invalid_problems_tested`` and
``indices_valid_problems_tested`` in Experiment 4's HTML.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

Validity = Literal["invalid", "valid"]
InferenceFamily = Literal["circle_conclusion", "point_conclusion"]


# --- Experiment 1: which items from the 135-item pool are actually tested ---
# Extracted from Experiment 1/experiment.html (shuffled_indices_invalid_problems
# minus its leading null, and indices_valid_problems_tested).

_EXP1_INVALID_INDICES: frozenset[int] = frozenset(
    {
        1,
        2,
        3,
        5,
        6,
        7,
        8,
        11,
        14,
        15,
        17,
        18,
        19,
        20,
        24,
        25,
        26,
        27,
        29,
        30,
        34,
        36,
        38,
        41,
        42,
        46,
        50,
        53,
        54,
        58,
        62,
        63,
        66,
        70,
        72,
        74,
        78,
        82,
        86,
        89,
        90,
        94,
        98,
        99,
        102,
        106,
        108,
        110,
        111,
        114,
        118,
        120,
        122,
        123,
        125,
        126,
        130,
        132,
        134,
        135,
    }
)
_EXP1_VALID_INDICES: frozenset[int] = frozenset(
    {
        9,
        12,
        13,
        21,
        28,
        124,
        127,
        128,
        131,
        133,
    }
)

# --- Experiment 2 (B1 — circle-circle topological): tested indices ---
# Extracted from Experiment 2/Part 2/10_Experiment_B1.html:
# `shuffled_indices_invalid_problems_circle_circle` (18 invalid items, the
# union of the two participant groups) and `indices_valid_problems_tested`
# (18 valid items). The 18 invalid items are a subset of Exp 1's invalid
# set; 8 of the 18 valid items are Exp 2-only and not in Exp 1.
_EXP2_INVALID_INDICES: frozenset[int] = frozenset(
    {
        1,
        2,
        3,
        5,
        6,
        7,
        8,
        11,
        14,
        15,
        17,
        18,
        19,
        20,
        24,
        25,
        26,
        27,
    }
)
_EXP2_VALID_INDICES: frozenset[int] = frozenset(
    {
        4,
        9,
        10,
        12,
        13,
        16,
        21,
        22,
        23,
        28,
        32,
        37,
        45,
        124,
        127,
        128,
        131,
        133,
    }
)

# --- Paper-numbering cross-walk for the 18 invalid items tested in Exp 2 ---
# Derived by matching the premise patterns printed in the paper's
# Supplementary Figure S1 against the canonical JSON. Paper inferences
# 1-10 are the locking-property items; 11-18 are non-locking. The
# paper's classification appears verbatim in the Supplementary Materials
# caption of Figure S1: "Inferences 1 to 10 have the locking property,
# while inferences 11 to 18 do not have the locking property."
_PAPER_NUMBER_INVALID: dict[int, int] = {
    # Locking-property items (paper #1–10)
    3: 1,
    8: 2,
    5: 3,
    7: 4,
    14: 5,
    18: 6,
    11: 7,
    2: 8,
    25: 9,
    19: 10,
    # Non-locking-property items (paper #11–18)
    17: 11,
    1: 12,
    6: 13,
    15: 14,
    20: 15,
    27: 16,
    24: 17,
    26: 18,
}
# Maximum paper-number for an item to count as "locking property" per
# the supplementary caption.
_PAPER_NUMBER_LOCKING_CUTOFF: int = 10

# Per-item locked-configuration topology for the 10 locking-property
# invalid items. Source: Hamami & Amalric (2024) main text, p. 1321
# ("the dominant wrong answer for inferences 1, 2, 3, 4, 5, 7, and 8
# was 'circle α intersects circle β'... And for inferences 6, 9, and
# 10, the locked configurations are such that circle α is outside
# circle β"). The mapping below uses the canonical 5-option ordering
# preserved by this loader: 0 = "α inside β", 1 = "β inside α",
# 2 = "α intersects β", 3 = "α outside β", 4 = NOTA.
# Paper inference numbers are mapped via ``_PAPER_NUMBER_INVALID``.
_LOCKED_CONFIG_INTERSECTS: int = 2  # canonical option index for "α intersects β"
_LOCKED_CONFIG_OUTSIDE: int = 3  # canonical option index for "α is outside β"
_LOCKED_CONFIG_BY_PAPER_NUMBER: dict[int, int] = {
    1: _LOCKED_CONFIG_INTERSECTS,
    2: _LOCKED_CONFIG_INTERSECTS,
    3: _LOCKED_CONFIG_INTERSECTS,
    4: _LOCKED_CONFIG_INTERSECTS,
    5: _LOCKED_CONFIG_INTERSECTS,
    7: _LOCKED_CONFIG_INTERSECTS,
    8: _LOCKED_CONFIG_INTERSECTS,
    6: _LOCKED_CONFIG_OUTSIDE,
    9: _LOCKED_CONFIG_OUTSIDE,
    10: _LOCKED_CONFIG_OUTSIDE,
}

# Paper-numbering cross-walk for the 8 valid items tested in Exp 4. From
# Experiment 4/.../10_Experiment_B2_2.html (`indices_valid_problems_tested
# = [4, 9, 10, 12, 13, 16, 21, 22]` with "//numbering of the paper:
# [1,2,3,4,5,6,7,8]" comment). Valid items have no locking-property
# label.
_PAPER_NUMBER_VALID: dict[int, int] = {
    4: 1,
    9: 2,
    10: 3,
    12: 4,
    13: 5,
    16: 6,
    21: 7,
    22: 8,
}

# Subsets of the cross-walk that were actually tested in Experiment 4.
# Exp 4 invalid: paper #1, 2, 4, 5 (locking) + 12, 13, 14, 17 (non-locking).
_EXP4_INVALID_PAPER_NUMBERS: frozenset[int] = frozenset({1, 2, 4, 5, 12, 13, 14, 17})
_EXP4_INVALID_INDICES: frozenset[int] = frozenset(
    p for p, n in _PAPER_NUMBER_INVALID.items() if n in _EXP4_INVALID_PAPER_NUMBERS
)
_EXP4_VALID_INDICES: frozenset[int] = frozenset(_PAPER_NUMBER_VALID.keys())

# Verbatim NOTA option text appended at presentation time by
# jspsych-survey-multi-choice-reasoning.js (line 137). The JSON's
# `conclusions` field carries only the geometric options; NOTA is added here.
NOTA_TEXT: str = "None of the above is necessarily the case in this situation"

_HTML_TAGS_RE = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    """Strip HTML tags and decode named entities in a source string."""
    return html.unescape(_HTML_TAGS_RE.sub("", s))


class Item(BaseModel):
    """One inference item with provenance and family annotations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    problem_number: str
    source: str = "hamami_amalric_2024"
    # Membership flags: which Hamami–Amalric experiments tested this item.
    # An item may belong to multiple experiments (Exp 2's tested set is a
    # subset of Exp 1's invalid set; Exp 4 likewise; the 8 Exp-2-only valid
    # items add new rows that are not in Exp 1).
    in_exp1: bool
    in_exp2: bool
    in_exp4: bool
    validity: Validity
    inference_index: int = Field(ge=1)
    inference_family: InferenceFamily
    premises: list[str] = Field(min_length=4, max_length=4)
    conclusions: list[str] = Field(min_length=4, max_length=5)
    correct_answer_index: int = Field(ge=0)
    paper_number: int | None = None
    # Locking-property flag — defined only for invalid items tested in
    # Exp 2 (paper #1-18 in the supplementary). True iff paper_number ≤ 10,
    # per the supplementary caption of Figure S1. ``None`` for items
    # outside that set (i.e. the 42 Exp-1-only invalid items and all
    # valid items).
    is_locking: bool | None = None
    # Per-item locked-configuration canonical option index, populated
    # only for the 10 locking-property invalid items (paper #1-10).
    # Used by the ``locked_config_commitment`` H1 metric. ``None`` for
    # all other items. See ``docs/methodology_decisions.md`` (2026-05-29
    # locked_config_commitment entry).
    locked_config_index: int | None = None

    @field_validator("conclusions")
    @classmethod
    def _last_conclusion_must_be_nota(cls, v: list[str]) -> list[str]:
        if v[-1] != NOTA_TEXT:
            raise ValueError(f"Last conclusion must be the NOTA string, got: {v[-1]!r}")
        return v


def _classify_family(n_geometric_conclusions: int) -> InferenceFamily:
    """Map the JSON's geometric-conclusion count to an inference family."""
    if n_geometric_conclusions == 4:
        return "circle_conclusion"
    if n_geometric_conclusions == 3:
        return "point_conclusion"
    raise ValueError(
        f"Expected 3 or 4 geometric conclusions, got {n_geometric_conclusions}"
    )


def _build_item(
    raw: dict[str, Any],
    ppcc_index: int,
    inference_index: int,
    item_id: str,
) -> Item:
    """Construct a single Item from one JSON entry and its sequential index."""
    premises = [_strip_html(p) for p in raw["premisses"]]
    geometric_conclusions = [_strip_html(c) for c in raw["conclusions"]]
    family = _classify_family(len(geometric_conclusions))
    conclusions = geometric_conclusions + [NOTA_TEXT]

    validity: Validity = raw["validity"]
    if validity == "invalid":
        correct_text = NOTA_TEXT
        paper_number = _PAPER_NUMBER_INVALID.get(ppcc_index)
        is_locking = (
            (paper_number is not None and paper_number <= _PAPER_NUMBER_LOCKING_CUTOFF)
            if paper_number is not None
            else None
        )
        locked_config_index = (
            _LOCKED_CONFIG_BY_PAPER_NUMBER.get(paper_number)
            if paper_number is not None
            else None
        )
        in_exp1 = ppcc_index in _EXP1_INVALID_INDICES
        in_exp2 = ppcc_index in _EXP2_INVALID_INDICES
        in_exp4 = ppcc_index in _EXP4_INVALID_INDICES
    elif validity == "valid":
        correct_text = _strip_html(raw["conclusion_valid"])
        paper_number = _PAPER_NUMBER_VALID.get(ppcc_index)
        is_locking = None  # locking-property is not defined on valid items
        locked_config_index = None  # ditto for valid items
        in_exp1 = ppcc_index in _EXP1_VALID_INDICES
        in_exp2 = ppcc_index in _EXP2_VALID_INDICES
        in_exp4 = ppcc_index in _EXP4_VALID_INDICES
    else:
        raise ValueError(f"Unknown validity {validity!r} for PPCC_{ppcc_index}")

    if correct_text not in conclusions:
        raise ValueError(
            f"Correct answer {correct_text!r} for PPCC_{ppcc_index} not found "
            f"among conclusions {conclusions!r}"
        )

    return Item(
        item_id=item_id,
        problem_number=raw["problem_number"],
        in_exp1=in_exp1,
        in_exp2=in_exp2,
        in_exp4=in_exp4,
        validity=validity,
        inference_index=inference_index,
        inference_family=family,
        premises=premises,
        conclusions=conclusions,
        correct_answer_index=conclusions.index(correct_text),
        paper_number=paper_number,
        is_locking=is_locking,
        locked_config_index=locked_config_index,
    )


def load_items(json_path: Path) -> list[Item]:
    """
    Load the Phase-1 tested items from the canonical JSON.

    The Phase 1 scope is the **union** of Experiments 1, 2, and 4 tested
    sets (Exp 3 is postponed; see ``docs/methodology_decisions.md``).
    Items that appear in more than one experiment are loaded once and
    carry per-experiment boolean membership flags ``in_exp1``, ``in_exp2``,
    ``in_exp4``.

    Parameters
    ----------
    json_path : Path
        Path to ``list_of_inferences.json``.

    Returns
    -------
    list[Item]
        Invalid items first, then valid items, each group ordered by
        ascending PPCC index. ``inference_index`` runs 1..K within each
        group, matching the original ``inv_NNN`` / ``val_NNN`` identifier
        scheme. Expected counts: 60 invalid (all from Exp 1; Exp 2's 18
        and Exp 4's 8 are subsets) and 18 valid (10 from Exp 1, 8
        Exp-2-only).

    Raises
    ------
    FileNotFoundError
        If ``json_path`` does not exist.
    ValueError
        If the file structure deviates from the expected layout, or the
        resulting counts do not match.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Canonical JSON not found at {json_path}")

    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    # The JS array starts with a leading null at index 0 so that the array
    # index equals the PPCC number. Preserve that convention here.
    if data[0] is not None:
        raise ValueError(
            "Expected canonical JSON to start with null (1-based indexing)"
        )

    tested_invalid = (
        _EXP1_INVALID_INDICES | _EXP2_INVALID_INDICES | _EXP4_INVALID_INDICES
    )
    tested_valid = _EXP1_VALID_INDICES | _EXP2_VALID_INDICES | _EXP4_VALID_INDICES

    invalid_items: list[Item] = []
    valid_items: list[Item] = []

    for ppcc_index in range(1, len(data)):
        raw = data[ppcc_index]
        if raw is None:
            continue
        validity = raw["validity"]
        if validity == "invalid":
            if ppcc_index not in tested_invalid:
                continue
            seq = len(invalid_items) + 1
            invalid_items.append(_build_item(raw, ppcc_index, seq, f"inv_{seq:03d}"))
        elif validity == "valid":
            if ppcc_index not in tested_valid:
                continue
            seq = len(valid_items) + 1
            valid_items.append(_build_item(raw, ppcc_index, seq, f"val_{seq:03d}"))

    if len(invalid_items) != len(tested_invalid):
        raise ValueError(
            f"Expected {len(tested_invalid)} invalid items, got {len(invalid_items)}"
        )
    if len(valid_items) != len(tested_valid):
        raise ValueError(
            f"Expected {len(tested_valid)} valid items, got {len(valid_items)}"
        )

    return invalid_items + valid_items


_MAX_CONCLUSIONS = 5


def items_to_dataframe(items: list[Item]) -> pd.DataFrame:
    """
    Flatten Items into a wide DataFrame for CSV export.

    Premises become four columns (``premise_1`` .. ``premise_4``).
    Conclusions become up to five columns (``conclusion_1`` ..
    ``conclusion_5``); items with only 4 conclusions (point-conclusion
    family) leave ``conclusion_5`` empty. The correct answer is recorded
    by both index and verbatim text.

    Column order is fixed: identifiers, provenance, family, premise
    columns, conclusion columns, correct-answer columns, paper_number.
    """
    rows: list[dict[str, object]] = []
    for item in items:
        row: dict[str, object] = {
            "item_id": item.item_id,
            "problem_number": item.problem_number,
            "source": item.source,
            "in_exp1": item.in_exp1,
            "in_exp2": item.in_exp2,
            "in_exp4": item.in_exp4,
            "validity": item.validity,
            "inference_index": item.inference_index,
            "inference_family": item.inference_family,
            "n_conclusions": len(item.conclusions),
        }
        for idx, premise in enumerate(item.premises, start=1):
            row[f"premise_{idx}"] = premise
        for idx in range(1, _MAX_CONCLUSIONS + 1):
            row[f"conclusion_{idx}"] = (
                item.conclusions[idx - 1] if idx - 1 < len(item.conclusions) else ""
            )
        row["correct_answer_index"] = item.correct_answer_index
        row["correct_answer_text"] = item.conclusions[item.correct_answer_index]
        row["paper_number"] = item.paper_number if item.paper_number is not None else ""
        row["is_locking"] = "" if item.is_locking is None else bool(item.is_locking)
        row["locked_config_index"] = (
            "" if item.locked_config_index is None else int(item.locked_config_index)
        )
        rows.append(row)
    return pd.DataFrame(rows)
