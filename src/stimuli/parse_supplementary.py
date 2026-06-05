"""
src/stimuli/parse_supplementary.py

Parser for the Hamami & Amalric (2024) supplementary materials PDF.

Extracts Table S1 — the complete list of inferences tested in
Experiment 1 (60 invalid + 10 valid) — into a list of validated Item
objects, and provides a helper to flatten them into a wide DataFrame
for CSV export.

The Experiment 2 items in the same PDF are intentionally skipped here;
they are a subset of Experiment 1 items reused in a different
presentation, and a separate cross-walk step (not in Phase 0) will
associate them with the locking-property labels from Figure S1.

Two inference families appear in the 60+10 Experiment-1 set:

- "circle-conclusion" items: four "point ..." premises and four
  candidate conclusions about the relation between the two circles
  (α inside β, β inside α, α intersects β, α outside β) plus NOTA.
- "point-conclusion" items: a mix of "point ..." and "circle ..."
  premises, and three candidate conclusions about the location of one
  point relative to one circle (inside, on, outside) plus NOTA.

To support both families, premises and conclusions are stored as raw
verbatim strings. Each line is regex-validated against the geometric
grammar but not decomposed into structured fields — that decomposition
can be done downstream if and when surface-renaming or symbolic
reasoning is needed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import pandas as pd
import pdfplumber
from pydantic import BaseModel, Field, field_validator

Validity = Literal["invalid", "valid"]

# Highest number of candidate conclusions we expect for any one item
# (circle-conclusion family = 4 candidates + 1 NOTA = 5 total).
_MAX_CONCLUSIONS = 5
_MIN_CONCLUSIONS = 4
_NOTA_PREFIX = "None of the above"


class Item(BaseModel):
    """One inference item from Table S1 of the supplementary materials."""

    item_id: str
    source: str = "hamami_amalric_2024"
    experiment: int = 1
    validity: Validity
    inference_index: int = Field(ge=1)
    premises: list[str] = Field(min_length=4, max_length=4)
    conclusions: list[str] = Field(
        min_length=_MIN_CONCLUSIONS, max_length=_MAX_CONCLUSIONS
    )
    correct_answer_index: int = Field(ge=0)

    @field_validator("conclusions")
    @classmethod
    def _last_conclusion_must_be_nota(cls, v: list[str]) -> list[str]:
        if not v[-1].startswith(_NOTA_PREFIX):
            raise ValueError(
                f"Last conclusion must be the 'None of the above' line, "
                f"got: {v[-1]!r}"
            )
        return v


_SECTION_HEADER_RE = re.compile(
    r"^(Invalid|Valid) inference (\d+) \(Experiment (\d+)\)$"
)
_POINT_STATEMENT_RE = re.compile(r"^point [AB] is (?:inside|on|outside) circle [αβ]$")
_CIRCLE_STATEMENT_RE = re.compile(
    r"^circle [αβ] (?:is (?:inside|outside)|intersects) circle [αβ]$"
)

# Spelled "Premisses" (with two s) in the source PDF — a stable typo
# across all 106 items in the supplementary. We match what is there.
_PREMISES_HEADER = "Premisses:"
_CONCLUSIONS_HEADER = "Proposed Conclusions:"
_CORRECT_ANSWER_HEADER = "Correct Answer:"


# Known text-extraction artifacts in the supplementary PDF. pdfplumber
# inconsistently inserts a space inside some words (the NOTA line is
# rendered as "neces sarily" in ~half of all occurrences and
# "necessarily" in the other half; "circle" appears as "cir cle",
# "circ le", or "circl e" depending on position). We patch these at
# read time so downstream comparisons can rely on exact equality.
_PDF_TEXT_PATCHES: list[tuple[str, str]] = [
    ("neces sarily", "necessarily"),
    ("cir cle", "circle"),
    ("circ le", "circle"),
    ("circl e", "circle"),
]


def _is_statement(line: str) -> bool:
    """True iff ``line`` is a valid geometric premise or candidate conclusion."""
    return bool(_POINT_STATEMENT_RE.match(line) or _CIRCLE_STATEMENT_RE.match(line))


def _read_pdf_lines(pdf_path: Path) -> list[str]:
    """Read all non-empty, stripped, artifact-patched lines from the PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        raw = "\n".join(page.extract_text() or "" for page in pdf.pages)
    cleaned: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        for broken, fixed in _PDF_TEXT_PATCHES:
            stripped = stripped.replace(broken, fixed)
        cleaned.append(stripped)
    return cleaned


def parse_supplementary_pdf(pdf_path: Path) -> list[Item]:
    """
    Parse the supplementary materials PDF and return Experiment 1 items.

    Parameters
    ----------
    pdf_path : Path
        Path to the Hamami & Amalric (2024) supplementary materials PDF.

    Returns
    -------
    list[Item]
        Experiment 1 items only: 60 invalid + 10 valid, in PDF order.

    Raises
    ------
    FileNotFoundError
        If the PDF does not exist at ``pdf_path``.
    ValueError
        If any item's structure deviates from the expected layout
        (wrong number of premises, missing header, unparseable line,
        correct answer not matching any conclusion).
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"Supplementary PDF not found: {pdf_path}")

    lines = _read_pdf_lines(pdf_path)
    items: list[Item] = []
    i = 0

    while i < len(lines):
        header_match = _SECTION_HEADER_RE.match(lines[i])
        if header_match is None:
            i += 1
            continue

        validity_word, idx_str, exp_str = header_match.groups()
        experiment = int(exp_str)
        inference_index = int(idx_str)

        if experiment != 1:
            i += 1
            continue

        validity: Validity = "invalid" if validity_word == "Invalid" else "valid"
        i += 1

        i = _expect(lines, i, _PREMISES_HEADER, validity, inference_index)
        premises, i = _parse_premises(lines, i, validity, inference_index)
        i = _expect(lines, i, _CONCLUSIONS_HEADER, validity, inference_index)
        conclusions, i = _parse_conclusions(lines, i, validity, inference_index)
        i = _expect(lines, i, _CORRECT_ANSWER_HEADER, validity, inference_index)
        correct_text, i = _consume_one(lines, i, validity, inference_index)

        if correct_text not in conclusions:
            raise ValueError(
                f"Correct answer for {validity} inference {inference_index} "
                f"not found among conclusions. Answer: {correct_text!r}; "
                f"conclusions: {conclusions}"
            )
        correct_answer_index = conclusions.index(correct_text)

        prefix = "inv" if validity == "invalid" else "val"
        item_id = f"{prefix}_{inference_index:03d}"

        items.append(
            Item(
                item_id=item_id,
                validity=validity,
                inference_index=inference_index,
                premises=premises,
                conclusions=conclusions,
                correct_answer_index=correct_answer_index,
            )
        )

    return items


def _expect(
    lines: list[str],
    i: int,
    expected: str,
    validity: Validity,
    inference_index: int,
) -> int:
    """Assert that ``lines[i] == expected`` and return ``i + 1``."""
    if i >= len(lines):
        raise ValueError(
            f"Unexpected EOF: expected {expected!r} for {validity} "
            f"inference {inference_index}"
        )
    if lines[i] != expected:
        raise ValueError(
            f"Expected {expected!r} for {validity} inference "
            f"{inference_index}, got {lines[i]!r}"
        )
    return i + 1


def _consume_one(
    lines: list[str],
    i: int,
    validity: Validity,
    inference_index: int,
) -> tuple[str, int]:
    """Return ``(lines[i], i + 1)``; raise if at EOF."""
    if i >= len(lines):
        raise ValueError(f"Unexpected EOF in {validity} inference {inference_index}")
    return lines[i], i + 1


def _parse_premises(
    lines: list[str],
    i: int,
    validity: Validity,
    inference_index: int,
) -> tuple[list[str], int]:
    """
    Parse exactly four premise lines, each a point-circle or
    circle-circle statement, starting at index ``i``.
    """
    premises: list[str] = []
    for _ in range(4):
        line, i = _consume_one(lines, i, validity, inference_index)
        if not _is_statement(line):
            raise ValueError(
                f"Unparseable premise line for {validity} inference "
                f"{inference_index}: {line!r}"
            )
        premises.append(line)
    return premises, i


def _parse_conclusions(
    lines: list[str],
    i: int,
    validity: Validity,
    inference_index: int,
) -> tuple[list[str], int]:
    """
    Consume conclusion lines until the 'Correct Answer:' header.

    Accepts 3 or 4 candidate-conclusion lines followed by the NOTA line
    (i.e. 4 or 5 lines total), matching the two inference families:
    point-conclusion (3 + NOTA) and circle-conclusion (4 + NOTA).
    """
    conclusions: list[str] = []
    while i < len(lines) and lines[i] != _CORRECT_ANSWER_HEADER:
        line = lines[i]
        is_nota = line.startswith(_NOTA_PREFIX)
        if not (is_nota or _is_statement(line)):
            raise ValueError(
                f"Unparseable conclusion line for {validity} inference "
                f"{inference_index}: {line!r}"
            )
        conclusions.append(line)
        i += 1
        if len(conclusions) > _MAX_CONCLUSIONS:
            raise ValueError(
                f"More than {_MAX_CONCLUSIONS} conclusions for {validity} "
                f"inference {inference_index}: {conclusions}"
            )
    if i >= len(lines):
        raise ValueError(
            f"Unexpected EOF before 'Correct Answer:' for {validity} "
            f"inference {inference_index}"
        )
    return conclusions, i


def items_to_dataframe(items: list[Item]) -> pd.DataFrame:
    """
    Flatten a list of Items into a wide DataFrame for CSV export.

    Premises become four columns (premise_1..premise_4). Conclusions
    become up to five columns (conclusion_1..conclusion_5); items with
    only 4 conclusions (point-conclusion family) leave conclusion_5
    empty. The correct answer is recorded by both index and verbatim
    text.
    """
    rows: list[dict[str, object]] = []
    for item in items:
        row: dict[str, object] = {
            "item_id": item.item_id,
            "source": item.source,
            "experiment": item.experiment,
            "validity": item.validity,
            "inference_index": item.inference_index,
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
        rows.append(row)
    return pd.DataFrame(rows)
