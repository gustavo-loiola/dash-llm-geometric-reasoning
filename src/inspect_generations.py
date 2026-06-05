"""
src/inspect_generations.py

Print a short human-readable summary of one or more ``generations.jsonl``
files: how often the model truncated, how often the parser committed to
a letter (and to which one), and a few example rows for eyeballing.

This is a diagnostic utility, not a pipeline step — it does not write
anything, only reads.

Usage
-----
    python -m src.inspect_generations [PATH ...] [--samples N] [--width W]

Inputs
------
    One or more paths to ``generations.jsonl`` files. If none are given,
    every ``generations.jsonl`` under ``results/raw/`` is inspected.

Outputs
-------
    None (writes a report to stdout).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from src.config import RESULTS, ROOT


def load_rows(path: Path) -> list[dict]:
    """
    Read all JSONL rows from ``path``.

    Parameters
    ----------
    path : Path
        Path to a ``generations.jsonl`` file written by
        ``src/runners/phase1.py``.

    Returns
    -------
    list of dict
        One dict per JSON line.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"No such generations file: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _format_counter(counter: Counter, total: int, label_width: int = 16) -> list[str]:
    """Format a Counter as ``"  label   n   pct%"`` lines, descending."""
    if total == 0:
        return ["  (empty)"]
    lines: list[str] = []
    for label, n in counter.most_common():
        pct = 100.0 * n / total
        lines.append(f"  {str(label):<{label_width}} {n:>4d}  {pct:5.1f}%")
    return lines


def _flatten(text: str) -> str:
    """Collapse newlines and runs of whitespace to single spaces."""
    return " ".join(text.replace("\n", " ").replace("\r", " ").split())


def _format_begin_end(text: str, width: int) -> list[str]:
    """
    Return one or two indented lines showing the start of ``text``, and
    the end too if the text is longer than ``width``. The end matters
    for regime-1 because the model's commitment (if any) is almost
    always at the tail of the generation.

    Parameters
    ----------
    text : str
        The model's generated text.
    width : int
        Max chars per segment. If the flattened text is at most ``width``
        chars long, only one line is returned. Otherwise two lines:
        the first ``width`` chars as START, and the last ``width`` chars
        as END, both surrounded by quotes.

    Returns
    -------
    list of str
        Lines to print (already indented).
    """
    flat = _flatten(text)
    if len(flat) <= width:
        return [f'      "{flat}"']
    return [
        f'      START: "{flat[:width]}"',
        f'      END:   "{flat[-width:]}"',
    ]


def summarize(path: Path, n_samples: int | None, sample_width: int) -> None:
    """
    Print a summary of one ``generations.jsonl`` file.

    Sections printed:

    - Header with the path and row count.
    - Distribution of ``finish_reason``.
    - Distribution of ``parsed_letter`` (with ``None`` shown as a bucket).
    - Joint distribution of ``finish_reason`` x parse outcome
      (``parsed`` vs ``unparsed``), which is the key diagnostic for the
      truncation/false-positive interaction.
    - Up to ``n_samples`` example rows (or all rows when ``n_samples``
      is ``None`` or ``>= n``), each shown as begin and end snippets so
      truncated CoTs can be diagnosed by eye. When sampling, the rows
      are balanced between truncated and non-truncated where possible.

    Parameters
    ----------
    path : Path
        Path to a ``generations.jsonl`` file.
    n_samples : int or None
        Number of example rows to print. ``None`` means "all rows".
    sample_width : int
        Max chars per begin/end snippet.
    """
    rows = load_rows(path)
    n = len(rows)

    try:
        header = str(path.relative_to(ROOT))
    except ValueError:
        header = str(path)
    print("=" * 78)
    print(header)
    print("=" * 78)
    print(f"Rows: {n}")

    if n == 0:
        print("  (no rows to summarize)")
        return

    finish_counter = Counter(r.get("finish_reason", "<missing>") for r in rows)
    print("\nFinish reasons:")
    for line in _format_counter(finish_counter, n):
        print(line)

    parsed_counter: Counter = Counter()
    for r in rows:
        letter = r.get("parsed_letter")
        parsed_counter[letter if letter is not None else "None"] += 1
    print("\nParsed letters:")
    for line in _format_counter(parsed_counter, n):
        print(line)

    joint: Counter = Counter()
    for r in rows:
        fin = r.get("finish_reason", "<missing>")
        status = "unparsed" if r.get("parsed_letter") is None else "parsed"
        joint[(fin, status)] += 1
    print("\nfinish_reason x parse outcome:")
    for (fin, status), k in sorted(joint.items()):
        pct = 100.0 * k / n
        print(f"  {fin:<16} {status:<8} {k:>4d}  {pct:5.1f}%")

    if n_samples is None or n_samples >= n:
        show = list(rows)
        header_note = "all rows"
    else:
        truncated = [r for r in rows if r.get("finish_reason") == "max_new_tokens"]
        finished = [r for r in rows if r.get("finish_reason") != "max_new_tokens"]
        show = []
        half = max(1, n_samples // 2)
        show.extend(truncated[:half])
        show.extend(finished[: n_samples - len(show)])
        if len(show) < n_samples:
            show.extend(truncated[len(show) - n_samples :])
        show = show[:n_samples]
        header_note = f"up to {n_samples}, balanced truncated/finished"

    print(f"\nSample rows ({header_note}):")
    for i, r in enumerate(show, start=1):
        item_id = r.get("item_id", "?")
        family = r.get("inference_family", "?")
        validity = r.get("validity", "?")
        fin = r.get("finish_reason", "?")
        letter = r.get("parsed_letter")
        letter_str = f"({letter})" if letter else "None"
        print(
            f"  [{i}] {item_id}  family={family}  validity={validity}  "
            f"finish={fin}  parsed={letter_str}"
        )
        for line in _format_begin_end(r.get("generated_text", ""), sample_width):
            print(line)


def discover_default_paths() -> list[Path]:
    """
    Return every ``generations.jsonl`` under ``results/raw/`` (recursive).

    Returns
    -------
    list of Path
        Sorted by path string for determinism.
    """
    raw = RESULTS / "raw"
    if not raw.exists():
        return []
    return sorted(raw.rglob("generations.jsonl"))


def main() -> None:
    # The model outputs contain Greek letters (α, β). On Windows the
    # default stdout encoding is cp1252, which can't represent them and
    # would raise UnicodeEncodeError. Force UTF-8 for this script.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=(
            "Paths to generations.jsonl files. If omitted, every file "
            "matching results/raw/**/generations.jsonl is inspected."
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help=(
            "Number of example rows to print per file (default 4). "
            "Pass 0 or use --all to print every row."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Print every row (equivalent to --samples 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=200,
        help=(
            "Max characters per START / END snippet of each generation "
            "(default 200). When the text exceeds this length, both the "
            "first and last `width` characters are shown."
        ),
    )
    args = parser.parse_args()

    n_samples: int | None
    if args.all or args.samples == 0:
        n_samples = None
    else:
        n_samples = args.samples

    paths: list[Path] = args.paths or discover_default_paths()
    if not paths:
        print("No generations.jsonl files found under results/raw/.")
        return

    for i, p in enumerate(paths):
        if i > 0:
            print()
        summarize(p, n_samples=n_samples, sample_width=args.width)


if __name__ == "__main__":
    main()
