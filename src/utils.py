"""
src/utils.py

Small shared utilities:

- the single source of truth for *which* Phase-1 responses table downstream
  analyses should read (parser-only baseline vs human-adjudicated overlay;
  see ``docs/methodology_decisions.md``, 2026-06-09 entry);
- raw-results directory discovery and the one-directory-per-``model_id``
  guard, shared by the step-03 aggregator and the run-status diagnostic
  (see ``docs/methodology_decisions.md``, 2026-06-12 environment-policy
  entry, decision 3).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import (
    DEFAULT_REPLICATE,
    RESPONSES,
    RESPONSES_LABELED,
    ROOT,
    VISUAL_RESPONSES,
    VISUAL_RESPONSES_LABELED,
)


def display_path(path: Path) -> str:
    """
    Render a path relative to the project ROOT when possible, absolute otherwise.

    Used in the scripts' console output so a run log reads the same regardless of
    where the repository is checked out. Falls back to the absolute form for
    paths outside the repo (a user-supplied ``--smoke-dir``, for instance).

    Parameters
    ----------
    path : Path
        Any filesystem path.

    Returns
    -------
    str
        ROOT-relative path, or the absolute path when ``path`` is not under ROOT.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def responses_table_path(prefer_labeled: bool = True) -> Path:
    """
    Return the responses table path to read.

    Parameters
    ----------
    prefer_labeled : bool, default True
        When True and the human-labeled overlay exists, return it; otherwise
        return the parser-only baseline.

    Returns
    -------
    Path
        ``RESPONSES_LABELED`` if it exists and ``prefer_labeled``; else
        ``RESPONSES``.
    """
    if prefer_labeled and RESPONSES_LABELED.exists():
        return RESPONSES_LABELED
    return RESPONSES


def load_responses_table(prefer_labeled: bool = True) -> pd.DataFrame:
    """
    Load the current Phase-1 responses table (labeled overlay if present).

    Parameters
    ----------
    prefer_labeled : bool, default True
        See :func:`responses_table_path`.

    Returns
    -------
    pandas.DataFrame
        The responses table. Always carries an ``answer_source`` column: the
        parser-only baseline is normalised to ``answer_source = "parser"`` so
        callers can rely on the column regardless of which file was read.

    Raises
    ------
    FileNotFoundError
        If neither table exists.
    """
    path = responses_table_path(prefer_labeled=prefer_labeled)
    if not path.exists():
        raise FileNotFoundError(
            f"No responses table found at {path}. Run "
            "`python -m src.03_compute_phase1_responses` first."
        )
    df = pd.read_csv(path, encoding="utf-8")
    if "answer_source" not in df.columns:
        df["answer_source"] = "parser"
    return df


def visual_responses_table_path(prefer_labeled: bool = True) -> Path:
    """
    Return the Phase-2b (Exp 4) vision responses table path to read.

    The vision analog of :func:`responses_table_path`: the parser-only
    ``exp4_visual_responses.csv`` is the reproducible baseline; the labeled
    overlay (``exp4_visual_responses_labeled.csv``, written by
    ``13c_apply_human_labels_visual``) carries the human parse-audit
    corrections. See ``docs/methodology_decisions.md`` (2026-06-22
    vision-labeling entry).

    Parameters
    ----------
    prefer_labeled : bool, default True
        When True and the labeled overlay exists, return it; otherwise the
        parser-only baseline.

    Returns
    -------
    Path
        ``VISUAL_RESPONSES_LABELED`` if it exists and ``prefer_labeled``;
        else ``VISUAL_RESPONSES``.
    """
    if prefer_labeled and VISUAL_RESPONSES_LABELED.exists():
        return VISUAL_RESPONSES_LABELED
    return VISUAL_RESPONSES


def load_visual_responses_table(prefer_labeled: bool = True) -> pd.DataFrame:
    """
    Load the current Phase-2b vision responses table (labeled overlay if present).

    Parameters
    ----------
    prefer_labeled : bool, default True
        See :func:`visual_responses_table_path`.

    Returns
    -------
    pandas.DataFrame
        The vision responses table. Always carries an ``answer_source``
        column: the parser-only baseline is normalised to
        ``answer_source = "parser"`` so callers can rely on the column
        regardless of which file was read.

    Raises
    ------
    FileNotFoundError
        If neither table exists.
    """
    path = visual_responses_table_path(prefer_labeled=prefer_labeled)
    if not path.exists():
        raise FileNotFoundError(
            f"No vision responses table found at {path}. Run "
            "`python -m src.13_compute_phase2b_visual_responses` first."
        )
    df = pd.read_csv(path, encoding="utf-8")
    if "answer_source" not in df.columns:
        df["answer_source"] = "parser"
    return df


def text_fingerprint(text: str) -> str:
    """
    Stable 16-hex-char fingerprint of a generated text (SHA-256 prefix).

    Ties a human parse-audit verdict to the **exact** generation it was
    made on: after a model re-run, the generated text for the same
    ``(model_id, item_id, variant)`` key can differ, and a verdict on the
    old text must not silently apply to the new one. The fingerprint is
    stored in the dashboard labels and in the responses table's
    regime-1 rows; ``03c_apply_human_labels`` applies a verdict only when
    they match. See ``docs/methodology_decisions.md`` (2026-06-12
    fingerprint amendment).

    Parameters
    ----------
    text : str
        The generation's ``generated_text`` (empty string allowed).

    Returns
    -------
    str
        First 16 hex chars of the SHA-256 of the UTF-8 encoded text.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    """
    Load a JSONL file as a list of dicts; empty list if the file is absent.

    Shared by the Phase-1 aggregator (``src/03_compute_phase1_responses.py``)
    and the reasoning-feature extractor (``src/16_extract_reasoning_features.py``)
    so both read the raw ``scores.jsonl`` / ``generations.jsonl`` identically.

    Parameters
    ----------
    path : Path
        A ``.jsonl`` file (one JSON object per non-blank line).

    Returns
    -------
    list of dict
        One dict per non-blank line; empty list when ``path`` does not exist.
    """
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _max_new_tokens_of(row: pd.Series) -> int:
    """Pull ``max_new_tokens`` out of the ``sampling_params`` payload.
    Defaults to 0 so a row without the field always loses to a row that has it."""
    sp = row.get("sampling_params")
    if not isinstance(sp, dict):
        return 0
    return int(sp.get("max_new_tokens", 0) or 0)


def dedupe_generations(gens: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per ``(item_id, variant, replicate)`` — the one with the
    largest ``max_new_tokens``; tie-broken by latest ``timestamp_utc``.

    Rationale: when ``--max-new-tokens`` was bumped between runs (256 → 512 →
    1024), the cache stores all variants as separate rows on purpose. Both the
    Phase-1 aggregator and the reasoning-feature extractor pick the most
    informative one, identically, so a featurised generation matches the row
    step 03 parsed (their ``gen_text_sha256`` align).

    ``replicate`` joined the key on 2026-07-17 (G-d). It is deliberately part of
    the *identity* of a row, not of the tie-break: replicates are repeat draws at
    the SAME budget, so they tie on ``_mnt`` and the timestamp tie-break would
    have silently kept the last one and dropped the rest — discarding paid draws
    and reporting a clean single row. Frames without the column read as
    ``DEFAULT_REPLICATE``, so every existing single-draw dataset dedupes exactly
    as it did before.

    Parameters
    ----------
    gens : pd.DataFrame
        Generation rows for one model, with ``variant`` already normalized
        (missing → ``"full"``). A missing ``replicate`` column is treated as all
        ``DEFAULT_REPLICATE``. Empty frames pass through unchanged.

    Returns
    -------
    pd.DataFrame
        One row per ``(item_id, variant, replicate)``, index reset.
    """
    if gens.empty:
        return gens
    gens = gens.copy()
    if "replicate" not in gens.columns:
        gens["replicate"] = DEFAULT_REPLICATE
    else:
        gens["replicate"] = (
            pd.to_numeric(gens["replicate"], errors="coerce")
            .fillna(DEFAULT_REPLICATE)
            .astype(int)
        )
    gens["_mnt"] = gens.apply(_max_new_tokens_of, axis=1)
    gens = gens.sort_values(
        ["item_id", "variant", "replicate", "_mnt", "timestamp_utc"],
        ascending=[True, True, True, False, False],
    )
    gens = gens.drop_duplicates(["item_id", "variant", "replicate"], keep="first")
    return gens.drop(columns=["_mnt"]).reset_index(drop=True)


def discover_model_dirs(root: Path) -> list[Path]:
    """
    Find every **direct** subdir of ``root`` that carries Phase-1 raw
    output — i.e. a ``scores.jsonl`` **or** a ``generations.jsonl``.

    The ``generations.jsonl``-or-``scores.jsonl`` union matters for
    generate-only backends. A hosted chat API (e.g. ``GeminiAdapter``)
    cannot score an arbitrary supplied continuation, so it raises
    ``LogprobUnavailableError`` and the runner produces **only** the
    regime-1 verbalized-FC ``generations.jsonl`` — no ``scores.jsonl``
    at all (see ``docs/methodology_decisions.md`` 2026-06-04 "Hosted
    Gemini backend: REGIME 1 ONLY"). Keying discovery on ``scores.jsonl``
    alone silently dropped such a model's directory, so its regime-1
    results never reached ``phase1_responses.csv``.

    Restricted to one level deep on purpose: Phase 2b (visual Exp 4)
    writes its own ``scores.jsonl`` / ``generations.jsonl`` under
    ``<model_slug>/exp4_visual/`` with a different column set
    (``prompt_blocks`` / ``image_*`` / no ``inference_family``).
    A recursive scan would mix the two and crash the Phase-1
    aggregator. Both globs below stay ``*/<file>`` (one level), so the
    nested ``exp4_visual/`` outputs are excluded by construction.

    Parameters
    ----------
    root : Path
        A results root, e.g. ``results/raw``.

    Returns
    -------
    list of Path
        Sorted model directories; empty when ``root`` does not exist.
    """
    if not root.exists():
        return []
    dirs = {p.parent for p in root.glob("*/scores.jsonl")}
    dirs |= {p.parent for p in root.glob("*/generations.jsonl")}
    return sorted(dirs)


def first_model_id(model_dir: Path) -> str | None:
    """
    Read the ``model_id`` of the first JSONL row in a model directory.

    ``scores.jsonl`` is consulted first, then ``generations.jsonl``
    (generate-only backends have no scores file). A directory holds
    exactly one model by the runner's construction, so the first row is
    representative.

    Parameters
    ----------
    model_dir : Path
        A directory discovered by :func:`discover_model_dirs`.

    Returns
    -------
    str or None
        The ``model_id``, or ``None`` when both files are absent/empty.
    """
    for filename in ("scores.jsonl", "generations.jsonl"):
        path = model_dir / filename
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    return json.loads(line).get("model_id")
    return None


def find_model_id_collisions(model_dirs: list[Path]) -> dict[str, list[Path]]:
    """
    Group model directories by ``model_id`` and return the collisions.

    Parameters
    ----------
    model_dirs : list of Path
        Directories discovered by :func:`discover_model_dirs`.

    Returns
    -------
    dict[str, list[Path]]
        ``{model_id: [dir, ...]}`` for every ``model_id`` carried by more
        than one directory; empty when all directories are distinct.
    """
    dirs_by_id: dict[str, list[Path]] = {}
    for model_dir in model_dirs:
        model_id = first_model_id(model_dir)
        if model_id is None:
            continue
        dirs_by_id.setdefault(model_id, []).append(model_dir)
    return {mid: dirs for mid, dirs in dirs_by_id.items() if len(dirs) > 1}


def assert_unique_model_ids(model_dirs: list[Path]) -> None:
    """
    Hard-error when two model directories carry the same ``model_id``.

    The step-03 aggregator dedups rows **within** a directory only, so
    two directories with the same ``model_id`` (e.g. ``Qwen--Qwen2.5-7B``
    and ``Qwen--Qwen2.5-7B_rerun``) would each emit a full set of rows
    under one model id and silently double-count that model in every
    downstream analysis. Exactly one directory per ``model_id`` is
    allowed under a results root — see ``docs/methodology_decisions.md``
    (2026-06-12 "Final-runs environment policy", decision 3).

    Parameters
    ----------
    model_dirs : list of Path
        Directories discovered by :func:`discover_model_dirs`.

    Raises
    ------
    ValueError
        Listing every colliding ``model_id`` and its directories.
    """
    collisions = find_model_id_collisions(model_dirs)
    if collisions:
        lines = [
            f"  {mid}: " + ", ".join(str(d) for d in dirs)
            for mid, dirs in sorted(collisions.items())
        ]
        raise ValueError(
            "Duplicate model_id across model directories — the aggregator "
            "dedups within a directory only, so these would double-count "
            "downstream. Keep exactly one directory per model_id under the "
            "results root (canonicalize per docs/methodology_decisions.md, "
            "2026-06-12 environment-policy entry):\n" + "\n".join(lines)
        )
