"""
src/42_consolidate_reasoning_taxonomy.py

Verify the analysts' taxonomy proposals against the traces they claim to
describe, then aggregate the surviving labels into prevalence and reliability
tables.

The verification gate is the point of this script
------------------------------------------------
A label produced by reading a trace is only evidence if the excerpt it cites is
really in that trace. Every ``evidence_quote`` is checked against the generation
whose ``gen_text_sha256`` the analyst recorded:

1. the ``trace_uid`` must be in the worklist ``src/41`` wrote;
2. the recorded fingerprint must equal the worklist's fingerprint for that uid
   (the ``src/03c`` staleness rule: a re-run that changed the text invalidates
   the label rather than silently re-attaching it to new bytes);
3. the fingerprint must resolve to a generation still on disk;
4. the quote must be a **literal substring** of that generation.

Rows that fail are **rejected, never repaired**, and counted in a census by
analyst and reason. A quote that matches only after collapsing runs of
whitespace is accepted but recorded as ``match_mode = "whitespace_normalized"``,
so a soft match is never mistaken for an exact one.

Verified rows carry the character offsets of the match, which is what lets the
dashboard highlight the exact span an analyst quoted.

What is deliberately not automated
----------------------------------
Merging near-synonymous class names is a judgment call, so it is an explicit
table (:data:`CLASS_ALIASES`) rather than a string-similarity heuristic. Every
entry was added by reading the proposals side by side, and the table as a whole
is one dated entry in ``docs/methodology_decisions.md``. The pre-merge name
survives on every row as ``class_as_written``, and the merge itself is emitted
as a ``class_alias`` block in the reliability table, so nothing about the
vocabulary is visible only in the source.

Provider summaries (``cot_condition = "native_effort"``) are reported in their
own block and never pooled with model-written traces, for the same reason
``src/16`` excludes them from the Reasoning Audit: the text is the provider's
summary of the reasoning, not the reasoning.

The audit export
----------------
``--audit-dir`` writes the review material a human needs to check the taxonomy
without opening the raw buckets: every verified quote shown inside a window of
the surrounding trace, grouped by class. The companion CSV carries empty
``verdict`` and ``audit_note`` columns; verdicts already filled in are read back
and carried forward on the next run, keyed on
``(trace_uid, class_as_written, evidence_start)``, so re-running this script
never discards review work.

Usage
-----
    python -m src.42_consolidate_reasoning_taxonomy
    python -m src.42_consolidate_reasoning_taxonomy --fail-on-rejects
    python -m src.42_consolidate_reasoning_taxonomy \
        --worklist data/processed/reasoning_taxonomy_worklist.csv

Inputs
------
    data/processed/reasoning_taxonomy_worklist*.csv      (one per src/41 tier)
    results/reasoning_taxonomy/proposals/*_labels.jsonl  (from the analysts)
    results/reasoning_taxonomy/proposals/*_labels.csv    (older analyst runs)
    the raw buckets the worklists cite in ``source_bucket``
    data/processed/reasoning_taxonomy_audit_sheet.csv    (previous verdicts)

Outputs
-------
    data/processed/reasoning_taxonomy_labels.csv
        Verified rows only, with ``evidence_start`` / ``evidence_end`` /
        ``match_mode`` and the trace's metadata joined on.
    results/tables/table45_reasoning_taxonomy_prevalence.csv
        Per class: prevalence in error vs control traces, overall and split by
        analyst family, condition and item class.
    results/tables/table46_reasoning_taxonomy_reliability.csv
        The rejection census, the alias table, the analyst panel, and Cohen's
        kappa on the double-read overlap subset with its n.
    results/reasoning_taxonomy/audit/audit_by_class.md
        Every verified quote in context, grouped by canonical class.
    data/processed/reasoning_taxonomy_audit_sheet.csv
        The same rows as a spreadsheet with empty verdict columns.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.config import (
    DATA_PROCESSED,
    REASONING_TAXONOMY_AUDIT,
    REASONING_TAXONOMY_AUDIT_SHEET,
    REASONING_TAXONOMY_LABELS,
    REASONING_TAXONOMY_PROPOSALS,
    REASONING_TAXONOMY_WORKLIST,
    ROOT,
    TABLES,
)
from src.utils import dedupe_generations, read_jsonl, text_fingerprint
from src.utils import display_path as _display


def _load_by_spec(stem: str, name: str):
    """Execute a digit-prefixed pipeline script and return the module."""
    path = ROOT / "src" / stem
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_s41 = _load_by_spec("41_build_reasoning_taxonomy_worklist.py", "taxonomy_worklist")
TIERS = _s41.TIERS
buckets_for = _s41.buckets_for
ROLE_ERROR = _s41.ROLE_ERROR
ROLE_CONTROL = _s41.ROLE_CONTROL
OVERLAP_FAMILY = _s41.OVERLAP_FAMILY

#: Glob that finds every tier's worklist. One file per tier by construction
#: (see src/41's module docstring), so consolidation is a concatenation.
WORKLIST_GLOB = f"{REASONING_TAXONOMY_WORKLIST.stem}*.csv"

DEFAULT_PREVALENCE = TABLES / "table45_reasoning_taxonomy_prevalence.csv"
DEFAULT_RELIABILITY = TABLES / "table46_reasoning_taxonomy_reliability.csv"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "trace_uid",
    "gen_text_sha256",
    "class",
    "subclass",
    "is_primary",
    "evidence_quote",
    "evidence_rank",
    "confidence",
    "analyst",
)

#: The eleven canonical classes. Named here rather than inferred from the values
#: of :data:`CLASS_ALIASES` so that a canonical class with no aliases (there are
#: several) is still declared, and so a typo in an alias target is caught by
#: :func:`check_alias_table` instead of silently minting a twelfth class.
CANONICAL_CLASSES: tuple[str, ...] = (
    "answer_trace_mismatch",
    "case_analysis",
    "commitment_oscillation",
    "coordinate",
    "counterexample_construction",
    "forward_derivation",
    "modal",
    "premise_relation_misclassification",
    "relation_semantics",
    "test_pragmatics",
    "unelaborated_commitment",
)

#: Controlled-vocabulary merges, ``{as_written: canonical}``.
#:
#: The 2026-07-31 analyst panel coined 38 distinct class names over 403 traces,
#: many of them the same behaviour under a different word: the panel ran one
#: bundle at a time and, by design, was never shown the other bundles' output,
#: so nothing stopped two analysts naming one pattern twice. That is what these
#: 27 entries repair. Each was decided by reading the evidence quotes of both
#: names side by side, not by string similarity; the full reasoning, including
#: the merges that were considered and refused, is the 2026-07-31 entry in
#: ``docs/methodology_decisions.md``.
#:
#: An alias renames, it never re-adjudicates a row. Where two names differ in
#: *degree* rather than in kind (a predicate ambiguity the model resolves versus
#: one it never settles) they are merged, because splitting them needs a per-row
#: judgment that a name-to-name table cannot make. Those splits are listed as
#: open work in ``docs/reasoning_taxonomy.md`` rather than pretended here.
CLASS_ALIASES: dict[str, str] = {
    # The answer is stated with no reasoning at all.
    "answer_only": "unelaborated_commitment",
    # The reasoning reaches one option and the recorded answer is another, or
    # the commitment is there but the parser did not recover it. Partly a
    # property of our parser rather than of the model; flagged as such.
    "format_noncompliance": "answer_trace_mismatch",
    # The answer turns on which reading of a geometric relation term the model
    # adopts (intersects-with-or-without-tangency, inside-as-strict-or-not,
    # circle-as-curve versus circle-as-disk, the direction of "outside").
    "boundary_relation_semantics": "relation_semantics",
    "predicate_interpretation": "relation_semantics",
    "predicate_semantics": "relation_semantics",
    "predicate_semantics_deliberation": "relation_semantics",
    "premise_reinterpretation": "relation_semantics",
    "semantic_ambiguity": "relation_semantics",
    "semantic_boundary_conflation": "relation_semantics",
    "term_disambiguation": "relation_semantics",
    # Derives the conclusion forward from the premises without building an
    # alternative configuration. Covers both argument types the panel saw:
    # containment transitivity and the continuity / Jordan-curve crossing
    # argument. They are separable, but only per row: the panel's own
    # "premise_chaining" rows contain both.
    "deductive_containment": "forward_derivation",
    "deductive_derivation": "forward_derivation",
    "direct_deduction": "forward_derivation",
    "premise_chaining": "forward_derivation",
    "topological_continuity": "forward_derivation",
    "topological_derivation": "forward_derivation",
    "topological_inference": "forward_derivation",
    "topological_relation_inference": "forward_derivation",
    # Enumerating the candidate configurations or the options and testing each.
    "option_elimination": "case_analysis",
    # Building a concrete configuration that satisfies the premises to show a
    # conclusion is not forced. "scaling_translation" is folded in on the
    # evidence: the panel found resizing only ever as a move for adjusting a
    # witness, never as an operation on a fixed diagram (see the negative-result
    # section of docs/reasoning_taxonomy.md).
    "scaling_translation": "counterexample_construction",
    "coordinate_instantiation": "coordinate",
    # Explicit possibility / necessity arbitration.
    "modal_arbitration": "modal",
    # A commitment is made and then reopened, often until the token limit.
    "oscillatory_nontermination": "commitment_oscillation",
    "unresolved_oscillation": "commitment_oscillation",
    # Answering from test-design conventions rather than from the geometry.
    "pragmatic_meta_inference": "test_pragmatics",
    "test_convention_appeal": "test_pragmatics",
    "test_taking_metareasoning": "test_pragmatics",
}


def check_alias_table(
    aliases: dict[str, str] = CLASS_ALIASES,
    canonical: Sequence[str] = CANONICAL_CLASSES,
) -> None:
    """
    Assert the alias table is well formed, at import time.

    Three failure modes, all silent if unchecked: a chain ``a -> b -> c``
    (resolution is a single dict lookup, so ``a`` would stop at ``b``), an alias
    pointing at a name that is not canonical (a typo mints a class nobody
    declared), and an alias whose *source* is also canonical (the same name
    would be both merged away and kept).

    Checked in that order so each raises on its own cause: a chain also violates
    the other two, and reporting it as a bad target would send the reader
    looking for a typo that is not there.

    Raises
    ------
    ValueError
        On any of the three.
    """
    canonical_set = set(canonical)
    chained = sorted(source for source, target in aliases.items() if target in aliases)
    if chained:
        raise ValueError(f"chained aliases (a -> b -> c) are not resolved: {chained}")
    bad_targets = sorted({t for t in aliases.values() if t not in canonical_set})
    if bad_targets:
        raise ValueError(
            f"CLASS_ALIASES targets that are not in CANONICAL_CLASSES: {bad_targets}"
        )
    both = sorted(set(aliases) & canonical_set)
    if both:
        raise ValueError(f"names that are both an alias source and canonical: {both}")


check_alias_table()

#: The condition whose text is a provider summary rather than a model trace.
PROVIDER_SUMMARY_CONDITION = "native_effort"

REJECT_REASONS: tuple[str, ...] = (
    "unknown_trace_uid",
    "fingerprint_mismatch",
    "trace_not_found",
    "empty_quote",
    "quote_not_found",
    "missing_column",
)

_WHITESPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def default_worklists(directory: Path = DATA_PROCESSED) -> list[Path]:
    """Every tier worklist ``src/41`` has written, in a stable order."""
    return sorted(directory.glob(WORKLIST_GLOB))


def load_worklists(paths: Sequence[Path]) -> pd.DataFrame:
    """
    Concatenate the tier worklists into one selection frame.

    Parameters
    ----------
    paths : sequence of Path
        One file per tier. Reading them together is what lets a single
        consolidation cover both the frontier and the open-weights panels.

    Returns
    -------
    pd.DataFrame
        The union, with a ``tier`` column on every row.

    Notes
    -----
    A ``trace_uid`` appearing in two worklists is an error, not a duplicate to
    drop: the uid is a hash of ``(model, item, condition, replicate)``, so a
    collision across tiers means the same draw was selected twice and its labels
    would be double-counted in every prevalence denominator.

    Worklists written before the ``tier`` column existed get it back-filled from
    the tier whose registered buckets cover their ``source_bucket`` values.
    Unmatched files are marked ``"unknown"`` rather than guessed from the file
    name, which would be a claim about provenance the file does not make.

    Raises
    ------
    ValueError
        If no file was found, or if a ``trace_uid`` appears in more than one.
    """
    if not paths:
        raise ValueError(f"no worklist matching {WORKLIST_GLOB!r}; run src/41 first.")
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path, encoding="utf-8")
        frame["worklist_file"] = path.name
        if "tier" not in frame.columns:
            frame["tier"] = _infer_tier(
                set(frame.get("source_bucket", pd.Series(dtype=str)))
            )
        frames.append(frame)
    worklist = pd.concat(frames, ignore_index=True)
    duplicated = worklist.loc[worklist["trace_uid"].duplicated(), "trace_uid"]
    if not duplicated.empty:
        raise ValueError(
            f"{duplicated.nunique()} trace_uid(s) appear in more than one worklist "
            f"(e.g. {sorted(set(duplicated))[:3]}); tiers must not overlap or every "
            "prevalence denominator double-counts them."
        )
    return worklist


def _infer_tier(bucket_names: set[str]) -> str:
    """The tier whose registered buckets cover ``bucket_names``, else 'unknown'."""
    for name, tier in TIERS.items():
        if bucket_names and bucket_names <= {path.name for path in tier.buckets}:
            return name
    return "unknown"


def load_trace_texts(buckets: Sequence[Path]) -> dict[str, str]:
    """
    ``{gen_text_sha256: generated_text}`` over the given raw buckets.

    Deliberately lean: it fingerprints and indexes, it does not re-parse. The
    fingerprint function is the same one ``src/03`` and ``src/41`` use, so the
    keys line up with the worklist by construction.

    The caller passes only the buckets the worklists actually cite. Scanning
    every registered bucket instead would read ~7 M words of open-weights
    generations even for a frontier-only consolidation.
    """
    texts: dict[str, str] = {}
    for bucket in buckets:
        if not bucket.exists():
            continue
        for model_dir in sorted(p for p in bucket.iterdir() if p.is_dir()):
            path = model_dir / "generations.jsonl"
            if not path.exists():
                continue
            gens = pd.DataFrame(list(read_jsonl(path)))
            if gens.empty:
                continue
            if "variant" not in gens.columns:
                gens["variant"] = "full"
            gens["variant"] = gens["variant"].fillna("full")
            for text in dedupe_generations(gens)["generated_text"].fillna(""):
                texts[text_fingerprint(text)] = text
    return texts


def load_proposals(proposals_dir: Path) -> pd.DataFrame:
    """
    Concatenate every ``*_labels.csv`` or ``*_labels.jsonl`` an analyst wrote.

    Both formats carry the same fields. JSONL is the preferred one because an
    analyst can emit it with a single write: quotes are the whole point of this
    pass and JSON string escaping is unambiguous, whereas hand-writing CSV whose
    cells contain commas, apostrophes and double quotes is fiddly enough that the
    2026-07-29 analysts wrote throwaway ``csv.writer`` scripts to do it, at
    output-token cost, instead of writing the file directly.

    Files missing a required column are not silently dropped: the file name and
    the missing columns are recorded as ``missing_column`` rejections so an
    analyst that wrote a malformed file shows up in the census.
    """
    frames: list[pd.DataFrame] = []
    paths = sorted(
        [*proposals_dir.glob("*_labels.csv"), *proposals_dir.glob("*_labels.jsonl")],
        key=lambda p: p.name,
    )
    stems_seen: dict[str, Path] = {}
    for path in paths:
        stem = path.name.rsplit("_labels.", 1)[0]
        if stem in stems_seen:
            raise ValueError(
                f"analyst {stem!r} wrote both {stems_seen[stem].name} and "
                f"{path.name}; keep one so rows are not counted twice."
            )
        stems_seen[stem] = path
        if path.suffix == ".jsonl":
            frame = pd.DataFrame(list(read_jsonl(path)))
        else:
            frame = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
        frame["source_file"] = path.name
        # Files from before 2026-07-30 predate the column. They are recorded as
        # "unknown" rather than back-filled from the run date: which model wrote a
        # file is a property of the file, and guessing it would put an unverifiable
        # value in a column whose whole job is to expose a confound.
        if "analyst_model" not in frame.columns:
            frame["analyst_model"] = "unknown"
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            frame["_missing_columns"] = ";".join(missing)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=[*REQUIRED_COLUMNS, "analyst_model", "source_file"])
    return pd.concat(frames, ignore_index=True).fillna({"analyst_model": "unknown"})


def normalize_class_name(name: object) -> str:
    """
    Canonical form of a class label: lower_snake_case, alias-resolved.

    Casing, spaces and hyphens are normalised mechanically because they carry no
    meaning; genuine synonyms are resolved only through :data:`CLASS_ALIASES`.
    """
    slug = _WHITESPACE.sub("_", str(name).strip().lower())
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    return CLASS_ALIASES.get(slug, slug)


# --------------------------------------------------------------------------- #
# The evidence gate
# --------------------------------------------------------------------------- #
def locate_quote(quote: str, text: str) -> tuple[int, int, str] | None:
    """
    Find an evidence quote inside a trace.

    Parameters
    ----------
    quote : str
        The analyst's excerpt.
    text : str
        The full generation the analyst claims to have read.

    Returns
    -------
    tuple or None
        ``(start, end, match_mode)`` with ``match_mode`` in
        ``{"exact", "whitespace_normalized"}``, or None if the quote is not in
        the trace under either reading.

    Notes
    -----
    The whitespace-normalised pass exists because a quote copied across a line
    wrap loses the newline; it is an accepted match but a *labelled* one, so a
    soft match is never reported as an exact one. Offsets from the normalised
    pass are mapped back to the original string so the dashboard can still
    highlight the real span.
    """
    if not quote:
        return None
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote), "exact"

    collapsed_quote = _WHITESPACE.sub(" ", quote).strip()
    if not collapsed_quote:
        return None
    # Map each character of the collapsed text back to its index in the original.
    positions: list[int] = []
    collapsed_chars: list[str] = []
    previous_was_space = True
    for index, char in enumerate(text):
        if char.isspace():
            if previous_was_space:
                continue
            collapsed_chars.append(" ")
            positions.append(index)
            previous_was_space = True
        else:
            collapsed_chars.append(char)
            positions.append(index)
            previous_was_space = False
    collapsed_text = "".join(collapsed_chars)
    found = collapsed_text.find(collapsed_quote)
    if found < 0:
        return None
    end_index = found + len(collapsed_quote) - 1
    return positions[found], positions[end_index] + 1, "whitespace_normalized"


def verify_labels(
    proposals: pd.DataFrame, worklist: pd.DataFrame, texts: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the proposals into verified rows and rejections.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        ``(verified, rejected)``. ``verified`` carries ``evidence_start``,
        ``evidence_end``, ``match_mode`` and the worklist's trace metadata;
        ``rejected`` carries ``reject_reason`` and enough of the original row to
        find it in the analyst's file.
    """
    fingerprint_of = dict(zip(worklist["trace_uid"], worklist["gen_text_sha256"]))
    verified_rows: list[dict] = []
    rejected_rows: list[dict] = []

    for row in proposals.to_dict("records"):
        base = {
            "analyst": row.get("analyst"),
            "source_file": row.get("source_file"),
            "trace_uid": row.get("trace_uid"),
            "class": row.get("class"),
            "evidence_quote": row.get("evidence_quote"),
        }
        if row.get("_missing_columns"):
            rejected_rows.append(
                {
                    **base,
                    "reject_reason": "missing_column",
                    "detail": row["_missing_columns"],
                }
            )
            continue
        uid = str(row["trace_uid"]).strip()
        if uid not in fingerprint_of:
            rejected_rows.append(
                {**base, "reject_reason": "unknown_trace_uid", "detail": uid}
            )
            continue
        claimed = str(row["gen_text_sha256"]).strip()
        expected = str(fingerprint_of[uid])
        if claimed != expected:
            rejected_rows.append(
                {
                    **base,
                    "reject_reason": "fingerprint_mismatch",
                    "detail": f"claimed {claimed}, worklist {expected}",
                }
            )
            continue
        text = texts.get(expected)
        if text is None:
            rejected_rows.append(
                {**base, "reject_reason": "trace_not_found", "detail": expected}
            )
            continue
        quote = str(row["evidence_quote"])
        if not quote.strip():
            rejected_rows.append({**base, "reject_reason": "empty_quote", "detail": ""})
            continue
        located = locate_quote(quote, text)
        if located is None:
            rejected_rows.append(
                {**base, "reject_reason": "quote_not_found", "detail": quote[:120]}
            )
            continue
        start, end, mode = located
        verified_rows.append(
            {
                **{k: v for k, v in row.items() if not k.startswith("_")},
                "class": normalize_class_name(row["class"]),
                "class_as_written": row["class"],
                "subclass": normalize_class_name(row.get("subclass", "")),
                "is_primary": str(row.get("is_primary", "")).strip().lower()
                in ("true", "1", "yes"),
                "evidence_start": start,
                "evidence_end": end,
                "evidence_len": end - start,
                "match_mode": mode,
            }
        )

    verified = pd.DataFrame(verified_rows)
    if not verified.empty:
        meta_cols = [
            "trace_uid",
            "tier",
            "role",
            "analyst_family",
            "model_id",
            "item_id",
            "cot_condition",
            "item_class",
            "inference_family",
            "outcome",
            "lure_type",
            "is_provider_summary",
            "in_overlap",
            "word_len",
            "finish_reason",
            "truncated",
        ]
        keep = [c for c in meta_cols if c in worklist.columns]
        verified = verified.merge(worklist[keep], on="trace_uid", how="left")
    return verified, pd.DataFrame(rejected_rows)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _primary_labels(verified: pd.DataFrame) -> pd.DataFrame:
    """One row per (analyst, trace): its primary class."""
    primary = verified[verified["is_primary"]]
    return primary.drop_duplicates(["analyst", "trace_uid"])


def prevalence_table(verified: pd.DataFrame) -> pd.DataFrame:
    """
    Per class, the share of traces carrying it in errors vs in controls.

    The denominator is *traces*, not label rows, so a class quoted three times in
    one trace still counts once. ``diagnosticity`` is the error share minus the
    control share: positive means the class is more common when the model is
    wrong. Provider-summary rows are emitted as their own ``row_type`` and are
    excluded from the model-trace blocks.
    """
    if verified.empty:
        return pd.DataFrame()
    labelled = verified.drop_duplicates(["trace_uid", "class"])
    rows: list[dict] = []
    for row_type, cell in (
        (
            "model_trace",
            labelled[labelled["cot_condition"] != PROVIDER_SUMMARY_CONDITION],
        ),
        (
            "provider_summary",
            labelled[labelled["cot_condition"] == PROVIDER_SUMMARY_CONDITION],
        ),
    ):
        if cell.empty:
            continue
        traces = cell.drop_duplicates("trace_uid")
        rows += _prevalence_rows(cell, traces, row_type, "ALL", "ALL")
        for cot, by_cot in cell.groupby("cot_condition"):
            rows += _prevalence_rows(
                by_cot, by_cot.drop_duplicates("trace_uid"), row_type, cot, "ALL"
            )
        for item_class, by_class in cell.groupby("item_class"):
            rows += _prevalence_rows(
                by_class,
                by_class.drop_duplicates("trace_uid"),
                row_type,
                "ALL",
                item_class,
            )
    return pd.DataFrame(rows)


def _prevalence_rows(
    cell: pd.DataFrame, traces: pd.DataFrame, row_type: str, cot: str, item_class: str
) -> list[dict]:
    """Prevalence of every class in one facet, error vs control."""
    n_error = int((traces["role"] == ROLE_ERROR).sum())
    n_control = int((traces["role"] == ROLE_CONTROL).sum())
    rows: list[dict] = []
    for class_name, class_cell in cell.groupby("class"):
        hit_error = int((class_cell["role"] == ROLE_ERROR).sum())
        hit_control = int((class_cell["role"] == ROLE_CONTROL).sum())
        share_error = hit_error / n_error if n_error else float("nan")
        share_control = hit_control / n_control if n_control else float("nan")
        rows.append(
            {
                "row_type": row_type,
                "cot_condition": cot,
                "item_class": item_class,
                "class": class_name,
                "n_error_traces": n_error,
                "n_control_traces": n_control,
                "n_error_with_class": hit_error,
                "n_control_with_class": hit_control,
                "share_error": share_error,
                "share_control": share_control,
                "diagnosticity": share_error - share_control,
                "n_models": int(class_cell["model_id"].nunique()),
                "n_analysts": int(class_cell["analyst"].nunique()),
            }
        )
    return rows


def cohens_kappa(first: list[str], second: list[str]) -> float:
    """
    Cohen's kappa for two raters over the same items, nominal categories.

    Returns ``nan`` for fewer than two items. Returns 1.0 when the raters agree
    everywhere *and* used more than one category; perfect agreement on a single
    category leaves kappa undefined (expected agreement is 1) and returns nan,
    which is the honest answer rather than a flattering 1.0.
    """
    if len(first) != len(second):
        raise ValueError("rater vectors must be the same length")
    n = len(first)
    if n < 2:
        return float("nan")
    observed = sum(a == b for a, b in zip(first, second)) / n
    categories = set(first) | set(second)
    expected = sum((first.count(c) / n) * (second.count(c) / n) for c in categories)
    if expected >= 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def reliability_table(
    verified: pd.DataFrame, rejected: pd.DataFrame, proposals: pd.DataFrame
) -> pd.DataFrame:
    """
    The rejection census plus inter-analyst agreement on the overlap subset.

    Five blocks: ``rejection_census`` (per analyst and reason, with the
    analyst's total submitted rows so a rate is computable), ``analyst_panel``
    (which model did the labelling, because the panel is not single-model since
    2026-07-30 and prevalence differences between families are confounded with
    it), ``class_alias`` (which written name was folded into which canonical
    class, and how many rows and analysts that moved), ``match_mode`` (how many
    verified quotes needed the whitespace-normalised pass), and
    ``inter_analyst_agreement`` (Cohen's kappa on the primary class over the
    traces both analysts labelled, with its n).

    The alias block matters as much as the census: prevalence is computed on
    canonical classes, so a reader who only sees table45 cannot tell whether a
    class is one behaviour the panel named once or four behaviours a merge
    fused. The block makes every merge countable from the tracked output.
    """
    rows: list[dict] = []
    submitted = (
        proposals.groupby("analyst").size()
        if not proposals.empty
        else pd.Series(dtype=int)
    )
    if not proposals.empty and "analyst_model" in proposals.columns:
        for (analyst, model), cell in proposals.groupby(["analyst", "analyst_model"]):
            rows.append(
                {
                    "row_type": "analyst_panel",
                    "analyst": analyst,
                    "analyst_model": model,
                    "n_submitted": int(len(cell)),
                }
            )
    if not rejected.empty:
        for (analyst, reason), cell in rejected.groupby(["analyst", "reject_reason"]):
            rows.append(
                {
                    "row_type": "rejection_census",
                    "analyst": analyst,
                    "reject_reason": reason,
                    "n_rejected": int(len(cell)),
                    "n_submitted": int(submitted.get(analyst, 0)),
                    "example": str(cell.iloc[0].get("detail", ""))[:120],
                }
            )
    if not verified.empty:
        rows += _alias_rows(verified)
        for mode, cell in verified.groupby("match_mode"):
            rows.append(
                {
                    "row_type": "match_mode",
                    "match_mode": mode,
                    "n_rows": int(len(cell)),
                    "share_of_verified": float(len(cell) / len(verified)),
                }
            )
        rows += _agreement_rows(verified)
    return pd.DataFrame(rows)


def _alias_rows(verified: pd.DataFrame) -> list[dict]:
    """
    One row per written class name: what it became, and how much moved.

    ``was_merged`` is False for a name that is already canonical, so the block
    doubles as the inventory of the vocabulary the panel actually produced.
    """
    if "class_as_written" not in verified.columns:
        return []
    written = verified["class_as_written"].map(
        lambda name: _WHITESPACE.sub("_", str(name).strip().lower())
    )
    written = written.map(lambda slug: re.sub(r"[^a-z0-9]+", "_", slug).strip("_"))
    rows: list[dict] = []
    for name, cell in verified.assign(_written=written).groupby("_written"):
        canonical = CLASS_ALIASES.get(name, name)
        rows.append(
            {
                "row_type": "class_alias",
                "class_as_written": name,
                "class": canonical,
                "was_merged": name != canonical,
                "n_rows": int(len(cell)),
                "n_traces": int(cell["trace_uid"].nunique()),
                "n_analysts": int(cell["analyst"].nunique()),
            }
        )
    return sorted(rows, key=lambda row: (row["class"], -row["n_rows"]))


def _agreement_rows(verified: pd.DataFrame) -> list[dict]:
    """
    Cohen's kappa between each pair of analysts that labelled shared traces.

    ``comparison`` separates the two things a kappa here can mean. ``within_model``
    is coding-scheme reliability, which is what the overlap subset was built for.
    ``cross_model`` is the analyst-model effect, obtained by having a second model
    re-label a bundle a first model already did; it is not a reliability estimate
    for the scheme and must not be pooled with the within-model one.
    """
    primary = _primary_labels(verified)
    rows: list[dict] = []
    model_of = (
        dict(zip(primary["analyst"].astype(str), primary["analyst_model"].astype(str)))
        if "analyst_model" in primary.columns
        else {}
    )
    analysts = sorted(primary["analyst"].astype(str).unique())
    for i, first in enumerate(analysts):
        for second in analysts[i + 1 :]:
            left = primary[primary["analyst"].astype(str) == first]
            right = primary[primary["analyst"].astype(str) == second]
            shared = sorted(set(left["trace_uid"]) & set(right["trace_uid"]))
            if len(shared) < 2:
                continue
            left_map = dict(zip(left["trace_uid"], left["class"]))
            right_map = dict(zip(right["trace_uid"], right["class"]))
            a = [left_map[uid] for uid in shared]
            b = [right_map[uid] for uid in shared]
            left_model = model_of.get(first, "unknown")
            right_model = model_of.get(second, "unknown")
            rows.append(
                {
                    "row_type": "inter_analyst_agreement",
                    "analyst": first,
                    "analyst_b": second,
                    "analyst_model": left_model,
                    "analyst_model_b": right_model,
                    "comparison": (
                        "within_model" if left_model == right_model else "cross_model"
                    ),
                    "n_shared_traces": len(shared),
                    "raw_agreement": sum(x == y for x, y in zip(a, b)) / len(shared),
                    "cohens_kappa": cohens_kappa(a, b),
                    "n_classes_used": len(set(a) | set(b)),
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# The audit export
# --------------------------------------------------------------------------- #
#: Characters of surrounding trace shown either side of a quote. Wide enough to
#: recover the sentence a quote was lifted from (which is what decides whether
#: the label is right), narrow enough that the export stays a reviewable
#: document rather than a second copy of the bundles.
AUDIT_CONTEXT_CHARS = 320

#: Columns the reviewer fills in. Preserved across re-runs; see
#: :func:`build_audit_sheet`.
AUDIT_VERDICT_COLUMNS: tuple[str, ...] = ("verdict", "audit_note")

AUDIT_SHEET_KEYS: tuple[str, ...] = ("trace_uid", "class_as_written", "evidence_start")

AUDIT_SHEET_COLUMNS: tuple[str, ...] = (
    "class",
    "class_as_written",
    "subclass",
    "is_primary",
    "confidence",
    "tier",
    "role",
    "outcome",
    "model_id",
    "cot_condition",
    "item_id",
    "item_class",
    "inference_family",
    "analyst",
    "analyst_model",
    "match_mode",
    "evidence_start",
    "evidence_end",
    "trace_uid",
    "context_before",
    "evidence_quote",
    "context_after",
    "note",
)


def quote_in_context(
    text: str, start: int, end: int, window: int = AUDIT_CONTEXT_CHARS
) -> tuple[str, str]:
    """
    The trace text either side of a verified quote, whitespace collapsed.

    Collapsing runs of whitespace is safe here and only here: the audit export
    is for reading, not for matching, and the offsets that *do* have to survive
    are carried in their own columns.
    """
    before = _WHITESPACE.sub(" ", text[max(0, start - window) : start]).strip()
    after = _WHITESPACE.sub(" ", text[end : end + window]).strip()
    return before, after


def build_audit_sheet(
    verified: pd.DataFrame,
    texts: dict[str, str],
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    One reviewable row per verified label, with any earlier verdicts restored.

    Parameters
    ----------
    verified : pd.DataFrame
        Output of :func:`verify_labels`.
    texts : dict
        ``{gen_text_sha256: generated_text}``, for the context windows.
    previous : pd.DataFrame or None
        A previously written sheet. Its ``verdict`` / ``audit_note`` cells are
        joined back on ``AUDIT_SHEET_KEYS``.

    Returns
    -------
    pd.DataFrame
        Sorted by class then trace, so a reviewer reads one class at a time.

    Notes
    -----
    Carrying verdicts forward is the whole reason this is a function and not a
    ``to_csv``. Re-running the consolidation after adding one analyst file would
    otherwise blank every verdict already recorded, which makes the review
    unrepeatable and, in practice, makes it not happen.
    """
    if verified.empty:
        return pd.DataFrame(columns=[*AUDIT_SHEET_COLUMNS, *AUDIT_VERDICT_COLUMNS])
    rows: list[dict] = []
    for row in verified.to_dict("records"):
        text = texts.get(str(row.get("gen_text_sha256")), "")
        before, after = quote_in_context(
            text, int(row["evidence_start"]), int(row["evidence_end"])
        )
        rows.append(
            {
                **{column: row.get(column, "") for column in AUDIT_SHEET_COLUMNS},
                "context_before": before,
                "context_after": after,
            }
        )
    sheet = pd.DataFrame(rows, columns=list(AUDIT_SHEET_COLUMNS))
    for column in AUDIT_VERDICT_COLUMNS:
        sheet[column] = ""
    sheet = _restore_verdicts(sheet, previous)
    return sheet.sort_values(
        ["class", "trace_uid", "evidence_start"], kind="stable"
    ).reset_index(drop=True)


def _restore_verdicts(
    sheet: pd.DataFrame, previous: pd.DataFrame | None
) -> pd.DataFrame:
    """Copy non-empty verdict cells from a previous sheet onto the new one."""
    if previous is None or previous.empty:
        return sheet
    missing = [
        c
        for c in (*AUDIT_SHEET_KEYS, *AUDIT_VERDICT_COLUMNS)
        if c not in previous.columns
    ]
    if missing:
        raise ValueError(
            f"previous audit sheet is missing {missing}; refusing to guess which "
            "verdict belongs to which row."
        )
    keys = list(AUDIT_SHEET_KEYS)
    old = previous[[*keys, *AUDIT_VERDICT_COLUMNS]].copy()
    for frame in (sheet, old):
        for key in keys:
            frame[key] = frame[key].astype(str)
    old = old.drop_duplicates(keys, keep="last")
    merged = sheet.merge(old, on=keys, how="left", suffixes=("", "_previous"))
    for column in AUDIT_VERDICT_COLUMNS:
        carried = merged[f"{column}_previous"].fillna("").astype(str)
        merged[column] = merged[column].where(merged[column].str.strip() != "", carried)
    return merged.drop(columns=[f"{c}_previous" for c in AUDIT_VERDICT_COLUMNS])


def write_audit_markdown(sheet: pd.DataFrame, path: Path) -> None:
    """
    The audit sheet as one readable document, grouped by canonical class.

    Each quote is shown with the surrounding trace so the reviewer can judge the
    label without opening ``results/raw-*``. The pre-merge name is printed on
    every entry, so a class that only exists because of a merge is obvious from
    the page rather than only from the alias table.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Reasoning taxonomy: evidence audit",
        "",
        "Generated by `src/42_consolidate_reasoning_taxonomy.py`. Every excerpt "
        "below passed the evidence gate, meaning it is a literal substring of "
        "the trace carrying the recorded `gen_text_sha256`. What the gate does "
        "*not* check is whether the excerpt supports the class it was filed "
        "under. That is what this document is for.",
        "",
        "Verdicts go in `data/processed/reasoning_taxonomy_audit_sheet.csv`, "
        "which has the same rows; they are carried forward on re-runs.",
        "",
    ]
    if sheet.empty:
        lines.append("_No verified labels._")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    order = (
        sheet.groupby("class")["trace_uid"].nunique().sort_values(ascending=False).index
    )
    for class_name in order:
        cell = sheet[sheet["class"] == class_name]
        written = sorted(set(cell["class_as_written"].astype(str)))
        lines += [
            f"## {class_name}",
            "",
            f"{cell['trace_uid'].nunique()} traces · {len(cell)} quotes · "
            f"analysts: {', '.join(sorted(set(cell['analyst'].astype(str))))}",
            "",
            f"Written as: {', '.join(written)}",
            "",
        ]
        for row in cell.to_dict("records"):
            lines += _audit_entry(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _audit_entry(row: dict) -> list[str]:
    """One quote-in-context block."""
    flags = "primary" if row.get("is_primary") else "secondary"
    subclass = str(row.get("subclass") or "").strip()
    return [
        f"### `{row['trace_uid']}` · {row['model_id']} · {row['cot_condition']} · "
        f"{row['role']} ({row['outcome']})",
        "",
        f"- {flags} · written `{row['class_as_written']}`"
        + (f" · subclass `{subclass}`" if subclass else "")
        + f" · analyst `{row['analyst']}` · confidence `{row.get('confidence', '')}`",
        f"- item `{row['item_id']}` · {row['item_class']} · {row['inference_family']}",
        "",
        f"> ...{row['context_before']} **[{row['evidence_quote']}]** "
        f"{row['context_after']}...",
        "",
    ] + (
        [f"Analyst note: {row['note']}", ""]
        if str(row.get("note") or "").strip()
        else []
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worklist",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "Tier worklists to consolidate. Defaults to every "
            f"{WORKLIST_GLOB} under data/processed/."
        ),
    )
    parser.add_argument("--proposals", type=Path, default=REASONING_TAXONOMY_PROPOSALS)
    parser.add_argument("--labels-out", type=Path, default=REASONING_TAXONOMY_LABELS)
    parser.add_argument("--prevalence-out", type=Path, default=DEFAULT_PREVALENCE)
    parser.add_argument("--reliability-out", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--audit-dir", type=Path, default=REASONING_TAXONOMY_AUDIT)
    parser.add_argument(
        "--audit-sheet", type=Path, default=REASONING_TAXONOMY_AUDIT_SHEET
    )
    parser.add_argument(
        "--fail-on-rejects",
        action="store_true",
        help=(
            "Exit non-zero if any label failed the evidence gate. Use once the "
            "analysts' output is expected to be clean, so a regression in the "
            "quoting discipline breaks the run instead of shrinking a table."
        ),
    )
    args = parser.parse_args()

    worklist = load_worklists(args.worklist or default_worklists())
    proposals = load_proposals(args.proposals)
    if proposals.empty:
        raise RuntimeError(
            f"No *_labels.csv under {_display(args.proposals)}; run the analysts first."
        )
    buckets = buckets_for(worklist["source_bucket"].astype(str))
    texts = load_trace_texts(list(buckets))
    verified, rejected = verify_labels(proposals, worklist, texts)

    args.labels_out.parent.mkdir(parents=True, exist_ok=True)
    verified.to_csv(args.labels_out, index=False, encoding="utf-8")
    prevalence = prevalence_table(verified)
    reliability = reliability_table(verified, rejected, proposals)
    for path, table in (
        (args.prevalence_out, prevalence),
        (args.reliability_out, reliability),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, encoding="utf-8")

    previous = (
        pd.read_csv(args.audit_sheet, encoding="utf-8", keep_default_na=False)
        if args.audit_sheet.exists()
        else None
    )
    sheet = build_audit_sheet(verified, texts, previous=previous)
    args.audit_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.audit_sheet, index=False, encoding="utf-8")
    write_audit_markdown(sheet, args.audit_dir / "audit_by_class.md")

    tiers = ", ".join(sorted(set(worklist["tier"].astype(str))))
    print(
        f"Worklists            : {len(args.worklist or default_worklists())} ({tiers})"
    )
    print(f"Worklist traces      : {len(worklist)}")
    print(f"Submitted label rows : {len(proposals)}")
    print(f"Verified             : {len(verified)}")
    print(f"Rejected             : {len(rejected)}")
    print(f"Wrote {_display(args.labels_out)}")
    print(f"Wrote {_display(args.prevalence_out)} ({len(prevalence)} rows)")
    print(f"Wrote {_display(args.reliability_out)} ({len(reliability)} rows)")
    print(f"Wrote {_display(args.audit_dir / 'audit_by_class.md')}")
    carried = (
        int((sheet[list(AUDIT_VERDICT_COLUMNS)].astype(str) != "").any(axis=1).sum())
        if not sheet.empty
        else 0
    )
    print(
        f"Wrote {_display(args.audit_sheet)} ({len(sheet)} rows, "
        f"{carried} with a verdict carried forward)"
    )
    if not rejected.empty:
        print("\nrejections by reason:")
        print(rejected["reject_reason"].value_counts().to_string())
    if not verified.empty:
        covered = verified["trace_uid"].nunique()
        total = int((worklist["role"] == ROLE_ERROR).sum()) + int(
            (worklist["role"] == ROLE_CONTROL).sum()
        )
        print(f"\ntraces with at least one verified label: {covered} of {total}")
        print("\nprimary-class counts (after the CLASS_ALIASES merge):")
        print(_primary_labels(verified)["class"].value_counts().to_string())
        merged = [row for row in _alias_rows(verified) if row["was_merged"]]
        print(
            f"\nvocabulary: {verified['class'].nunique()} canonical classes from "
            f"{verified['class_as_written'].nunique()} written names "
            f"({len(merged)} names merged, "
            f"{sum(row['n_rows'] for row in merged)} rows moved)"
        )
    if args.fail_on_rejects and not rejected.empty:
        raise SystemExit(
            f"{len(rejected)} labels failed the evidence gate; see "
            f"{_display(args.reliability_out)}."
        )


if __name__ == "__main__":
    main()
