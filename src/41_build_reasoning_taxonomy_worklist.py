"""
src/41_build_reasoning_taxonomy_worklist.py

Assemble the reading material for the reasoning-taxonomy induction: every
*wrong* replicate draw a tier produced, each paired with a matched *correct*
control, plus the bundle files the analyst agents read.

Tiers
-----
A **tier** is the unit of a worklist: one set of raw buckets, one worklist file,
one bundle namespace. Two are registered (:data:`TIERS`):

``frontier``
    ``raw-frontier`` + ``raw-frontier-native-effort``. 10 hosted models, near
    ceiling, so its errors are few and every one of them is read.
``open_weights``
    ``raw-tok1024``. 41 local models, far from ceiling, so its errors are many
    and the worklist is capped (``--max-traces``).

The tiers are deliberately *separate files* rather than one pooled worklist.
Re-running this script for one tier must never re-draw the other tier's
controls: a control is chosen at random inside its stratum, so a re-draw over a
grown pool silently invalidates labels that already cite the old selection.
Keeping one worklist per tier means an already-labelled tier is never touched.
``src/42`` reads every ``reasoning_taxonomy_worklist*.csv`` it finds and
consolidates across tiers.

Why replicate-level
-------------------
``phase1_responses_frontier.csv`` stores one aggregated row per
(model, item, condition) with the modal answer over replicates. A cell that went
2-correct / 1-wrong reads as correct there, and the wrong draw -- the one that
actually shows the failure -- disappears. This script goes back to
``generations.jsonl`` and treats **each draw** as a unit, re-parsing it with the
current parser exactly as ``src/03`` does (``parse_letter_choice`` on the whole
text, or on the span after the last ``</think>`` for ``full_think``).

Why matched controls
--------------------
A reasoning pattern that appears in 80 % of error traces is only diagnostic if it
appears less often in correct ones. Each error draws one correct control from the
same ``(model_id, cot_condition, item_class, inference_family)`` stratum, without
replacement, under ``RANDOM_SEED``. Strata that cannot fill are reported, never
back-filled from a different stratum.

Bundle packing
--------------
Bundles are chunked to a word budget so that every trace is presented **in full**
-- no truncation, because an analyst may not label a trace it has not read whole,
and because the ``src/42`` evidence gate requires every quote to be a literal
substring of the fingerprinted text. An error and its control travel together in
the same bundle so the contrast is visible to the analyst. A single pair larger
than the budget gets a file to itself rather than being split.

Provider summaries
------------------
``full_native_effort`` text is a provider-written summary of the model's
reasoning, not the model's own trace (the reason ``src/16`` excludes it from the
Reasoning Audit). Those rows carry ``is_provider_summary = True``, are labelled
as such in the bundle header, and ``src/42`` reports them in a separate block.

Usage
-----
    python -m src.41_build_reasoning_taxonomy_worklist
    python -m src.41_build_reasoning_taxonomy_worklist --words-per-bundle 20000
    python -m src.41_build_reasoning_taxonomy_worklist --tier open_weights \
        --max-traces 400

Inputs
------
    results/raw-frontier/<model>/generations.jsonl              (frontier)
    results/raw-frontier-native-effort/<model>/generations.jsonl (frontier)
    results/raw-tok1024/<model>/generations.jsonl               (open_weights)
    data/processed/stimuli_phase1.csv

Outputs
-------
    data/processed/reasoning_taxonomy_worklist.csv              (frontier)
    data/processed/reasoning_taxonomy_worklist_open_weights.csv (open_weights)
        One row per selected trace, with provenance, the outcome, and the
        fingerprint the evidence gate later checks against.
    results/reasoning_taxonomy/bundles/<prefix><family>_partNN.md
        The reading bundles, one analyst per file. ``<prefix>`` is the tier's
        bundle prefix, which exists so two tiers that share a model family
        (``qwen`` and ``deepseek`` appear in both) never write the same bundle
        name and so never produce two analysts with the same id.
    results/reasoning_taxonomy/bundles/INDEX.md
        What each bundle contains, so the run is auditable after the fact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    RANDOM_SEED,
    REASONING_TAXONOMY_BUNDLES,
    REASONING_TAXONOMY_WORKLIST,
    RESULTS_RAW_CANONICAL,
    RESULTS_RAW_FRONTIER,
    RESULTS_RAW_FRONTIER_NATIVE_EFFORT,
    ROOT,
)
from src.llm.parse import parse_letter_choice, split_reasoning_answer
from src.llm.prompts import get_option_letters
from src.model_metadata import attach_model_metadata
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


# Item classification and the outcome partition come from src/40; the
# variant -> cot_condition map from src/16, which is the single place that
# refuses an unregistered variant instead of silently dropping it.
_s40 = _load_by_spec("40_frontier_error_profile.py", "frontier_error_profile")
_s16 = _load_by_spec("16_extract_reasoning_features.py", "reasoning_features")

build_full_item_lookup = _s40.build_full_item_lookup
classify_outcome = _s40.classify_outcome
VARIANT_TO_COT = _s16.VARIANT_TO_COT
NATIVE_THINK_VARIANT = _s16.NATIVE_THINK_VARIANT

DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"

#: Bucket path -> whether its text is a provider-written summary rather than the
#: model's own trace. Only ``raw-frontier-native-effort`` is: the provider
#: returns a summary of the reasoning, which is why ``src/16`` keeps it out of
#: the Reasoning Audit and why ``src/42`` reports it in its own block.
BUCKET_IS_PROVIDER_SUMMARY: dict[Path, bool] = {
    RESULTS_RAW_FRONTIER: False,
    RESULTS_RAW_FRONTIER_NATIVE_EFFORT: True,
    RESULTS_RAW_CANONICAL: False,
}


class Tier(NamedTuple):
    """One worklist's scope: which buckets it reads and where its output goes."""

    buckets: tuple[Path, ...]
    worklist: Path
    #: Prepended to every bundle file name so tiers never collide (see module
    #: docstring). Empty for ``frontier``, whose bundles were already written and
    #: labelled under unprefixed names before the second tier existed.
    bundle_prefix: str


TIERS: dict[str, Tier] = {
    "frontier": Tier(
        buckets=(RESULTS_RAW_FRONTIER, RESULTS_RAW_FRONTIER_NATIVE_EFFORT),
        worklist=REASONING_TAXONOMY_WORKLIST,
        bundle_prefix="",
    ),
    "open_weights": Tier(
        buckets=(RESULTS_RAW_CANONICAL,),
        worklist=REASONING_TAXONOMY_WORKLIST.with_name(
            f"{REASONING_TAXONOMY_WORKLIST.stem}_open_weights.csv"
        ),
        bundle_prefix="ow_",
    ),
}

DEFAULT_TIER = "frontier"


def buckets_for(bucket_names: Iterable[str]) -> dict[Path, bool]:
    """
    Resolve ``source_bucket`` directory names back to bucket paths.

    Lets a consumer (``src/42``) read only the buckets a worklist actually cites
    instead of scanning every registered one, which matters because the
    open-weights bucket alone is ~7 M words.

    Raises
    ------
    ValueError
        On a name that is not a registered bucket. An unregistered bucket in a
        worklist means the worklist was written by a different version of this
        script, which is a decision to surface, not a row to skip.
    """
    by_name = {path.name: path for path in BUCKET_IS_PROVIDER_SUMMARY}
    resolved: dict[Path, bool] = {}
    for name in sorted(set(bucket_names)):
        if name not in by_name:
            raise ValueError(
                f"unregistered source_bucket {name!r}; known buckets are "
                f"{sorted(by_name)}. Add it to BUCKET_IS_PROVIDER_SUMMARY with "
                "an explicit provider-summary policy."
            )
        resolved[by_name[name]] = BUCKET_IS_PROVIDER_SUMMARY[by_name[name]]
    return resolved


#: Columns a control is matched on. Deliberately does *not* include ``item_id``:
#: matching on the item would force the control onto the same stimulus, and a
#: model that never answers that item correctly would then have no control at all.
MATCH_KEYS: tuple[str, ...] = (
    "model_id",
    "cot_condition",
    "item_class",
    "inference_family",
)

ROLE_ERROR = "error"
ROLE_CONTROL = "control"

#: Default trace-word budget per bundle file. Sized so one analyst reads on the
#: order of 80k tokens of trace, which leaves room for the item context and the
#: instructions without the agent having to skim. Lower it to spread the reading
#: over more analysts; the packing never truncates a trace to fit.
DEFAULT_WORDS_PER_BUNDLE = 60_000

#: Traces double-read for the inter-analyst agreement estimate (Cohen's kappa on
#: the primary class). Drawn stratified over (analyst_family, cot_condition) from
#: the error rows under RANDOM_SEED, and written to two identical bundles so two
#: analysts label the same material without seeing each other's output.
DEFAULT_OVERLAP_SIZE = 20
OVERLAP_FAMILY = "overlap"

PREMISE_COLUMNS: tuple[str, ...] = ("premise_1", "premise_2", "premise_3", "premise_4")


def trace_uid(model_id: str, item_id: str, cot_condition: str, replicate: int) -> str:
    """
    Stable short identifier for one replicate draw.

    Derived from the identity of the draw rather than from its text, so it
    survives a re-parse and can be quoted in a document. The text fingerprint
    (``gen_text_sha256``) is carried separately and is what actually gates the
    evidence in ``src/42``: the uid says *which draw*, the fingerprint says
    *which bytes*.
    """
    key = f"{model_id}|{item_id}|{cot_condition}|{int(replicate)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def parse_draw(
    text: str, variant: str, finish_reason: str, n_conclusions: int
) -> int | None:
    """
    The answer index one generation committed to, parsed as ``src/03`` parses it.

    Parameters
    ----------
    text : str
        The full ``generated_text``.
    variant : str
        Generation variant; ``full_think`` is split on the last ``</think>`` and
        only the span after it is parsed, so a ``\\boxed{}`` used mid-reasoning
        is not mistaken for the commitment. An unclosed ``<think>`` returns None.
    finish_reason : str
        Disables the Tier-2 fallback on a ``max_new_tokens`` truncation
        (docs/methodology_decisions.md, 2026-05-28).
    n_conclusions : int
        Selects the allowed-letter set for the item.

    Returns
    -------
    int or None
        The committed option index, or None for an unparsed / ambiguous answer.
    """
    allowed = get_option_letters(int(n_conclusions))
    allow_fallback = str(finish_reason) != "max_new_tokens"
    if variant == NATIVE_THINK_VARIANT:
        _, answer = split_reasoning_answer(text or "")
        if answer is None:
            return None
        return parse_letter_choice(answer, allowed, allow_fallback=allow_fallback)
    return parse_letter_choice(text or "", allowed, allow_fallback=allow_fallback)


def read_bucket_traces(
    bucket: Path, is_provider_summary: bool, lookup: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Every replicate draw in one raw bucket, re-parsed and scored.

    Returns
    -------
    (pd.DataFrame, dict)
        The trace table, and ``{gen_text_sha256: generated_text}`` so the bundle
        renderer never has to re-read the JSONL.

    Raises
    ------
    ValueError
        If the bucket carries a generation variant that ``src/16`` does not map
        to a condition. A new variant is a decision, not a default.
    """
    items = lookup.set_index("item_id")
    rows: list[dict] = []
    texts: dict[str, str] = {}
    if not bucket.exists():
        return pd.DataFrame(rows), texts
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
        unknown = sorted(set(gens["variant"].astype(str)) - set(VARIANT_TO_COT))
        if unknown:
            raise ValueError(
                f"{_display(path)} carries unregistered variant(s) {unknown}; "
                "add them to src/16's VARIANT_TO_COT with an explicit policy."
            )
        model_id = _model_id_of(gens, model_dir)
        for record in dedupe_generations(gens).to_dict("records"):
            item_id = str(record["item_id"])
            if item_id not in items.index:
                continue
            meta = items.loc[item_id]
            text = record.get("generated_text") or ""
            fingerprint = text_fingerprint(text)
            texts[fingerprint] = text
            variant = str(record["variant"])
            predicted = parse_draw(
                text,
                variant,
                str(record.get("finish_reason")),
                int(meta["n_conclusions"]),
            )
            rows.append(
                _trace_row(record, meta, variant, predicted, fingerprint, text)
                | {
                    "source_bucket": bucket.name,
                    "model_id": model_id,
                    "model_dir": model_dir.name,
                    "is_provider_summary": is_provider_summary,
                }
            )
    return pd.DataFrame(rows), texts


def _model_id_of(gens: pd.DataFrame, model_dir: Path) -> str:
    """
    The canonical model id for one bucket subdirectory.

    Taken from the generations' own ``model_id`` field, not from the directory
    name: local checkpoints are stored under a filesystem-safe slug
    (``Qwen--Qwen2.5-1.5B``) while every table in the project, including
    ``src/model_metadata.py``, keys on the real id (``Qwen/Qwen2.5-1.5B``).
    Using the directory name leaves every open-weights row with no family and no
    size, and silently fails to join to the response tables. For the frontier
    buckets the two are identical, so the frontier worklist is unaffected.

    Raises
    ------
    ValueError
        If one directory holds generations from more than one model, which means
        a mis-filed run rather than a naming quirk.
    """
    if "model_id" not in gens.columns:
        return model_dir.name
    found = sorted(gens["model_id"].dropna().astype(str).unique())
    if len(found) > 1:
        raise ValueError(
            f"{_display(model_dir)} holds generations from {len(found)} models "
            f"({found}); one directory must hold one model."
        )
    return found[0] if found else model_dir.name


def _trace_row(
    record: dict,
    meta: pd.Series,
    variant: str,
    predicted: int | None,
    fingerprint: str,
    text: str,
) -> dict:
    """The per-draw fields that do not depend on the bucket or the model dir."""
    letters = get_option_letters(int(meta["n_conclusions"]))
    outcome = classify_outcome(
        float("nan") if predicted is None else float(predicted),
        int(meta["correct_answer_index"]),
        int(meta["reject_index"]),
    )
    return {
        "item_id": str(record["item_id"]),
        "variant": variant,
        "cot_condition": VARIANT_TO_COT[variant],
        "replicate": int(record.get("replicate") or 0),
        "gen_text_sha256": fingerprint,
        "predicted_index": predicted,
        "predicted_letter": None if predicted is None else letters[predicted],
        "correct_answer_index": int(meta["correct_answer_index"]),
        "correct_letter": letters[int(meta["correct_answer_index"])],
        "outcome": outcome,
        "validity": meta["validity"],
        "item_class": meta["item_class"],
        "inference_family": meta["inference_family"],
        "lure_type": meta["lure_type"],
        "locked_config_index": meta["locked_config_index"],
        "n_conclusions": int(meta["n_conclusions"]),
        "finish_reason": str(record.get("finish_reason")),
        "truncated": str(record.get("finish_reason")) == "max_new_tokens",
        "word_len": len(text.split()),
        "char_len": len(text),
        "timestamp_utc": record.get("timestamp_utc"),
    }


def select_worklist(traces: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Every wrong draw, plus one matched correct control per wrong draw.

    Controls are drawn without replacement inside each ``MATCH_KEYS`` stratum, so
    no correct trace is read twice and a stratum with fewer correct traces than
    errors simply yields fewer controls. ``stratum_control_shortfall`` is a
    *stratum-level* count repeated on that stratum's error rows (how many errors
    the stratum could not match); the panel total is
    ``n_error - n_control``, not the sum of the column.

    ``matched_error_uid`` links each control back to the error it stands in for.
    """
    errors = traces[traces["outcome"] != "correct"].copy()
    correct = traces[traces["outcome"] == "correct"]
    rng = np.random.default_rng(seed)

    selected: list[pd.DataFrame] = []
    for key, error_cell in errors.groupby(list(MATCH_KEYS), sort=True):
        pool = correct
        for column, value in zip(MATCH_KEYS, key):
            pool = pool[pool[column] == value]
        pool = pool.sort_values(["item_id", "replicate"]).reset_index(drop=True)
        error_cell = error_cell.sort_values(["item_id", "replicate"]).copy()
        n_wanted = min(len(error_cell), len(pool))
        picks = rng.choice(len(pool), size=n_wanted, replace=False) if n_wanted else []
        control_cell = pool.iloc[sorted(picks)].copy()

        error_cell["role"] = ROLE_ERROR
        error_cell["stratum_control_shortfall"] = len(error_cell) - n_wanted
        error_cell["matched_error_uid"] = ""
        control_cell["role"] = ROLE_CONTROL
        control_cell["stratum_control_shortfall"] = 0
        control_cell["matched_error_uid"] = [
            trace_uid(r.model_id, r.item_id, r.cot_condition, r.replicate)
            for r in error_cell.head(n_wanted).itertuples()
        ]
        selected.append(error_cell)
        if not control_cell.empty:
            selected.append(control_cell)

    worklist = pd.concat(selected, ignore_index=True)
    worklist["trace_uid"] = [
        trace_uid(r.model_id, r.item_id, r.cot_condition, r.replicate)
        for r in worklist.itertuples()
    ]
    worklist = attach_model_metadata(worklist, warn=True)
    worklist["analyst_family"] = worklist["family"].fillna("unknown")
    lead = ["trace_uid", "analyst_family", "role", "matched_error_uid"]
    ordered = lead + [c for c in worklist.columns if c not in lead]
    return (
        worklist[ordered]
        .sort_values(
            [
                "analyst_family",
                "model_id",
                "cot_condition",
                "item_id",
                "role",
                "replicate",
            ]
        )
        .reset_index(drop=True)
    )


#: Strata the ``--max-traces`` cap round-robins over. Coarser than
#: :data:`MATCH_KEYS` on purpose: the cap's job is to spread the reading over
#: models and conditions, and stratifying on item class as well would leave the
#: rarer classes with one unit each and no room for the round robin to work.
SAMPLE_KEYS: tuple[str, ...] = ("model_id", "cot_condition")


def cap_worklist(
    worklist: pd.DataFrame, max_traces: int | None = None, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Reduce a worklist to at most ``max_traces`` rows, keeping pairs intact.

    Parameters
    ----------
    worklist : pd.DataFrame
        Output of :func:`select_worklist`.
    max_traces : int or None
        Row budget. None keeps everything; the bookkeeping columns are still
        written so a capped and an uncapped worklist have the same schema.
    seed : int
        Offset from ``RANDOM_SEED`` for the shuffle inside each stratum.

    Returns
    -------
    pd.DataFrame
        The kept rows, plus ``stratum``, ``stratum_n_units`` and
        ``stratum_n_sampled``.

    Notes
    -----
    The unit of sampling is the (error, its control) pair, never the single
    trace, because dropping one half of a pair destroys the error-vs-control
    contrast that the pair was drawn to provide.

    Units are shuffled inside each ``SAMPLE_KEYS`` stratum and then taken
    **round-robin across strata**, so every model and condition is represented
    before any is sampled twice. That is a coverage-first draw, not a uniform
    one: a model with 400 errors and a model with 4 contribute comparable
    numbers of traces. Prevalence computed on a capped worklist is therefore a
    prevalence *within the sample*, and generalising it to the tier needs the
    design weight ``stratum_n_units / stratum_n_sampled``, which is why both
    counts are written to every row rather than left implicit in the seed.

    Raises
    ------
    ValueError
        If ``max_traces`` is less than 1, which would silently produce an empty
        worklist and an empty bundle set.
    """
    if max_traces is not None and max_traces < 1:
        raise ValueError(f"max_traces must be >= 1, got {max_traces}")

    units_by_stratum: dict[tuple[str, ...], list[pd.DataFrame]] = {}
    for unit in _pair_units(worklist):
        lead = unit.iloc[0]
        key = tuple(str(lead[column]) for column in SAMPLE_KEYS)
        units_by_stratum.setdefault(key, []).append(unit)
    n_units = {key: len(cell) for key, cell in units_by_stratum.items()}

    if max_traces is None or len(worklist) <= max_traces:
        kept = [unit for cell in units_by_stratum.values() for unit in cell]
        n_sampled = dict(n_units)
    else:
        kept, n_sampled = _round_robin_units(units_by_stratum, max_traces, seed)

    if not kept:
        capped = worklist.iloc[0:0].copy()
    else:
        capped = pd.concat(kept, ignore_index=True)
    keys = [
        tuple(str(row[column]) for column in SAMPLE_KEYS)
        for _, row in capped[list(SAMPLE_KEYS)].iterrows()
    ]
    capped["stratum"] = [" | ".join(key) for key in keys]
    capped["stratum_n_units"] = [n_units[key] for key in keys]
    capped["stratum_n_sampled"] = [n_sampled.get(key, 0) for key in keys]
    return capped.sort_values(
        ["analyst_family", "model_id", "cot_condition", "item_id", "role", "replicate"]
    ).reset_index(drop=True)


def _round_robin_units(
    units_by_stratum: dict[tuple[str, ...], list[pd.DataFrame]],
    max_traces: int,
    seed: int,
) -> tuple[list[pd.DataFrame], dict[tuple[str, ...], int]]:
    """One shuffled unit per stratum per pass, until nothing more fits."""
    rng = np.random.default_rng(seed + 2)
    queues = {
        key: [
            units_by_stratum[key][i]
            for i in rng.permutation(len(units_by_stratum[key]))
        ]
        for key in sorted(units_by_stratum)
    }
    kept: list[pd.DataFrame] = []
    n_sampled = dict.fromkeys(queues, 0)
    taken = 0
    progressed = True
    while progressed:
        progressed = False
        for key in sorted(queues):
            queue = queues[key]
            if not queue or taken + len(queue[0]) > max_traces:
                continue
            unit = queue.pop(0)
            kept.append(unit)
            taken += len(unit)
            n_sampled[key] += 1
            progressed = True
    return kept, n_sampled


def mark_overlap_subset(
    worklist: pd.DataFrame, size: int = DEFAULT_OVERLAP_SIZE, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Flag the error traces that two analysts will both label.

    Stratified over ``(analyst_family, cot_condition)`` so the agreement estimate
    is not dominated by whichever family produced the most errors, and drawn with
    a dedicated generator seeded from ``RANDOM_SEED`` so re-running the script
    reproduces the same subset. Sets ``in_overlap`` on the selected error rows.

    The subset is deliberately errors only: agreement on the *failure* taxonomy
    is what the kappa is meant to quantify, and mixing in controls would inflate
    it with easy agreement on the "no failure here" cases.
    """
    worklist = worklist.copy()
    worklist["in_overlap"] = False
    errors = worklist[worklist["role"] == ROLE_ERROR]
    if errors.empty:
        return worklist
    rng = np.random.default_rng(seed + 1)
    shuffled: dict[tuple[str, str], list[str]] = {}
    for stratum, cell in errors.groupby(["analyst_family", "cot_condition"], sort=True):
        uids = list(cell.sort_values("trace_uid")["trace_uid"])
        order = rng.permutation(len(uids))
        shuffled[stratum] = [uids[i] for i in order]

    # One pass per stratum, then round-robin the remainder, so every stratum is
    # represented before any is sampled twice and the target size is still met.
    picked: list[str] = []
    while len(picked) < size and any(shuffled.values()):
        for stratum in sorted(shuffled):
            if not shuffled[stratum] or len(picked) >= size:
                continue
            picked.append(shuffled[stratum].pop())
    worklist.loc[worklist["trace_uid"].isin(picked), "in_overlap"] = True
    return worklist


# --------------------------------------------------------------------------- #
# Bundle rendering
# --------------------------------------------------------------------------- #
def _item_context(item: pd.Series, n_conclusions: int) -> str:
    """The premises and options of one item, verbatim, as markdown."""
    letters = get_option_letters(n_conclusions)
    premises = "\n".join(
        f"{i}. {item[column]}" for i, column in enumerate(PREMISE_COLUMNS, start=1)
    )
    options = "\n".join(
        f"({letters[i]}) {item[f'conclusion_{i + 1}']}" for i in range(n_conclusions)
    )
    return f"**Premises**\n\n{premises}\n\n**Options**\n\n{options}\n"


def render_trace(row: pd.Series, item: pd.Series, text: str) -> str:
    """One trace as a markdown section: header, item context, full text."""
    summary = (
        "provider-written reasoning summary"
        if row["is_provider_summary"]
        else "model trace"
    )
    answered = row["predicted_letter"] or "UNPARSED"
    header = (
        f"### {row['trace_uid']}  ({row['role'].upper()})\n\n"
        f"- model `{row['model_id']}` · condition `{row['cot_condition']}` · "
        f"replicate {int(row['replicate'])} · {summary}\n"
        f"- item `{row['item_id']}` · {row['item_class']} · "
        f"{row['inference_family']} · lure `{row['lure_type']}`\n"
        f"- correct answer **({row['correct_letter']})** · "
        f"model answered **({answered})** · outcome `{row['outcome']}`\n"
        f"- finish_reason `{row['finish_reason']}` · {int(row['word_len'])} words\n"
        f"- gen_text_sha256 `{row['gen_text_sha256']}`\n\n"
    )
    body = text if text.strip() else "(empty generation)"
    return (
        header
        + _item_context(item, int(row["n_conclusions"]))
        + "\n**Trace (verbatim, complete)**\n\n"
        + "```text\n"
        + body.replace("```", "`​``")
        + "\n```\n\n---\n\n"
    )


def _pair_units(worklist: pd.DataFrame) -> list[pd.DataFrame]:
    """Group the worklist into (error, its control) units, order deterministic."""
    controls = worklist[worklist["role"] == ROLE_CONTROL]
    by_error = {uid: cell for uid, cell in controls.groupby("matched_error_uid")}
    units: list[pd.DataFrame] = []
    errors = worklist[worklist["role"] == ROLE_ERROR].sort_values(
        ["model_id", "cot_condition", "item_id", "replicate"]
    )
    for row in errors.itertuples():
        parts = [worklist[worklist["trace_uid"] == row.trace_uid]]
        if row.trace_uid in by_error:
            parts.append(by_error[row.trace_uid])
        units.append(pd.concat(parts))
    orphans = controls[~controls["matched_error_uid"].isin(errors["trace_uid"])]
    units += [orphans.iloc[[i]] for i in range(len(orphans))]
    return units


def render_bundles(
    worklist: pd.DataFrame,
    texts: dict[str, str],
    stimuli: pd.DataFrame,
    out_dir: Path,
    words_per_bundle: int,
    bundle_prefix: str = "",
) -> pd.DataFrame:
    """
    Write one markdown bundle per analyst, chunked to ``words_per_bundle``.

    Traces are never truncated and never split across files; a pair that alone
    exceeds the budget gets its own file. ``bundle_prefix`` namespaces the file
    names by tier. Returns the bundle index (one row per file) so the packing is
    itself an artifact.
    """
    items = stimuli.set_index("item_id")
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict] = []
    for family, family_rows in worklist.groupby("analyst_family", sort=True):
        name = f"{bundle_prefix}{family}"
        part, buffer, buffered_words, buffered_uids = 1, [], 0, []
        for unit in _pair_units(family_rows):
            unit_words = int(unit["word_len"].sum())
            if buffer and buffered_words + unit_words > words_per_bundle:
                index_rows.append(
                    _flush_bundle(out_dir, name, part, buffer, buffered_uids)
                )
                part, buffer, buffered_words, buffered_uids = part + 1, [], 0, []
            for _, row in unit.iterrows():
                buffer.append(
                    render_trace(
                        row, items.loc[row["item_id"]], texts[row["gen_text_sha256"]]
                    )
                )
                buffered_uids.append(row["trace_uid"])
            buffered_words += unit_words
        if buffer:
            index_rows.append(_flush_bundle(out_dir, name, part, buffer, buffered_uids))
    index_rows += _render_overlap_bundles(
        worklist, texts, items, out_dir, bundle_prefix
    )
    index = pd.DataFrame(index_rows)
    _write_index(out_dir, index)
    return index


def _render_overlap_bundles(
    worklist: pd.DataFrame,
    texts: dict[str, str],
    items: pd.DataFrame,
    out_dir: Path,
    bundle_prefix: str = "",
) -> list[dict]:
    """
    Write the double-read subset twice, as ``overlap_partA`` and ``overlap_partB``.

    Two identical files rather than one shared file, so the two analysts produce
    independent label sets that ``src/42`` can compare without either having seen
    the other's output.
    """
    if "in_overlap" not in worklist.columns:
        return []
    subset = worklist[worklist["in_overlap"]].sort_values("trace_uid")
    if subset.empty:
        return []
    sections = [
        render_trace(row, items.loc[row["item_id"]], texts[row["gen_text_sha256"]])
        for _, row in subset.iterrows()
    ]
    uids = list(subset["trace_uid"])
    rows: list[dict] = []
    for replica in ("A", "B"):
        path = out_dir / f"{bundle_prefix}{OVERLAP_FAMILY}_part{replica}.md"
        path.write_text(
            f"# Reasoning-taxonomy bundle: shared overlap subset, analyst {replica}\n\n"
            f"{len(uids)} traces, double-read for inter-analyst agreement. These "
            "traces also appear in their family bundles; label them here "
            "independently, without consulting any other analyst's output.\n\n"
            "---\n\n" + "".join(sections),
            encoding="utf-8",
        )
        rows.append(
            {
                "bundle": path.name,
                "analyst_family": f"{bundle_prefix}{OVERLAP_FAMILY}_{replica}",
                "part": replica,
                "n_traces": len(uids),
                "trace_uids": ";".join(uids),
            }
        )
    return rows


def _flush_bundle(
    out_dir: Path, family: str, part: int, sections: list[str], uids: list[str]
) -> dict:
    """Write one bundle file and return its index row."""
    path = out_dir / f"{family}_part{part:02d}.md"
    title = f"# Reasoning-taxonomy bundle: {family}, part {part}\n\n"
    preamble = (
        f"{len(uids)} traces. Every trace below is complete and untruncated.\n"
        "Quote from these texts verbatim; `src/42` rejects any excerpt that is "
        "not a literal substring of the trace with the matching "
        "`gen_text_sha256`.\n\n---\n\n"
    )
    path.write_text(title + preamble + "".join(sections), encoding="utf-8")
    return {
        "bundle": path.name,
        "analyst_family": family,
        "part": part,
        "n_traces": len(uids),
        "trace_uids": ";".join(uids),
    }


def _write_index(out_dir: Path, index: pd.DataFrame) -> pd.DataFrame:
    """
    Map of the whole bundle set, merged across tiers.

    One run writes one tier's bundles, but the directory holds every tier's, so
    the index is accumulated rather than replaced: rows for bundles this run did
    not write are carried over from ``INDEX.csv``, and rows whose file is no
    longer on disk are dropped. Writing only the current run's rows would leave
    the index quietly claiming the other tier's bundles do not exist.

    Returns the merged index.
    """
    csv_path = out_dir / "INDEX.csv"
    frames = [index]
    if csv_path.exists():
        previous = pd.read_csv(csv_path, encoding="utf-8", keep_default_na=False)
        frames.insert(0, previous[~previous["bundle"].isin(index["bundle"])])
    merged = pd.concat(frames, ignore_index=True)
    merged = merged[[(out_dir / name).exists() for name in merged["bundle"]]]
    merged = merged.sort_values("bundle").reset_index(drop=True)
    merged.to_csv(csv_path, index=False, encoding="utf-8")

    lines = ["# Bundle index\n", "| bundle | family | traces |", "| --- | --- | --- |"]
    for row in merged.itertuples():
        lines.append(f"| `{row.bundle}` | {row.analyst_family} | {row.n_traces} |")
    (out_dir / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return merged


# --------------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=sorted(TIERS),
        default=DEFAULT_TIER,
        help="Which raw buckets to read and which worklist file to write.",
    )
    parser.add_argument("--stimuli", type=Path, default=DEFAULT_STIMULI)
    parser.add_argument(
        "--worklist-out",
        type=Path,
        default=None,
        help="Overrides the tier's default worklist path.",
    )
    parser.add_argument("--bundle-dir", type=Path, default=REASONING_TAXONOMY_BUNDLES)
    parser.add_argument(
        "--words-per-bundle", type=int, default=DEFAULT_WORDS_PER_BUNDLE
    )
    parser.add_argument(
        "--max-traces",
        type=int,
        default=None,
        help=(
            "Cap the worklist at this many traces, drawn round-robin over "
            "(model_id, cot_condition) so every model is represented. Omit to "
            "read every error the tier produced."
        ),
    )
    parser.add_argument("--overlap-size", type=int, default=DEFAULT_OVERLAP_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tier = TIERS[args.tier]
    worklist_out = args.worklist_out or tier.worklist

    stimuli = pd.read_csv(args.stimuli, encoding="utf-8")
    lookup = build_full_item_lookup(stimuli)

    frames, texts = [], {}
    for bucket in tier.buckets:
        frame, bucket_texts = read_bucket_traces(
            bucket, BUCKET_IS_PROVIDER_SUMMARY[bucket], lookup
        )
        if frame.empty:
            print(f"WARNING: no generations under {_display(bucket)}.")
            continue
        frames.append(frame)
        texts.update(bucket_texts)
    if not frames:
        raise RuntimeError(
            f"No generations found for tier {args.tier!r}; nothing to build."
        )
    traces = pd.concat(frames, ignore_index=True)

    worklist = select_worklist(traces, seed=args.seed)
    n_before = len(worklist)
    worklist = cap_worklist(worklist, max_traces=args.max_traces, seed=args.seed)
    worklist = mark_overlap_subset(worklist, size=args.overlap_size, seed=args.seed)
    worklist.insert(0, "tier", args.tier)
    worklist_out.parent.mkdir(parents=True, exist_ok=True)
    worklist.to_csv(worklist_out, index=False, encoding="utf-8")
    index = render_bundles(
        worklist,
        texts,
        stimuli,
        args.bundle_dir,
        args.words_per_bundle,
        bundle_prefix=tier.bundle_prefix,
    )

    n_error = int((worklist["role"] == ROLE_ERROR).sum())
    n_control = int((worklist["role"] == ROLE_CONTROL).sum())
    print(
        f"Tier {args.tier!r}: scanned {len(traces)} replicate draws across "
        f"{len(tier.buckets)} bucket(s)."
    )
    if len(worklist) < n_before:
        print(
            f"Capped {n_before} eligible traces to {len(worklist)} "
            f"(--max-traces {args.max_traces}); design weight is "
            "stratum_n_units / stratum_n_sampled."
        )
    print(
        f"Wrote {len(worklist)} rows ({n_error} error + {n_control} control) to "
        f"{_display(worklist_out)}"
    )
    print(f"Wrote {len(index)} bundles to {_display(args.bundle_dir)}")
    print(f"Overlap subset (double-read): {int(worklist['in_overlap'].sum())} traces")
    if n_error > n_control:
        print(
            f"NOTE: {n_error - n_control} error traces have no matched control "
            "(their stratum held no unused correct trace); reported, never "
            "back-filled."
        )
    print("\nerror traces by condition and outcome:")
    print(
        worklist[worklist["role"] == ROLE_ERROR]
        .groupby(["cot_condition", "outcome"])
        .size()
        .to_string()
    )
    print("\ntraces per model (after any cap):")
    print(
        worklist.groupby(["model_id", "role"]).size().unstack(fill_value=0).to_string()
    )
    print("\nbundles:")
    print(index[["bundle", "analyst_family", "n_traces"]].to_string(index=False))


if __name__ == "__main__":
    main()
