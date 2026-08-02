"""
src/44_classify_reasoning_patterns.py

Assign reasoning-taxonomy classes to every trace in the corpus with
deterministic rules, and score those rules against the 403 traces the LLM
analyst panel labelled.

Why this script exists
----------------------
The analyst pass (``src/41`` -> ``src/43`` -> ``src/42``) induced an 11-class
taxonomy from 711 evidence-backed labels, and is now retired as a *labelling*
mechanism: labelling the remaining ~9,400 traces that way would cost real money
per trace and would still not be auditable one trace at a time. This script
replaces it with rules over the surface detectors in
``src/llm/reasoning_patterns``. The analyst's labels stop being the data and
become the **reference** the rules are measured against.

What the numbers here do and do not mean
----------------------------------------
The reference is what an analyst chose to *record*, not an exhaustive census of
what each trace does. Analysts recorded 1.5 classes per trace on average, and
the brief asked for a primary class plus notable markers, so a class the
analyst did not mention is not evidence the trace lacks the behaviour. A rule
"false positive" is therefore either a real error or a real behaviour the
reference omits, and this script cannot tell those apart. **Precision here is a
lower bound.** Separating the two is exactly what the Reasoning Audit tab is
for; until it has been done, treat recall as the more trustworthy half.

Protocol (frozen before the rules were written)
-----------------------------------------------
- The 403 labelled traces are split 2/3 dev / 1/3 held out, seeded, stratified
  by ``cot_condition`` x the trace's primary class (:func:`split_traces`).
- Every threshold and lexicon was fitted on **dev only**. The held-out third was
  scored once, at the end, and nothing was tuned afterwards.
- A class whose held-out F1 is below :data:`LOW_CONFIDENCE_F1` is flagged
  ``low_confidence`` in the output and must not carry a prevalence claim until
  the audit says otherwise.
- ``premise_relation_misclassification`` has one labelled trace in the whole
  corpus. It is not learnable at n=1 and the classifier never asserts it; it
  stays an analyst-only class. :func:`check_rule_table` enforces that.

Reporting level
---------------
Eleven classes is finer than either instrument resolves, so both tables also
carry three super-classes (:data:`CLASS_GROUPS`) under ``level == "group"``.
``geometric_work`` scores 0.757 held out where its five members score 0.305 to
0.684, and ``commitment_pathology`` 0.923. Filtering either table to
``level == "class"`` gives the ungrouped table back unchanged: the collapse adds
a coarser view and destroys no resolution. Neither level is summable, because a
trace can carry several classes.

Usage
-----
    python -m src.44_classify_reasoning_patterns
    python -m src.44_classify_reasoning_patterns --tier frontier

Inputs
------
    data/processed/reasoning_features.csv               (and _frontier, _native_effort)
    data/processed/reasoning_taxonomy_labels.csv        (the reference labels)
    results/raw-tok1024/**/generations.jsonl            (and the two frontier buckets)

Outputs
-------
    data/processed/reasoning_classes.csv                (and _frontier, _native_effort)
    results/tables/table47_class_rule_validation.csv
    results/tables/table48_class_prevalence.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.config import (
    RANDOM_SEED,
    REASONING_CLASSES,
    REASONING_CLASSES_FRONTIER,
    REASONING_CLASSES_NATIVE_EFFORT,
    REASONING_FEATURES,
    REASONING_FEATURES_FRONTIER,
    REASONING_FEATURES_NATIVE_EFFORT,
    REASONING_TAXONOMY_LABELS,
    RESULTS_RAW_CANONICAL,
    RESULTS_RAW_FRONTIER,
    RESULTS_RAW_FRONTIER_NATIVE_EFFORT,
    ROOT,
    TABLES,
)
from src.llm import reasoning_patterns as rp
from src.utils import display_path

VALIDATION_TABLE = TABLES / "table47_class_rule_validation.csv"
PREVALENCE_TABLE = TABLES / "table48_class_prevalence.csv"


def _load_pipeline_module(stem: str, name: str):
    """
    Import a digit-prefixed pipeline script (not a valid module name).

    Registered in ``sys.modules`` before execution, mirroring
    ``tests/conftest.load_script``: a module that defines a dataclass cannot be
    executed unregistered, because ``@dataclass`` looks itself up there.
    """
    path = Path(__file__).resolve().parent / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# src/16's frozen lexicons, imported rather than restated: the counterexample
# and connective rules below fire off *its* counts, so the spans shown to a
# reviewer must be the spans it matched.
_S16 = _load_pipeline_module("16_extract_reasoning_features", "reasoning_features")
# src/42's trace loader, so the classifier reads generations through exactly the
# code that resolved the analyst's fingerprints.
_S42 = _load_pipeline_module(
    "42_consolidate_reasoning_taxonomy", "consolidate_reasoning_taxonomy"
)


class Tier(NamedTuple):
    """One bucket's matched (features, raw generations, output) triple."""

    features: Path
    bucket: Path
    output: Path
    is_provider_summary: bool


TIERS: dict[str, Tier] = {
    "open_weights": Tier(
        REASONING_FEATURES, RESULTS_RAW_CANONICAL, REASONING_CLASSES, False
    ),
    "frontier": Tier(
        REASONING_FEATURES_FRONTIER,
        RESULTS_RAW_FRONTIER,
        REASONING_CLASSES_FRONTIER,
        False,
    ),
    # The native-effort "trace" is a provider-written summary, not the model's
    # own reasoning. Classified because that is where the answer/trace mismatch
    # lives, but flagged on every row and never pooled — the same policy src/42
    # applies to its prevalence block.
    "native_effort": Tier(
        REASONING_FEATURES_NATIVE_EFFORT,
        RESULTS_RAW_FRONTIER_NATIVE_EFFORT,
        REASONING_CLASSES_NATIVE_EFFORT,
        True,
    ),
}

#: Held-out F1 below this marks a class "not reliably detectable by rules".
#: Fixed in the approved plan *before* any rule was written, so it cannot be
#: moved to make a result look better.
LOW_CONFIDENCE_F1 = 0.60

#: Fraction of labelled traces held out of rule development.
HOLDOUT_EVERY = 3

#: Classes the analyst panel coined that the classifier deliberately does not
#: assert. See the module docstring.
ANALYST_ONLY_CLASSES: tuple[str, ...] = ("premise_relation_misclassification",)

#: Super-classes for reporting, ``{group: member classes}``.
#:
#: Eleven classes is more resolution than either instrument has. All four classes
#: the held-out split flags ``low_confidence`` sit inside ``geometric_work``, and
#: collapsing them scores 0.757 against members of 0.305 to 0.684: the rules and
#: the analysts agree that *some* geometric work is happening and disagree about
#: which kind, a distinction below the resolution of both. Splitting that group
#: in two was measured and is worse (constructive search 0.642, deductive/modal
#: 0.526), so it collapses whole or not at all.
#:
#: The three groups are close to independent (phi between ``geometric_work`` and
#: ``semantic_pragmatic`` is +0.035 frontier, +0.040 open weights), which the
#: eleven classes were not: most of their raw co-occurrence is trace length, not
#: similarity (class presence vs log word count runs +0.73 for ``modal`` down to
#: −0.65 for ``unelaborated_commitment``). Grouping reduces that confound but does
#: not remove it, and ``geometric_work`` fires on 95 to 98 percent of traces, so it
#: is a denominator to contrast against and never a headline on its own.
#:
#: This is a *reporting* grouping. The eleven classes stay in every output row, so
#: the collapse can be checked and overturned. In particular it does not undo the
#: refusal in ``docs/reasoning_taxonomy.md`` §2.11 to merge
#: ``premise_relation_misclassification`` *into* ``relation_semantics``: the two
#: remain distinct classes, and share a group only for headline counts.
CLASS_GROUPS: dict[str, tuple[str, ...]] = {
    "geometric_work": (
        "counterexample_construction",
        "forward_derivation",
        "case_analysis",
        "coordinate",
        "modal",
    ),
    "semantic_pragmatic": (
        "relation_semantics",
        "test_pragmatics",
        "premise_relation_misclassification",
    ),
    "commitment_pathology": (
        "unelaborated_commitment",
        "answer_trace_mismatch",
        "commitment_oscillation",
    ),
}

#: ``{class: group}``, derived so the two can never disagree.
GROUP_OF: dict[str, str] = {
    name: group for group, members in CLASS_GROUPS.items() for name in members
}

#: Precedence for picking one primary class out of everything that fired.
#: Ordered by how much the class constrains the reading of a trace, which on
#: this corpus tracks how often the analysts made it primary (relation_semantics
#: 136 times, forward_derivation 82, unelaborated_commitment 73, ...; both
#: test_pragmatics and commitment_oscillation were primary zero times, so they
#: are last). The two commitment classes lead because they are statements about
#: whether there is a trace to classify at all.
PRIMARY_PRECEDENCE: tuple[str, ...] = (
    "unelaborated_commitment",
    "answer_trace_mismatch",
    "relation_semantics",
    "counterexample_construction",
    "forward_derivation",
    "case_analysis",
    "coordinate",
    "modal",
    "test_pragmatics",
    "commitment_oscillation",
)


def _num(features: pd.Series | None, column: str) -> float:
    """A feature value as a float; 0.0 when absent or NaN."""
    if features is None or column not in features:
        return 0.0
    value = features[column]
    return 0.0 if pd.isna(value) else float(value)


@dataclass(frozen=True)
class ClassRule:
    """
    One class's deterministic predicate, with the evidence it fires on.

    Attributes
    ----------
    name : str
        The canonical class name (must be in ``src/42``'s CANONICAL_CLASSES).
    rule_id : str
        Short, stable identifier for the *rule*, so a later revision of a class's
        predicate is visible in the output rather than silently changing what
        the same class name means. Bumped when the predicate changes.
    describe : str
        One line, shown in the audit UI beside the assignment.
    fires : callable
        ``(text, features) -> bool``.
    spans : callable
        ``(text, features) -> list[(start, end)]``: the character ranges a
        reviewer should look at. May be empty when the evidence is the whole
        trace (``unelaborated_commitment``) or a length/parser fact rather than
        a piece of text.
    """

    name: str
    rule_id: str
    describe: str
    fires: Callable[[str, pd.Series | None], bool]
    spans: Callable[[str, pd.Series | None], list[rp.Span]]


RULES: tuple[ClassRule, ...] = (
    ClassRule(
        name="unelaborated_commitment",
        rule_id="unelab_v1_wordlen25",
        describe="committed to an option in <= 25 words of reasoning",
        fires=lambda text, f: _num(f, "reasoning_word_len") <= 25
        and _num(f, "committed") > 0,
        # No span: the evidence is the absence of reasoning, and at <= 25 words
        # the whole trace is on screen anyway.
        spans=lambda text, f: [],
    ),
    ClassRule(
        name="answer_trace_mismatch",
        rule_id="mismatch_v1_uncommitted_untruncated",
        describe="finished normally, states an answer, but the parser read none",
        # Untruncated is what separates this from a trace that simply ran out of
        # tokens. On the dev split the separation is total: all 28 reference
        # traces are untruncated, and 19 of the 21 other uncommitted traces are
        # truncated (P 0.57 -> 0.93 by adding this one conjunct).
        fires=lambda text, f: f is not None
        and _num(f, "committed") == 0
        and _num(f, "truncated") == 0,
        spans=lambda text, f: rp.find_spans(text, rp.ANSWER_DECLARATION_PATTERNS),
    ),
    ClassRule(
        name="relation_semantics",
        rule_id="relsem_v1_ambiguity_or_tangency",
        describe="argues about what a relation term means, or works the tangency case",
        fires=lambda text, f: rp.count_spans(text, rp.AMBIGUITY_QUERY_PATTERNS) >= 1
        or rp.count_spans(text, rp.TANGENCY_TALK_PATTERNS) >= rp.TANGENCY_MIN_HITS,
        spans=lambda text, f: rp.find_spans(text, rp.AMBIGUITY_QUERY_PATTERNS)
        + rp.find_spans(text, rp.TANGENCY_TALK_PATTERNS),
    ),
    ClassRule(
        name="test_pragmatics",
        rule_id="testprag_v1_two_hits",
        describe="reasons about the test rather than the geometry",
        fires=lambda text, f: rp.count_spans(text, rp.TEST_PRAGMATICS_PATTERNS)
        >= rp.TEST_PRAGMATICS_MIN_HITS,
        spans=lambda text, f: rp.find_spans(text, rp.TEST_PRAGMATICS_PATTERNS),
    ),
    ClassRule(
        name="commitment_oscillation",
        rule_id="oscill_v1_any_hit",
        describe="commits, reopens, and cannot terminate",
        fires=lambda text, f: rp.count_spans(text, rp.OSCILLATION_PATTERNS) >= 1,
        spans=lambda text, f: rp.find_spans(text, rp.OSCILLATION_PATTERNS),
    ),
    ClassRule(
        name="counterexample_construction",
        rule_id="ce_v1_density1p5",
        describe="searches for a configuration that breaks the candidate answer",
        # Density, not the raw count: native traces run ~8x longer than prompted
        # CoT, so a raw threshold would report a length artifact as a strategy
        # difference (src/16, decision N-c).
        fires=lambda text, f: _num(f, "counterexample_markers_per_1k") >= 1.5,
        spans=lambda text, f: rp.find_spans(text, _S16._COUNTEREXAMPLE),
    ),
    ClassRule(
        name="coordinate",
        rule_id="coord_v1_any_pair",
        describe="instantiates a numeric model with explicit coordinates",
        fires=lambda text, f: len(rp.coordinate_pair_spans(text)) >= 1,
        spans=lambda text, f: rp.coordinate_pair_spans(text),
    ),
    ClassRule(
        name="modal",
        rule_id="modal_v1_three_phrases",
        describe="arbitrates necessity against possibility",
        fires=lambda text, f: rp.count_spans(text, rp.MODAL_ARBITRATION_PATTERNS)
        >= rp.MODAL_MIN_HITS,
        spans=lambda text, f: rp.find_spans(text, rp.MODAL_ARBITRATION_PATTERNS),
    ),
    ClassRule(
        name="forward_derivation",
        rule_id="fwd_v1_density25",
        describe="chains consequences forward from the premises",
        fires=lambda text, f: _num(f, "logical_connectives_per_1k") >= 25.0,
        spans=lambda text, f: rp.find_spans(text, _S16._CONNECTIVES),
    ),
    ClassRule(
        name="case_analysis",
        rule_id="case_v1_three_walked",
        describe="walks the options or configurations one by one",
        fires=lambda text, f: len(rp.distinct_walked_options(text))
        >= rp.OPTION_WALK_MIN_OPTIONS,
        spans=lambda text, f: rp.option_walk_spans(text),
    ),
)


def check_rule_table(
    rules: Sequence[ClassRule] = RULES,
    analyst_only: Sequence[str] = ANALYST_ONLY_CLASSES,
    precedence: Sequence[str] = PRIMARY_PRECEDENCE,
) -> None:
    """
    Refuse a rule table that is internally inconsistent.

    Runs at import so a bad edit fails immediately rather than producing a
    quietly wrong prevalence table.

    Raises
    ------
    ValueError
        If two rules share a ``rule_id``, if a class has two rules, if a rule
        asserts an analyst-only class, if a rule's class is not in ``src/42``'s
        canonical vocabulary, or if the precedence order does not name exactly
        the ruled classes.

    Notes
    -----
    Check order matters and is deliberate: the narrowest malformation is tested
    first. Duplicating a rule also duplicates its class, so checking classes
    first would report every duplicated ``rule_id`` as a duplicated class and
    send the reader to the wrong line.
    """
    names = [rule.name for rule in rules]
    rule_ids = [rule.rule_id for rule in rules]
    repeated_ids = sorted({name for name in rule_ids if rule_ids.count(name) > 1})
    if repeated_ids:
        raise ValueError(f"rule_id must be unique across rules: {repeated_ids}")

    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"classes with more than one rule: {duplicated}")

    asserted_but_analyst_only = sorted(set(names) & set(analyst_only))
    if asserted_but_analyst_only:
        raise ValueError(
            f"rules assert analyst-only class(es) {asserted_but_analyst_only}; "
            "these have too few labelled traces to be learnable and must stay "
            "unasserted rather than be guessed."
        )

    unknown = sorted(set(names) - set(_S42.CANONICAL_CLASSES))
    if unknown:
        raise ValueError(
            f"rule class(es) {unknown} are not in src/42's CANONICAL_CLASSES; "
            "the classifier and the analyst reference must share one vocabulary."
        )

    if sorted(precedence) != sorted(names):
        raise ValueError(
            "PRIMARY_PRECEDENCE must name exactly the ruled classes; "
            f"symmetric difference {sorted(set(precedence) ^ set(names))}"
        )


def check_class_groups(groups: dict[str, tuple[str, ...]] = CLASS_GROUPS) -> None:
    """
    Refuse a grouping that does not partition the canonical vocabulary.

    Runs at import, for the same reason :func:`check_rule_table` does: a class
    silently missing from every group would vanish from the group-level rows of
    both tables while still appearing in the class-level rows, and the two would
    disagree with no error anywhere.

    Raises
    ------
    ValueError
        If a group names a class outside ``src/42``'s ``CANONICAL_CLASSES``, if a
        class belongs to two groups, if a canonical class belongs to none, or if
        a group name collides with a class name (both share the ``class`` column
        of the output tables and are told apart only by ``level``).
    """
    members = [name for group in groups.values() for name in group]
    canonical = set(_S42.CANONICAL_CLASSES)

    unknown = sorted(set(members) - canonical)
    if unknown:
        raise ValueError(
            f"CLASS_GROUPS names non-canonical class(es) {unknown}; "
            "the grouping must be over src/42's vocabulary."
        )

    repeated = sorted({name for name in members if members.count(name) > 1})
    if repeated:
        raise ValueError(f"class(es) in more than one group: {repeated}")

    ungrouped = sorted(canonical - set(members))
    if ungrouped:
        raise ValueError(
            f"canonical class(es) {ungrouped} belong to no group; every class "
            "must be groupable or the group rows undercount silently."
        )

    collisions = sorted(set(groups) & canonical)
    if collisions:
        raise ValueError(f"group name(s) collide with class name(s): {collisions}")


check_rule_table()
check_class_groups()


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_trace(
    text: str,
    features: pd.Series | None,
    rules: Sequence[ClassRule] = RULES,
) -> list[dict]:
    """
    Every class that fires on one trace, with the evidence spans.

    Parameters
    ----------
    text : str
        The generation's text. ``None`` is treated as empty.
    features : pd.Series or None
        The trace's ``src/16`` feature row. ``None`` means the feature table has
        no row for this fingerprint; rules that need features then never fire,
        while purely textual rules still do.
    rules : sequence of ClassRule, optional
        Defaults to :data:`RULES`.

    Returns
    -------
    list of dict
        One entry per firing class, in :data:`PRIMARY_PRECEDENCE` order, with
        ``class``, ``class_group``, ``rule_id``, ``is_primary``,
        ``trigger_start``, ``trigger_end`` and ``n_triggers``. Empty when nothing
        fired, which is a real outcome and not an error: a trace the taxonomy
        does not describe is the most interesting thing the audit can find.

        A trace can contribute several rows carrying the same ``class_group``.
        Group-level counts must therefore de-duplicate on the trace, which is
        what :func:`prevalence` does.
    """
    text = text or ""
    hits: list[dict] = []
    for rule in rules:
        if not rule.fires(text, features):
            continue
        spans = sorted(set(rule.spans(text, features)))
        first = spans[0] if spans else (None, None)
        hits.append(
            {
                "class": rule.name,
                "class_group": GROUP_OF[rule.name],
                "rule_id": rule.rule_id,
                "trigger_start": first[0],
                "trigger_end": first[1],
                "n_triggers": len(spans),
            }
        )
    order = {name: index for index, name in enumerate(PRIMARY_PRECEDENCE)}
    hits.sort(key=lambda hit: order[hit["class"]])
    for index, hit in enumerate(hits):
        hit["is_primary"] = index == 0
    return hits


PROVENANCE_COLUMNS: tuple[str, ...] = (
    "model_id",
    "item_id",
    "cot_condition",
    "replicate",
    "variant",
    "inference_family",
    "validity",
    "is_locking",
    "finish_reason",
    "truncated",
    "committed",
    "gen_text_sha256",
)


def classify_tier(
    features: pd.DataFrame,
    texts: dict[str, str],
    tier_name: str,
    is_provider_summary: bool,
) -> pd.DataFrame:
    """
    Class assignments for every trace of one tier.

    Parameters
    ----------
    features : pd.DataFrame
        A ``reasoning_features*.csv`` table.
    texts : dict
        ``gen_text_sha256 -> generated_text``, from :func:`load_trace_texts`.
    tier_name : str
        Key into :data:`TIERS`, written to every row.
    is_provider_summary : bool
        Whether this tier's text is a provider-written summary rather than the
        model's own trace. Carried on every row so a downstream pool is a
        visible choice rather than an accident.

    Returns
    -------
    pd.DataFrame
        One row per (trace, firing class). Traces where nothing fired contribute
        no rows; :func:`unclassified_traces` reports them.
    """
    rows: list[dict] = []
    for record in features.to_dict("records"):
        series = pd.Series(record)
        text = texts.get(str(record.get("gen_text_sha256")), "")
        provenance = {column: record.get(column) for column in PROVENANCE_COLUMNS}
        for hit in classify_trace(text, series):
            rows.append(
                {
                    **provenance,
                    "tier": tier_name,
                    "is_provider_summary": int(is_provider_summary),
                    **hit,
                }
            )
    return pd.DataFrame(rows)


def unclassified_traces(features: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """The tier's traces that no rule fired on, as a provenance frame."""
    if classes.empty:
        return features
    classified = set(classes["gen_text_sha256"])
    return features[~features["gen_text_sha256"].isin(classified)]


def load_trace_texts(buckets: Sequence[Path]) -> dict[str, str]:
    """``gen_text_sha256 -> generated_text`` for every generation in ``buckets``."""
    return _S42.load_trace_texts(list(buckets))


# ---------------------------------------------------------------------------
# The dev / held-out protocol
# ---------------------------------------------------------------------------


def stratum_class(trace_rows: pd.DataFrame) -> str:
    """
    The class a labelled trace is stratified on.

    Its analyst-assigned primary class where there is one, else the
    alphabetically first class recorded for it, so the choice is deterministic.
    """
    is_primary = trace_rows["is_primary"].astype(str).str.lower().isin(("true", "1"))
    pool = trace_rows[is_primary]
    if pool.empty:
        pool = trace_rows
    return sorted(pool["class"])[0]


def split_traces(labels: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Partition the labelled traces into a dev and a held-out set.

    Stratified by ``cot_condition`` x :func:`stratum_class` and seeded, so the
    same labels always give the same partition. Within a stratum the traces are
    permuted and every ``HOLDOUT_EVERY``-th one is held out, which keeps the
    fraction right even for strata of two or three traces.

    Parameters
    ----------
    labels : pd.DataFrame
        ``reasoning_taxonomy_labels.csv``, one row per (trace, class).
    seed : int, optional
        Defaults to ``RANDOM_SEED``.

    Returns
    -------
    pd.DataFrame
        Columns ``trace_uid``, ``cot_condition``, ``stratum_class``, ``stratum``,
        ``split`` in {"dev", "heldout"}, one row per trace.
    """
    rows = [
        {
            "trace_uid": uid,
            "cot_condition": trace_rows["cot_condition"].iloc[0],
            "stratum_class": stratum_class(trace_rows),
        }
        for uid, trace_rows in labels.groupby("trace_uid", sort=True)
    ]
    traces = pd.DataFrame(rows).sort_values("trace_uid").reset_index(drop=True)
    traces["stratum"] = traces["cot_condition"] + " | " + traces["stratum_class"]

    rng = np.random.default_rng(seed)
    split = pd.Series("dev", index=traces.index, dtype=object)
    for _, cell in traces.groupby("stratum", sort=True):
        for rank, position in enumerate(rng.permutation(len(cell))):
            if rank % HOLDOUT_EVERY == HOLDOUT_EVERY - 1:
                split.iloc[cell.index[position]] = "heldout"
    traces["split"] = split.to_numpy()
    return traces


def _counts(
    predicted: set[str], truth: set[str], universe: set[str]
) -> tuple[int, int, int]:
    """(tp, fp, fn) for one class over one set of traces."""
    return (
        len(predicted & truth),
        len(predicted - truth),
        len((truth - predicted) & universe),
    )


def score_rules(
    labels: pd.DataFrame,
    splits: pd.DataFrame,
    classes: pd.DataFrame,
) -> pd.DataFrame:
    """
    Precision, recall and F1 per class on each split, against the analyst labels.

    Parameters
    ----------
    labels : pd.DataFrame
        The reference labels, one row per (trace, class).
    splits : pd.DataFrame
        Output of :func:`split_traces`.
    classes : pd.DataFrame
        The classifier's assignments for every tier, concatenated.

    Returns
    -------
    pd.DataFrame
        One row per (target, split), plus the ``low_confidence`` verdict taken
        from the held-out split. ``level`` is ``"class"`` for the eleven classes
        and ``"group"`` for the three super-classes of :data:`CLASS_GROUPS`;
        filtering to ``level == "class"`` reproduces the ungrouped table exactly.
        See the module docstring on why precision is a lower bound.

    Notes
    -----
    A group scores as its own detector: a trace counts as a true positive when
    the rules put it in the group and the analyst put it there too, whichever
    member class each of them named. That is the whole point of the grouping, and
    it is why the group's F1 can exceed every member's.
    """
    # A classifier that fired nowhere is a legitimate state (every rule
    # disabled, or an empty tier), and it must score as zero recall rather than
    # raise: an empty frame carries no `gen_text_sha256` column to group on.
    if classes.empty:
        classes = pd.DataFrame(columns=["gen_text_sha256", "class"])

    split_of = dict(zip(splits["trace_uid"], splits["split"]))
    reference = labels[["trace_uid", "class", "gen_text_sha256"]].drop_duplicates()
    fingerprint_of = dict(
        zip(
            labels.drop_duplicates("trace_uid")["trace_uid"],
            labels.drop_duplicates("trace_uid")["gen_text_sha256"],
        )
    )
    predicted_by_fingerprint: dict[str, set[str]] = {}
    for fingerprint, group in classes.groupby("gen_text_sha256"):
        predicted_by_fingerprint[str(fingerprint)] = set(group["class"])

    # A class and a group are scored by the same code: each is a set of class
    # names, and a trace belongs to it when its labels intersect that set.
    targets: list[tuple[str, str, set[str]]] = [
        ("class", name, {name}) for name in sorted(set(reference["class"]))
    ]
    targets += [
        ("group", group, set(members)) for group, members in CLASS_GROUPS.items()
    ]

    reference_by_trace = {
        str(uid): set(group["class"])
        for uid, group in reference.groupby("trace_uid", sort=False)
    }

    rows: list[dict] = []
    for split_name in ("dev", "heldout"):
        universe = {uid for uid, value in split_of.items() if value == split_name}
        for level, class_name, member_set in targets:
            truth = {
                uid
                for uid in universe
                if reference_by_trace.get(str(uid), set()) & member_set
            }
            predicted = {
                uid
                for uid in universe
                if predicted_by_fingerprint.get(str(fingerprint_of.get(uid)), set())
                & member_set
            }
            tp, fp, fn = _counts(predicted, truth, universe)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            rows.append(
                {
                    "level": level,
                    "class": class_name,
                    "split": split_name,
                    "n_reference_traces": len(truth),
                    "n_predicted_traces": len(predicted),
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "asserted_by_rules": class_name not in ANALYST_ONLY_CLASSES,
                }
            )
    table = pd.DataFrame(rows)
    held = table[table["split"] == "heldout"]
    heldout_f1 = dict(zip(zip(held["level"], held["class"]), held["f1"]))
    table["low_confidence"] = [
        heldout_f1.get((level, name), 0.0) < LOW_CONFIDENCE_F1
        for level, name in zip(table["level"], table["class"])
    ]
    # Groups first within a split, then classes by descending F1: the comparison
    # that justifies the grouping is group-vs-its-members, so they should be read
    # in that order.
    return table.sort_values(
        ["split", "level", "f1"], ascending=[True, False, False]
    ).reset_index(drop=True)


def prevalence(classes: pd.DataFrame) -> pd.DataFrame:
    """
    Class prevalence per tier x model x condition, over the traces classified.

    The denominator is the tier's traces, so a class's share is "of the traces
    we classified, this fraction carry the class". ``is_provider_summary`` is
    carried through, so the native-effort tier can be read on its own and is
    never silently pooled with the model-written traces.

    A trace is identified by ``(model_id, item_id, cot_condition, replicate)``,
    **not** by ``gen_text_sha256``. Replicate draws that happen to produce
    byte-identical text are distinct draws and must each count: collapsing them
    on the fingerprint made the native-effort denominator 570 rather than 1,389,
    because that tier's short provider summaries repeat verbatim across
    replicates. The fingerprint is the right key for the *audit* (one verdict
    per distinct text) and the wrong one here.

    ``level`` distinguishes the eleven classes from the three super-classes of
    :data:`CLASS_GROUPS`; filtering to ``level == "class"`` reproduces the
    ungrouped table exactly. Shares are not summable across rows at either level,
    because the classification is multi-label: a trace carrying both ``modal`` and
    ``coordinate`` counts once in each of those class rows, and exactly once in
    the single ``geometric_work`` group row. The group rows are omitted, rather
    than guessed, when the input carries no ``class_group`` column.
    """
    if classes.empty:
        return pd.DataFrame()
    keys = ["tier", "is_provider_summary", "model_id", "cot_condition"]
    trace_id = ["model_id", "item_id", "cot_condition", "replicate"]
    denominator = (
        classes.drop_duplicates(keys + trace_id)
        .groupby(keys, dropna=False)
        .size()
        .rename("n_traces_classified")
    )

    blocks: list[pd.DataFrame] = []
    for level, column in (("class", "class"), ("group", "class_group")):
        if column not in classes.columns:
            continue
        counted = (
            classes.drop_duplicates(keys + trace_id + [column])
            .groupby(keys + [column], dropna=False)
            .size()
            .rename("n_traces")
            .to_frame()
            .join(denominator, on=keys)
            .reset_index()
            .rename(columns={column: "class"})
        )
        counted.insert(0, "level", level)
        blocks.append(counted)

    table = pd.concat(blocks, ignore_index=True)
    table["share"] = (table["n_traces"] / table["n_traces_classified"]).round(4)
    return table.sort_values(
        ["level", *keys, "class"], ascending=[False] + [True] * (len(keys) + 1)
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        action="append",
        choices=sorted(TIERS),
        help="Tier to classify; repeatable. Default: all three.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REASONING_TAXONOMY_LABELS,
        help="Analyst reference labels (default: reasoning_taxonomy_labels.csv).",
    )
    parser.add_argument("--validation-table", type=Path, default=VALIDATION_TABLE)
    parser.add_argument("--prevalence-table", type=Path, default=PREVALENCE_TABLE)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tier_names = args.tier or sorted(TIERS)

    written: list[pd.DataFrame] = []
    for tier_name in tier_names:
        tier = TIERS[tier_name]
        if not tier.features.exists():
            raise FileNotFoundError(
                f"{display_path(tier.features)} not found; run "
                "`python -m src.16_extract_reasoning_features` for this bucket first."
            )
        features = pd.read_csv(tier.features, encoding="utf-8")
        texts = load_trace_texts([tier.bucket])
        classes = classify_tier(features, texts, tier_name, tier.is_provider_summary)
        missing = unclassified_traces(features, classes)
        tier.output.parent.mkdir(parents=True, exist_ok=True)
        classes.to_csv(tier.output, index=False, encoding="utf-8")
        print(
            f"{tier_name:14s} {len(features):6d} traces -> {len(classes):6d} class rows "
            f"({len(missing)} trace(s) matched no rule)  {display_path(tier.output)}"
        )
        written.append(classes)

    every_class = pd.concat(written, ignore_index=True)
    labels = pd.read_csv(args.labels, encoding="utf-8", keep_default_na=False)
    splits = split_traces(labels)
    validation = score_rules(labels, splits, every_class)

    args.validation_table.parent.mkdir(parents=True, exist_ok=True)
    validation.to_csv(args.validation_table, index=False, encoding="utf-8")
    prevalence(every_class).to_csv(args.prevalence_table, index=False, encoding="utf-8")

    is_low_class = validation["low_confidence"] & (validation["level"] == "class")
    low = sorted(set(validation.loc[is_low_class, "class"]))
    print(
        f"\nSplit: {(splits['split'] == 'dev').sum()} dev / "
        f"{(splits['split'] == 'heldout').sum()} held out of {len(splits)} labelled traces"
    )
    print(
        f"\nHeld-out scores (the ones that count), {display_path(args.validation_table)}:"
    )
    held = validation[validation["split"] == "heldout"]
    print(
        held[
            [
                "level",
                "class",
                "n_reference_traces",
                "precision",
                "recall",
                "f1",
                "low_confidence",
            ]
        ].to_string(index=False, float_format="%.3f")
    )
    print(
        f"\n{len(low)} class(es) below the pre-registered F1 {LOW_CONFIDENCE_F1} "
        f"and flagged low_confidence: {low}"
    )
    print(
        "Report at the group level where a member is flagged: that is what "
        "CLASS_GROUPS is for, and its rows are in the same table under level=group."
    )
    print(
        "Precision is a LOWER BOUND: the reference records what an analyst chose "
        "to note, not every behaviour a trace shows. See the module docstring."
    )
    try:
        TABLES.relative_to(ROOT)
    except ValueError:  # pragma: no cover - TABLES is always under ROOT
        pass


if __name__ == "__main__":
    main()
