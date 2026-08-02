"""
src/40_frontier_error_profile.py

Anatomy of the frontier panel's *errors*: not "how accurate is the hosted tier"
(that is ``src/20_exp2_model_overview.py``) but "when a frontier model is wrong,
what kind of wrong is it, and does it look like the human error".

Why this exists
---------------
The frontier panel sits near ceiling, which makes the mean accuracy almost
uninformative. Its ~95 errors are not uniformly distributed: they concentrate on
a handful of items, they use a fraction of the available options, and they all
cross the same boundary. This script registers that structure as tables and a
figure so the claim can be re-checked rather than remembered.

Four things it measures, all reported per condition and never pooled across the
conclusion families (CLAUDE.md 10.2 family separation):

1. **Error direction.** Every response is one of ``correct`` /
   ``under_reject`` / ``over_reject`` / ``config_to_config`` / ``unanswered``.
   The "none of the above is necessarily the case" option is the correct answer
   on *every* invalid item and never on a valid one (asserted at load), so the
   partition is exactly: failing to reject an invalid inference (under-reject),
   rejecting a valid one (over-reject), or swapping one configuration for
   another (config-to-config). Humans do all three; the hypothesis under test is
   that frontier models do only the first two.
2. **Option repertoire.** The share of responses landing on each option index,
   next to the human share on the same items. This is where the collapse shows:
   the models use a strict subset of the option set that humans use.
3. **Locking contrast, circle-only.** ``invalid_nonlocking`` pools 8 circle with
   42 point items over the full 78-item set, so the uncontrolled locking gap is
   inflated by conclusion family. The contrast is therefore computed on the
   Exp-2 scope, where every invalid item is circle-conclusion.
4. **Lure identity.** Whether the attractor is the *locked configuration*
   (Hamami & Amalric, 2024) or one specific option. The three items whose locked
   config is option (d) dissociate the two: ``inv_012`` / ``inv_013`` /
   ``inv_016``.

Scopes
------
``item_scope = "all"`` is the full 78-item frontier run; ``item_scope = "exp2"``
is the 36 items with human choice data (18 invalid circle + 18 valid). Humans
exist only in the ``exp2`` scope. Model rows are emitted for both so the
human comparison is like-for-like.

Arms
----
``source = "frontier"`` (no_cot / cot / think) and ``source = "native_effort"``
are kept separate and never pooled: the native-effort arm is a different
condition (provider reasoning at the no-CoT prompt), per
docs/methodology_decisions.md (H-a..H-h).

Usage
-----
    python -m src.40_frontier_error_profile

Inputs
------
    data/processed/phase1_responses_frontier_labeled.csv  (falls back to the
                                                           parser-only file)
    data/processed/phase1_responses_native_effort.csv
    data/processed/stimuli_phase1.csv
    data/processed/exp2_choice_per_item.csv               (human choice shares)
    data/processed/human_per_item_rates.csv               (human per-item accuracy)

Outputs
-------
    results/tables/table43_frontier_error_profile.csv
        Stacked blocks, keyed by ``row_type``: ``accuracy_profile``,
        ``option_repertoire``, ``locking_contrast``, ``lure_correlation``,
        ``error_concentration``.
    results/tables/table44_frontier_error_anatomy.csv
        One row per (source, cot_condition, item_id): accuracy, error counts by
        direction, per-option shares, and the human columns for that item.
    results/figures/fig40_frontier_error_repertoire.{png,pdf}
        Human vs frontier option repertoire on the invalid circle items.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import Z_975, pearson_fisher_ci
from src.analysis import to_binary as _to_binary
from src.config import (
    DATA_PROCESSED,
    FIGURES,
    RANDOM_SEED,
    RESPONSES_FRONTIER,
    RESPONSES_FRONTIER_LABELED,
    RESPONSES_NATIVE_EFFORT,
    ROOT,
    TABLES,
)
from src.plotting import set_default_style
from src.utils import display_path as _display


def _load_by_spec(stem: str, name: str):
    """Execute a digit-prefixed pipeline script and return the module.

    ``20b_exp2_choice_distribution`` is not a Python identifier, so the module
    cannot be imported by name. Same trick as src/27, src/34 and the tests.
    """
    path = ROOT / "src" / stem
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Item classification and option roles come from src/20b verbatim, so this
# script and table34 can never disagree about what an "invalid locking" item is
# or which option is the lure. The lure-type names come from src/39 (table42).
_s20b = _load_by_spec("20b_exp2_choice_distribution.py", "exp2_choice_distribution")
_s39 = _load_by_spec("39_lure_type_reasoning_contrast.py", "lure_type_contrast")

option_role = _s20b.option_role
build_item_lookup = _s20b.build_item_lookup
_item_class = _s20b._item_class
_to_bool = _s20b._to_bool
ITEM_CLASS_ORDER = _s20b.ITEM_CLASS_ORDER
EXPECTED_CLASS_COUNTS = _s20b.EXPECTED_CLASS_COUNTS
LURE_TYPE_BY_INDEX = _s39.LURE_TYPE_BY_INDEX

DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"
DEFAULT_HUMAN_CHOICE = DATA_PROCESSED / "exp2_choice_per_item.csv"
DEFAULT_HUMAN_RATES = DATA_PROCESSED / "human_per_item_rates.csv"
DEFAULT_PROFILE = TABLES / "table43_frontier_error_profile.csv"
DEFAULT_ANATOMY = TABLES / "table44_frontier_error_anatomy.csv"
DEFAULT_FIG = FIGURES / "fig40_frontier_error_repertoire"

FRONTIER = "frontier"
NATIVE_EFFORT = "native_effort"
HUMAN = "human"

#: Exhaustive partition of a response. See the module docstring for why these
#: three error directions are the only ones a 4/5-option item admits.
OUTCOMES: tuple[str, ...] = (
    "correct",
    "under_reject",
    "over_reject",
    "config_to_config",
    "unanswered",
)

#: Option text by index, from the canonical 5- and 4-option orderings
#: (src/stimuli/load_canonical). Used for figure tick labels only.
CIRCLE_OPTION_LABELS: tuple[str, ...] = (
    "(a) α in β",
    "(b) β in α",
    "(c) α ∩ β",
    "(d) α out β",
    "(e) none",
)
POINT_OPTION_LABELS: tuple[str, ...] = (
    "(a) inside",
    "(b) on",
    "(c) outside",
    "(d) none",
)

N_BOOTSTRAP = 10_000

# The Exp-2 human data covers only the 36 Exp-2 items; the other 42 are Exp-1
# only. Facets are emitted for both scopes so a model number is never silently
# compared against a human number computed on a different item set.
SCOPE_ALL = "all"
SCOPE_EXP2 = "exp2"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def frontier_responses_path() -> Path:
    """The labeled overlay when present, else the parser-only frontier table.

    Mirrors ``src/39._load_frontier_responses``: human adjudication of unparsed
    generations is an explicit overlay, and the rest of the project reads it.
    """
    return (
        RESPONSES_FRONTIER_LABELED
        if RESPONSES_FRONTIER_LABELED.exists()
        else RESPONSES_FRONTIER
    )


def build_full_item_lookup(stimuli: pd.DataFrame) -> pd.DataFrame:
    """
    One row per Phase-1 item (all 78) with the fields the error logic needs.

    Unlike ``src/20b.build_item_lookup`` this is *not* restricted to Exp-2, since
    the frontier run covers every item. The canonical Exp-2 10/8/18 split is
    still asserted, by delegating to that function, so a corrupted stimulus table
    is a release blocker here too (CLAUDE.md 10.2).

    Parameters
    ----------
    stimuli : pd.DataFrame
        The full ``stimuli_phase1.csv`` table.

    Returns
    -------
    pd.DataFrame
        Columns ``item_id, problem_number, paper_number, validity,
        inference_family, n_conclusions, correct_answer_index,
        locked_config_index, is_locking, reject_index, item_class, lure_type,
        in_exp2``.

    Raises
    ------
    AssertionError
        If the Exp-2 class split is not 10/8/18, or if the "none of the above"
        option is not the correct answer on exactly the invalid items.
    """
    build_item_lookup(stimuli)  # release-blocker assertion on the Exp-2 split

    items = stimuli.copy()
    items["is_locking"] = items["is_locking"].map(_to_bool)
    items["in_exp2"] = items["in_exp2"].map(_to_bool)
    items["n_conclusions"] = items["n_conclusions"].astype(int)
    items["correct_answer_index"] = items["correct_answer_index"].astype(int)
    items["locked_config_index"] = pd.to_numeric(
        items["locked_config_index"], errors="coerce"
    )
    items["reject_index"] = items["n_conclusions"] - 1
    items["item_class"] = [
        _item_class(v, lk) for v, lk in zip(items["validity"], items["is_locking"])
    ]
    items["lure_type"] = (
        items["locked_config_index"].map(LURE_TYPE_BY_INDEX).fillna("none")
    )

    rejects_correct = items["correct_answer_index"] == items["reject_index"]
    if not (rejects_correct == (items["validity"] == "invalid")).all():
        raise AssertionError(
            "The 'none of the above' option must be the correct answer on exactly "
            "the invalid items; the error-direction partition depends on it."
        )
    cols = [
        "item_id",
        "problem_number",
        "paper_number",
        "validity",
        "inference_family",
        "n_conclusions",
        "correct_answer_index",
        "locked_config_index",
        "is_locking",
        "reject_index",
        "item_class",
        "lure_type",
        "in_exp2",
    ]
    return items[cols].reset_index(drop=True)


def classify_outcome(
    predicted_index: float, correct_index: int, reject_index: int
) -> str:
    """
    The outcome of one response, as one of :data:`OUTCOMES`.

    Parameters
    ----------
    predicted_index : float
        The chosen option; ``NaN`` for an unparsed generation.
    correct_index : int
        The item's ``correct_answer_index``.
    reject_index : int
        The "none of the above" option index (``n_conclusions - 1``).

    Returns
    -------
    str
        ``"unanswered"`` for NaN, ``"correct"`` on a hit, then
        ``"under_reject"`` (the reject option was correct and a configuration was
        chosen), ``"over_reject"`` (a configuration was correct and the reject
        option was chosen), or ``"config_to_config"`` (one configuration swapped
        for another).
    """
    if pd.isna(predicted_index):
        return "unanswered"
    predicted = int(predicted_index)
    if predicted == int(correct_index):
        return "correct"
    if int(correct_index) == int(reject_index):
        return "under_reject"
    if predicted == int(reject_index):
        return "over_reject"
    return "config_to_config"


def attach_item_fields(responses: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """
    Join item metadata onto a response frame and derive outcome, role, correctness.

    The response tables already carry some item columns; those are dropped before
    the join so the stimulus table is the single source of truth for them.
    """
    carried = [c for c in lookup.columns if c != "item_id" and c in responses.columns]
    frame = responses.drop(columns=carried).merge(lookup, on="item_id", how="inner")
    frame["predicted_index"] = pd.to_numeric(frame["predicted_index"], errors="coerce")
    frame["outcome"] = [
        classify_outcome(pred, correct, reject)
        for pred, correct, reject in zip(
            frame["predicted_index"],
            frame["correct_answer_index"],
            frame["reject_index"],
        )
    ]
    frame["role"] = [
        option_role(pred, correct, locked, is_locking, reject)
        for pred, correct, locked, is_locking, reject in zip(
            frame["predicted_index"],
            frame["correct_answer_index"],
            frame["locked_config_index"],
            frame["is_locking"],
            frame["reject_index"],
        )
    ]
    frame["correct_int"] = (frame["outcome"] == "correct").astype(int)

    # Correctness is re-derived from the option indices rather than read from
    # ``correct_bool``, so the outcome partition cannot disagree with the
    # accuracy. Cross-check it against the responses table where that column
    # exists: a mismatch means the response table and the stimulus table
    # disagree about the correct answer, which would silently corrupt every
    # number below.
    if "correct_bool" in frame.columns:
        parsed = frame[frame["predicted_index"].notna()]
        mismatched = parsed[
            parsed["correct_int"] != _to_binary(parsed["correct_bool"]).to_numpy()
        ]
        if not mismatched.empty:
            raise AssertionError(
                f"{len(mismatched)} parsed responses disagree with the stimulus "
                "table about the correct answer, e.g. "
                f"{mismatched.iloc[0]['model_id']} / {mismatched.iloc[0]['item_id']}."
            )
    return frame


def human_trial_frame(
    choice_per_item: pd.DataFrame, lookup: pd.DataFrame
) -> pd.DataFrame:
    """
    Expand the human per-item option shares back to one row per retained trial.

    ``exp2_choice_per_item.csv`` stores ``n_opt`` (trials choosing the option) and
    ``n_resp`` (trials for the item), so the trial-level frame is recoverable
    exactly. Trials with no parseable choice (``n_resp - sum(n_opt)``) come back
    as ``predicted_index = NaN``, which keeps the human denominator identical to
    the models' fixed denominator.

    Returns the same columns as a model response frame, with ``model_id`` set to
    ``"human"`` so per-model aggregations treat humans as a single source.
    """
    human = choice_per_item[choice_per_item["source"] == HUMAN]
    if human.empty:
        raise ValueError(
            "No human rows in the choice table; run src/20b_exp2_choice_distribution."
        )
    chosen = human.loc[human["n_opt"] > 0, ["item_id", "option_index", "n_opt"]]
    rows = chosen.loc[chosen.index.repeat(chosen["n_opt"].astype(int))]
    trials = pd.DataFrame(
        {
            "item_id": rows["item_id"].to_numpy(),
            "predicted_index": rows["option_index"].astype(float).to_numpy(),
        }
    )
    totals = human.groupby("item_id").agg(
        n_resp=("n_resp", "first"), n_chosen=("n_opt", "sum")
    )
    missed = (totals["n_resp"] - totals["n_chosen"]).clip(lower=0).astype(int)
    if missed.sum():
        blanks = pd.DataFrame(
            {
                "item_id": np.repeat(missed.index.to_numpy(), missed.to_numpy()),
                "predicted_index": np.nan,
            }
        )
        trials = pd.concat([trials, blanks], ignore_index=True)
    trials["model_id"] = HUMAN
    trials["cot_condition"] = HUMAN
    return attach_item_fields(trials, lookup)


# --------------------------------------------------------------------------- #
# Block 1: accuracy + error-direction profile
# --------------------------------------------------------------------------- #
def _mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and normal-approximation 95% CI half-widths over a 1-D sample."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if values.size < 2:
        return mean, float("nan"), float("nan")
    half = Z_975 * float(values.std(ddof=1)) / math.sqrt(values.size)
    return mean, mean - half, mean + half


def _class_facets(frame: pd.DataFrame):
    """Yield ``(label, subframe)`` over the item-class facets, including totals."""
    yield "ALL", frame
    yield "invalid_all", frame[frame["validity"] == "invalid"]
    for item_class in ITEM_CLASS_ORDER:
        yield item_class, frame[frame["item_class"] == item_class]


def _family_facets(frame: pd.DataFrame):
    """Yield ``(label, subframe)`` over the conclusion-family facets."""
    yield "ALL", frame
    for family in ("circle_conclusion", "point_conclusion"):
        yield family, frame[frame["inference_family"] == family]


def _profile_row(cell: pd.DataFrame, **keys: object) -> dict:
    """Accuracy and error-direction counts for one facet cell."""
    n_obs = len(cell)
    per_model = cell.groupby("model_id")["correct_int"].mean().to_numpy()
    per_item = cell.groupby("item_id")["correct_int"].mean().to_numpy()
    model_mean, model_lo, model_hi = _mean_ci(per_model)
    item_mean, item_lo, item_hi = _mean_ci(per_item)
    counts = cell["outcome"].value_counts().to_dict()
    row = {
        "row_type": "accuracy_profile",
        **keys,
        "n_items": int(cell["item_id"].nunique()),
        "n_models": int(cell["model_id"].nunique()),
        "n_obs": int(n_obs),
        "accuracy_pooled": float(cell["correct_int"].mean()),
        "accuracy_model_mean": model_mean,
        "accuracy_model_ci_lo": model_lo,
        "accuracy_model_ci_hi": model_hi,
        "accuracy_item_mean": item_mean,
        "accuracy_item_ci_lo": item_lo,
        "accuracy_item_ci_hi": item_hi,
        "n_errors": int(n_obs - counts.get("correct", 0)),
    }
    for outcome in OUTCOMES:
        row[f"n_{outcome}"] = int(counts.get(outcome, 0))
        row[f"share_{outcome}"] = (
            float(counts.get(outcome, 0)) / n_obs if n_obs else 0.0
        )
    return row


def accuracy_profile(frame: pd.DataFrame, source: str, item_scope: str) -> pd.DataFrame:
    """
    Accuracy and error-direction shares for every (condition, class, family) facet.

    Both aggregations are reported side by side: ``accuracy_model_mean`` treats
    the model as the unit of analysis (the project's default for a panel claim),
    ``accuracy_item_mean`` gives every item equal weight (the convention
    ``src/20b`` uses so humans and models sit on the same footing).

    Accuracy uses the project's fixed-denominator convention (``src/analysis``):
    an unparsed generation scores 0 rather than dropping out, so
    ``n_errors = n_obs - n_correct`` includes ``n_unanswered``.

    Humans are a single source, so their ``accuracy_model_*`` CI is undefined
    (n = 1) and ``accuracy_model_mean`` degenerates to the pooled trial-level
    rate; ``accuracy_item_mean`` is the comparable human number.
    """
    rows: list[dict] = []
    for cot, by_cot in frame.groupby("cot_condition"):
        for class_label, by_class in _class_facets(by_cot):
            for family_label, cell in _family_facets(by_class):
                if cell.empty:
                    continue
                rows.append(
                    _profile_row(
                        cell,
                        source=source,
                        cot_condition=cot,
                        item_scope=item_scope,
                        item_class=class_label,
                        inference_family=family_label,
                    )
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 2: option repertoire
# --------------------------------------------------------------------------- #
def option_repertoire(
    frame: pd.DataFrame, source: str, item_scope: str
) -> pd.DataFrame:
    """
    Share of responses landing on each option index, per condition and facet.

    Emits the full option grid (share 0 for an option that was never chosen),
    because the *never* is the finding: a zero row here is a repertoire the
    source does not use. Restricted to one conclusion family at a time, since
    option index is only comparable within a family.
    """
    rows: list[dict] = []
    for cot, by_cot in frame.groupby("cot_condition"):
        for class_label, by_class in _class_facets(by_cot):
            for family in ("circle_conclusion", "point_conclusion"):
                cell = by_class[by_class["inference_family"] == family]
                if cell.empty:
                    continue
                n_options = int(cell["n_conclusions"].max())
                counts = cell["predicted_index"].value_counts()
                for option_index in range(n_options):
                    n_chosen = int(counts.get(float(option_index), 0))
                    rows.append(
                        {
                            "row_type": "option_repertoire",
                            "source": source,
                            "cot_condition": cot,
                            "item_scope": item_scope,
                            "item_class": class_label,
                            "inference_family": family,
                            "option_index": option_index,
                            "n_items": int(cell["item_id"].nunique()),
                            "n_obs": int(len(cell)),
                            "n_chosen": n_chosen,
                            "share": n_chosen / len(cell),
                        }
                    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 3: locking contrast (circle-only, paired within model)
# --------------------------------------------------------------------------- #
def locking_contrast(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Paired within-model accuracy gap, invalid-locking minus invalid-nonlocking.

    Circle-conclusion only. Over the full 78-item set ``invalid_nonlocking``
    pools 8 circle with 42 point items, so an uncontrolled gap confounds the
    locking property with the conclusion family; restricting to circle items
    removes that. A negative gap is the Hamami & Amalric (2024) direction: the
    locking property makes an invalid inference harder to reject.
    """
    circle = frame[frame["inference_family"] == "circle_conclusion"]
    rows: list[dict] = []
    for cot, by_cot in circle.groupby("cot_condition"):
        per_model = (
            by_cot[by_cot["item_class"].isin(["invalid_locking", "invalid_nonlocking"])]
            .pivot_table(
                index="model_id",
                columns="item_class",
                values="correct_int",
                aggfunc="mean",
            )
            .dropna()
        )
        if per_model.empty or per_model.shape[1] < 2:
            continue
        gaps = (
            per_model["invalid_locking"] - per_model["invalid_nonlocking"]
        ).to_numpy()
        mean_gap, gap_lo, gap_hi = _mean_ci(gaps)
        p_value = float("nan")
        if len(gaps) > 1 and np.ptp(gaps) > 0:
            p_value = float(
                stats.ttest_rel(
                    per_model["invalid_locking"], per_model["invalid_nonlocking"]
                ).pvalue
            )
        rows.append(
            {
                "row_type": "locking_contrast",
                "source": source,
                "cot_condition": cot,
                "item_scope": SCOPE_EXP2,
                "inference_family": "circle_conclusion",
                "n_models": int(len(gaps)),
                "accuracy_locking": float(per_model["invalid_locking"].mean()),
                "accuracy_nonlocking": float(per_model["invalid_nonlocking"].mean()),
                "mean_gap": mean_gap,
                "gap_ci_lo": gap_lo,
                "gap_ci_hi": gap_hi,
                "n_models_negative_gap": int((gaps < 0).sum()),
                "p_value_paired_t": p_value,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 4: is the attractor the locked configuration, or one option?
# --------------------------------------------------------------------------- #
def _bootstrap_r_ci(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile bootstrap CI on Pearson r, resampling item pairs."""
    if len(x) < 3:
        return float("nan"), float("nan")
    draws = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(x), len(x))
        xs, ys = x[idx], y[idx]
        draws[i] = (
            np.corrcoef(xs, ys)[0, 1] if xs.std() > 0 and ys.std() > 0 else np.nan
        )
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _per_item_lure_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Per locking item: share choosing the locked config, and share choosing (c)."""
    lock = frame[frame["item_class"] == "invalid_locking"].copy()
    lock["lure_hit"] = (lock["predicted_index"] == lock["locked_config_index"]).astype(
        float
    )
    lock["option_c_hit"] = (lock["predicted_index"] == 2).astype(float)
    return lock.groupby("item_id")[["lure_hit", "option_c_hit"]].mean()


def lure_correlation(
    model_frame: pd.DataFrame, human_frame: pd.DataFrame, source: str
) -> pd.DataFrame:
    """
    Per-item agreement between the human lure rate and the model lure rate.

    Two correlations per condition, on the 10 invalid-locking items: against the
    model's rate of choosing the item's *locked configuration*, and against its
    rate of choosing option (c) "circle α intersects circle β" regardless of
    whether (c) is that item's locked configuration. If the models tracked the
    locking property the first should dominate; if they track one option, the
    second should. The three items whose locked config is (d) carry the
    dissociation, so both correlations rest on n = 10 items and are reported with
    a Fisher CI and a seeded percentile bootstrap CI.
    """
    human_shares = _per_item_lure_shares(human_frame)
    if human_shares.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict] = []
    conditions = [(cot, sub) for cot, sub in model_frame.groupby("cot_condition")]
    conditions.append(
        (
            "no_cot+cot",
            model_frame[model_frame["cot_condition"].isin(["no_cot", "cot"])],
        )
    )
    for cot, sub in conditions:
        if sub.empty:
            continue
        model_shares = _per_item_lure_shares(sub)
        joined = human_shares.join(
            model_shares, how="inner", lsuffix="_human", rsuffix="_model"
        )
        if len(joined) < 4:
            continue
        x = joined["lure_hit_human"].to_numpy()
        for target, column in (
            ("locked_config", "lure_hit_model"),
            ("option_c", "option_c_hit_model"),
        ):
            y = joined[column].to_numpy()
            r = (
                float(np.corrcoef(x, y)[0, 1])
                if x.std() > 0 and y.std() > 0
                else float("nan")
            )
            fisher_lo, fisher_hi = pearson_fisher_ci(r, len(x))
            boot_lo, boot_hi = _bootstrap_r_ci(x, y, rng)
            rows.append(
                {
                    "row_type": "lure_correlation",
                    "source": source,
                    "cot_condition": cot,
                    "item_scope": SCOPE_EXP2,
                    "item_class": "invalid_locking",
                    "inference_family": "circle_conclusion",
                    "model_target": target,
                    "n_items": int(len(x)),
                    "human_mean_share": float(x.mean()),
                    "model_mean_share": float(y.mean()),
                    "pearson_r": r,
                    "fisher_ci_lo": fisher_lo,
                    "fisher_ci_hi": fisher_hi,
                    "bootstrap_ci_lo": boot_lo,
                    "bootstrap_ci_hi": boot_hi,
                    "n_bootstrap": N_BOOTSTRAP,
                    "random_seed": RANDOM_SEED,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 5: how concentrated are the errors?
# --------------------------------------------------------------------------- #
def error_concentration(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Whether errors cluster on shared items or scatter independently across models.

    ``mean_pairwise_r`` is the mean Pearson correlation between two models'
    per-item 0/1 correctness vectors, over the model pairs where it is defined --
    a model that answers every item correctly has zero variance, so its
    correlations are undefined and it drops out. ``n_model_pairs_finite`` reports
    how many pairs survived, because near ceiling that number gets small fast.

    ``variance_ratio`` compares the observed variance of per-item accuracy
    against the variance expected under the null that every item has the panel's
    mean difficulty and models err independently (``p_bar(1-p_bar)/n_models``);
    a ratio above 1 means items really do differ in difficulty rather than the
    spread being binomial noise. The alternative null, per-item difficulty with
    independent models, is not used here: it reproduces the observed spread by
    construction and so cannot be tested against it.
    """
    rows: list[dict] = []
    for cot, by_cot in frame.groupby("cot_condition"):
        matrix = by_cot.pivot_table(
            index="item_id", columns="model_id", values="correct_int", aggfunc="mean"
        ).dropna(axis=1, how="all")
        if matrix.shape[1] < 2:
            continue
        corr = matrix.corr()
        upper = corr.to_numpy()[np.triu_indices_from(corr, k=1)]
        upper = upper[np.isfinite(upper)]
        item_acc = matrix.mean(axis=1)
        errors_per_item = (1.0 - item_acc) * matrix.shape[1]
        total_errors = float(errors_per_item.sum())
        top10 = errors_per_item.sort_values(ascending=False).head(10).sum()
        p_bar = float(item_acc.mean())
        expected_var = p_bar * (1.0 - p_bar) / matrix.shape[1]
        observed_var = float(item_acc.var(ddof=1))
        rows.append(
            {
                "row_type": "error_concentration",
                "source": source,
                "cot_condition": cot,
                "item_scope": SCOPE_ALL,
                "n_items": int(matrix.shape[0]),
                "n_models": int(matrix.shape[1]),
                "n_errors": int(round(total_errors)),
                "n_items_zero_errors": int((errors_per_item < 0.5).sum()),
                "top10_item_error_share": (
                    float(top10 / total_errors) if total_errors else float("nan")
                ),
                "mean_pairwise_r": float(upper.mean()) if upper.size else float("nan"),
                "n_model_pairs_finite": int(upper.size),
                "item_accuracy_var_observed": observed_var,
                "item_accuracy_var_independent": float(expected_var),
                "variance_ratio": (
                    float(observed_var / expected_var)
                    if expected_var > 0
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 6: do models and humans find the same items hard?
# --------------------------------------------------------------------------- #
def human_accuracy_correlation(
    frame: pd.DataFrame, human_rates: pd.DataFrame, source: str
) -> pd.DataFrame:
    """
    Per-item accuracy agreement between the panel and the humans.

    Reported separately for Experiment 1 and Experiment 2, never merged: Exp-1 is
    a validity-judgment task and Exp-2 the multiple-choice task the models were
    given, so they are different measurements of the same item. Spearman is
    carried alongside Pearson because the model accuracies are heavily
    ceiling-bound and a handful of hard items dominate the Pearson value.
    """
    rows: list[dict] = []
    for cot, by_cot in frame.groupby("cot_condition"):
        item_accuracy = by_cot.groupby("item_id")["correct_int"].mean()
        for experiment, rates in human_rates.groupby("experiment"):
            if experiment not in (1, 2):
                continue
            joined = pd.DataFrame({"model": item_accuracy}).join(
                rates.set_index("item_id")["accuracy"].rename("human"), how="inner"
            )
            joined = joined.dropna()
            if len(joined) < 4 or joined["model"].std() == 0:
                continue
            r = float(joined["model"].corr(joined["human"]))
            rho = float(joined["model"].corr(joined["human"], method="spearman"))
            lo, hi = pearson_fisher_ci(r, len(joined))
            rows.append(
                {
                    "row_type": "human_accuracy_correlation",
                    "source": source,
                    "cot_condition": cot,
                    "human_experiment": int(experiment),
                    "n_items": int(len(joined)),
                    "model_mean_accuracy": float(joined["model"].mean()),
                    "human_mean_accuracy": float(joined["human"].mean()),
                    "pearson_r": r,
                    "fisher_ci_lo": lo,
                    "fisher_ci_hi": hi,
                    "spearman_rho": rho,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Block 7: premise structure
# --------------------------------------------------------------------------- #
#: The topological relation a premise asserts. Every Phase-1 item is a 4-premise
#: PPCC problem whose premises are either a point-circle relation ("point A is
#: inside/on/outside circle alpha") or the circle-circle relation
#: ("circle alpha intersects circle beta").
_PREMISE_RELATION = re.compile(r"\bis\s+(inside|outside|on)\b|\b(intersects)\b")

PREMISE_COLUMNS: tuple[str, ...] = ("premise_1", "premise_2", "premise_3", "premise_4")


def premise_relation(premise: str) -> str:
    """
    The topological relation asserted by one premise string.

    Raises
    ------
    ValueError
        If the premise matches none of the four known relations. Failing loudly
        matters here: a silently unmatched premise would drop the item from the
        boundary count and quietly bias the contrast.
    """
    match = _PREMISE_RELATION.search(str(premise))
    if match is None:
        raise ValueError(f"unrecognised premise: {premise!r}")
    return match.group(1) or match.group(2)


def premise_structure(
    frame: pd.DataFrame, stimuli: pd.DataFrame, source: str
) -> pd.DataFrame:
    """
    Accuracy by the number of *boundary* premises ("point X is on circle Y").

    A boundary premise is the degenerate case of the containment relation and the
    one place where a scanning strategy has to decide a tangency. This block is
    descriptive: with 78 items the counts are small and no test is applied.
    """
    relations = stimuli.set_index("item_id")[list(PREMISE_COLUMNS)].map(
        premise_relation
    )
    n_boundary = (relations == "on").sum(axis=1).rename("n_boundary_premises")
    joined = frame.join(n_boundary, on="item_id")
    rows: list[dict] = []
    for (cot, n_on), cell in joined.groupby(["cot_condition", "n_boundary_premises"]):
        rows.append(
            {
                "row_type": "premise_structure",
                "source": source,
                "cot_condition": cot,
                "n_boundary_premises": int(n_on),
                "n_items": int(cell["item_id"].nunique()),
                "n_obs": int(len(cell)),
                "accuracy_pooled": float(cell["correct_int"].mean()),
                "n_errors": int((cell["correct_int"] == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# table44: per-item anatomy
# --------------------------------------------------------------------------- #
def _option_share_columns(cell: pd.DataFrame, prefix: str, n_options: int) -> dict:
    """``{prefix}option_{i}_share`` for one item's responses."""
    counts = cell["predicted_index"].value_counts()
    return {
        f"{prefix}option_{i}_share": float(counts.get(float(i), 0)) / len(cell)
        for i in range(n_options)
    }


def per_item_anatomy(
    model_frame: pd.DataFrame,
    human_frame: pd.DataFrame,
    human_rates: pd.DataFrame,
    source: str,
) -> pd.DataFrame:
    """
    One row per (source, cot_condition, item): accuracy, error directions,
    option shares, and the human columns for the same item.

    Human accuracy is carried as two separate columns, ``human_exp1_accuracy``
    and ``human_exp2_accuracy``, and never merged: Exp-1 is a validity-judgment
    task and Exp-2 the multiple-choice task the models were given, so the two are
    different measurements of the same item.
    """
    human_by_item = {item_id: cell for item_id, cell in human_frame.groupby("item_id")}
    rates = human_rates.pivot_table(
        index="item_id", columns="experiment", values="accuracy", aggfunc="mean"
    )
    rows: list[dict] = []
    meta_cols = [
        "problem_number",
        "paper_number",
        "validity",
        "inference_family",
        "item_class",
        "lure_type",
        "n_conclusions",
        "correct_answer_index",
        "locked_config_index",
        "is_locking",
    ]
    for (cot, item_id), cell in model_frame.groupby(["cot_condition", "item_id"]):
        n_options = int(cell["n_conclusions"].iloc[0])
        counts = cell["outcome"].value_counts().to_dict()
        row = {
            "source": source,
            "cot_condition": cot,
            "item_id": item_id,
            **{col: cell[col].iloc[0] for col in meta_cols},
            "n_models": int(cell["model_id"].nunique()),
            "n_obs": int(len(cell)),
            "accuracy": float(cell["correct_int"].mean()),
            "n_errors": int(len(cell) - counts.get("correct", 0)),
            **{f"n_{outcome}": int(counts.get(outcome, 0)) for outcome in OUTCOMES},
            **_option_share_columns(cell, "", n_options),
            "human_exp1_accuracy": float(rates.loc[item_id, 1])
            if item_id in rates.index and 1 in rates.columns
            else float("nan"),
            "human_exp2_accuracy": float(rates.loc[item_id, 2])
            if item_id in rates.index and 2 in rates.columns
            else float("nan"),
        }
        human_cell = human_by_item.get(item_id)
        if human_cell is not None:
            row["human_n_trials"] = int(len(human_cell))
            row.update(_option_share_columns(human_cell, "human_", n_options))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["cot_condition", "n_errors"], ascending=[True, False])


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def plot_repertoire(repertoire: pd.DataFrame, out_base: Path) -> None:
    """
    Human vs frontier option repertoire on the invalid circle items.

    One grouped bar per option index. The point of the figure is the zeros: the
    options frontier models never choose and humans routinely do.
    """
    set_default_style()
    data = repertoire[
        (repertoire["item_class"] == "invalid_all")
        & (repertoire["inference_family"] == "circle_conclusion")
        & (repertoire["item_scope"] == SCOPE_EXP2)
    ]
    series = [(HUMAN, HUMAN, "#444444")]
    series += [
        (FRONTIER, cot, color)
        for cot, color in (
            ("no_cot", "#1f77b4"),
            ("cot", "#ff7f0e"),
            ("think", "#2ca02c"),
        )
    ]
    present = [
        (
            src,
            cot,
            color,
            data[(data["source"] == src) & (data["cot_condition"] == cot)],
        )
        for src, cot, color in series
    ]
    present = [entry for entry in present if not entry[3].empty]
    if not present:
        return

    n_options = len(CIRCLE_OPTION_LABELS)
    x = np.arange(n_options)
    width = 0.8 / len(present)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for i, (src, cot, color, cell) in enumerate(present):
        shares = (
            cell.set_index("option_index")["share"]
            .reindex(range(n_options))
            .fillna(0.0)
        )
        label = "humans" if src == HUMAN else f"frontier · {cot}"
        ax.bar(
            x + (i - (len(present) - 1) / 2) * width,
            shares,
            width,
            label=label,
            color=color,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(CIRCLE_OPTION_LABELS)
    ax.set_ylabel("share of responses")
    ax.set_xlabel("option (correct answer on every invalid item is (e))")
    ax.set_title(
        "Option repertoire on invalid circle-conclusion items\n"
        "humans use all five options; frontier models use two"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_profile(
    frames: dict[str, pd.DataFrame],
    human: pd.DataFrame,
    human_rates: pd.DataFrame,
    stimuli: pd.DataFrame,
) -> pd.DataFrame:
    """Concatenate every block of table43 for the model arms plus humans."""
    blocks: list[pd.DataFrame] = []
    for source, frame in frames.items():
        exp2 = frame[frame["in_exp2"]]
        for scope, cell in ((SCOPE_ALL, frame), (SCOPE_EXP2, exp2)):
            if cell.empty:
                continue
            blocks.append(accuracy_profile(cell, source, scope))
            blocks.append(option_repertoire(cell, source, scope))
        if not exp2.empty:
            blocks.append(locking_contrast(exp2, source))
            blocks.append(lure_correlation(exp2, human, source))
        blocks.append(error_concentration(frame, source))
        blocks.append(human_accuracy_correlation(frame, human_rates, source))
        blocks.append(premise_structure(frame, stimuli, source))
    blocks.append(accuracy_profile(human, HUMAN, SCOPE_EXP2))
    blocks.append(option_repertoire(human, HUMAN, SCOPE_EXP2))
    return pd.concat([b for b in blocks if not b.empty], ignore_index=True)


def _print_summary(profile: pd.DataFrame) -> None:
    """Console digest: headline accuracy, error directions, repertoire zeros."""
    head = profile[
        (profile["row_type"] == "accuracy_profile")
        & (profile["item_scope"] == SCOPE_ALL)
        & (profile["item_class"] == "ALL")
        & (profile["inference_family"] == "ALL")
    ]
    if not head.empty:
        print("\nheadline accuracy (all items, model as unit):")
        print(
            head[
                [
                    "source",
                    "cot_condition",
                    "n_models",
                    "n_obs",
                    "accuracy_model_mean",
                    "accuracy_model_ci_lo",
                    "accuracy_model_ci_hi",
                    "n_errors",
                    "n_under_reject",
                    "n_over_reject",
                    "n_config_to_config",
                    "n_unanswered",
                ]
            ].to_string(index=False, float_format="%.3f")
        )
    dead = profile[
        (profile["row_type"] == "option_repertoire")
        & (profile["item_class"] == "ALL")
        & (profile["n_chosen"] == 0)
    ]
    if not dead.empty:
        print("\noptions never chosen:")
        print(
            dead[
                [
                    "source",
                    "cot_condition",
                    "item_scope",
                    "inference_family",
                    "option_index",
                    "n_obs",
                ]
            ].to_string(index=False)
        )
    lure = profile[profile["row_type"] == "lure_correlation"]
    if not lure.empty:
        print("\nhuman-vs-model lure agreement on the 10 locking items:")
        print(
            lure[
                [
                    "source",
                    "cot_condition",
                    "model_target",
                    "n_items",
                    "model_mean_share",
                    "pearson_r",
                    "bootstrap_ci_lo",
                    "bootstrap_ci_hi",
                ]
            ].to_string(index=False, float_format="%.3f")
        )
    lock = profile[profile["row_type"] == "locking_contrast"]
    if not lock.empty:
        print("\nlocking contrast (circle-only, paired within model):")
        print(
            lock[
                [
                    "source",
                    "cot_condition",
                    "n_models",
                    "accuracy_locking",
                    "accuracy_nonlocking",
                    "mean_gap",
                    "gap_ci_lo",
                    "gap_ci_hi",
                    "n_models_negative_gap",
                    "p_value_paired_t",
                ]
            ].to_string(index=False, float_format="%.3f")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", type=Path, default=DEFAULT_STIMULI)
    parser.add_argument(
        "--frontier",
        type=Path,
        default=None,
        help="Frontier responses table; default prefers the labeled overlay.",
    )
    parser.add_argument("--native-effort", type=Path, default=RESPONSES_NATIVE_EFFORT)
    parser.add_argument("--human-choice", type=Path, default=DEFAULT_HUMAN_CHOICE)
    parser.add_argument("--human-rates", type=Path, default=DEFAULT_HUMAN_RATES)
    parser.add_argument("--profile-out", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--anatomy-out", type=Path, default=DEFAULT_ANATOMY)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli, encoding="utf-8")
    lookup = build_full_item_lookup(stimuli)

    frontier_path = args.frontier or frontier_responses_path()
    frames: dict[str, pd.DataFrame] = {
        FRONTIER: attach_item_fields(pd.read_csv(frontier_path), lookup)
    }
    print(f"Frontier responses: {_display(frontier_path)}")
    if args.native_effort.exists():
        frames[NATIVE_EFFORT] = attach_item_fields(
            pd.read_csv(args.native_effort), lookup
        )
    else:
        print(f"WARNING: no native-effort table at {_display(args.native_effort)}.")

    human = human_trial_frame(pd.read_csv(args.human_choice), lookup)
    human_rates = pd.read_csv(args.human_rates)

    profile = build_profile(frames, human, human_rates, stimuli)
    anatomy = pd.concat(
        [
            per_item_anatomy(frame, human, human_rates, source)
            for source, frame in frames.items()
        ],
        ignore_index=True,
    )

    for path, table in ((args.profile_out, profile), (args.anatomy_out, anatomy)):
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, encoding="utf-8")
        print(f"Wrote {len(table)} rows to {_display(path)}")
    plot_repertoire(profile[profile["row_type"] == "option_repertoire"], args.fig_out)
    print(f"Wrote {_display(args.fig_out.with_suffix('.png'))} (+ .pdf)")
    _print_summary(profile)


if __name__ == "__main__":
    main()
