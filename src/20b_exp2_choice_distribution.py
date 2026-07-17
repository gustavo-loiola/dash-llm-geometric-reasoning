"""
src/20b_exp2_choice_distribution.py

Experiment-2 *choice distribution* for humans and every model: not "how
often was the answer correct" (that is ``src/20_exp2_model_overview.py``)
but "which of the five options did each source actually pick", grouped by a
semantic **role** that is comparable across items.

Why roles, not raw option letters
---------------------------------
Exp-2 items are 5-option (circle-conclusion) or 4-option (point-conclusion)
multiple choice, and *option letters are not comparable across items* —
option "c" is a different geometric statement in every item. What **is**
comparable is the role each stimulus assigns to an option:

    correct        the ground-truth answer (``correct_answer_index``).
    locking_lure   the locked-configuration distractor
                   (``locked_config_index``) — the Hamami & Amalric (2024)
                   bias signature; defined only for invalid *locking* items.
    nota_reject    the "None of the above is necessarily the case" option
                   (the last option, ``n_conclusions - 1``) *when it is not
                   the correct answer* — i.e. an over-rejection error on a
                   valid item. On invalid items this option **is** the
                   correct answer, so it is scored ``correct``.
    other          any remaining distractor.
    unanswered     no parseable prediction (parse failure); kept as its own
                   slice so a source's role shares sum to 1 over *all* items,
                   matching the honest-remainder convention in
                   ``src/23_phase1_choice_behavior.py``.

Item classes (facets)
---------------------
``invalid_locking`` (10) / ``invalid_nonlocking`` (8) / ``valid`` (18),
from ``validity`` + ``is_locking``.

Aggregation (equal item weight)
-------------------------------
Role shares are computed **per item first, then averaged over the items in a
class**, so humans (many trials per item) and models (one response per item)
sit on the same per-item footing. For a model a per-item role share is a 0/1
indicator; for humans it is the fraction of that item's retained trials.
See ``docs/methodology_decisions.md`` (2026-07-10 entry).

Humans use the paper's pre-registered inclusion criteria
(``apply_paper_inclusion_criteria``: valid-item accuracy >= 40 %, missed
trials dropped), identical to ``src/09_compute_human_rates.py``, so the human
numbers here are consistent with the rest of the project. Humans have no
scoring regime or CoT axis: they are stored once as
``source = regime = cot_condition = "human"``.

Usage
-----
    python -m src.20b_exp2_choice_distribution

    # The hosted frontier tier lives in its own bucket and is NOT in the
    # canonical table, so it needs an explicit --input:
    python -m src.20b_exp2_choice_distribution \
        --input data/processed/phase1_responses_frontier.csv \
        --output-categories results/tables/table34_exp2_choice_distribution_frontier.csv \
        --output-per-item data/processed/exp2_choice_per_item_frontier.csv

Inputs
------
    data/processed/phase1_responses_tok1024.csv   (human-labeled overlay if
                                                   present, via load_responses_table;
                                                   override with --input)
    data/processed/stimuli_phase1.csv             (in_exp2 flag + option roles)
    experiments/Hamami and Amalric 2024 - Experiments Data/Exp2DataSet.csv
                                                  (raw human trials, via load_humans;
                                                   never affected by --input)

Outputs
-------
    results/tables/table34_exp2_choice_distribution.csv
        Category shares (the stacked-bar source). One row per
        (source, regime, cot_condition, item_class, role) with ``share`` (mean
        over items in the class) and ``n_items``.
    data/processed/exp2_choice_per_item.csv
        Per-item, per-option shares (the heatmap source). One row per
        (source, regime, cot_condition, item_id, option_index) with ``share``,
        the option's ``role``, and item metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, ROOT, TABLES
from src.load_humans import apply_paper_inclusion_criteria, load_humans
from src.model_metadata import attach_model_metadata
from src.utils import load_responses_table

DEFAULT_STIMULI = DATA_PROCESSED / "stimuli_phase1.csv"
DEFAULT_CATEGORIES = TABLES / "table34_exp2_choice_distribution.csv"
DEFAULT_PER_ITEM = DATA_PROCESSED / "exp2_choice_per_item.csv"

HUMAN_SOURCE = "human"
ROLE_ORDER = ("correct", "locking_lure", "nota_reject", "other", "unanswered")
ITEM_CLASS_ORDER = ("invalid_locking", "invalid_nonlocking", "valid")

# Roles that can *structurally* occur in each item class. On invalid items the
# reject option is the correct answer, so "nota_reject" never occurs there;
# "locking_lure" exists only for invalid locking items; valid items have no
# lure. Averages are taken over these roles (0-filled) so a role that simply
# went unchosen still contributes 0, not a dropped row.
APPLICABLE_ROLES: dict[str, tuple[str, ...]] = {
    "invalid_locking": ("correct", "locking_lure", "other", "unanswered"),
    "invalid_nonlocking": ("correct", "other", "unanswered"),
    "valid": ("correct", "nota_reject", "other", "unanswered"),
}

# Canonical Exp-2 cell sizes (Hamami & Amalric, 2024). A deviation here means
# the stimulus table is wrong, so it is a release blocker (CLAUDE.md §10.2).
EXPECTED_CLASS_COUNTS = {
    "invalid_locking": 10,
    "invalid_nonlocking": 8,
    "valid": 18,
}


def _to_bool(value: object) -> bool:
    """Coerce a CSV cell to bool. Empty/NaN and non-truthy strings → False.

    The stimulus/response CSVs round-trip ``is_locking`` as native bool,
    ``"True"``/``"False"`` strings, or empty, depending on the writer; this
    normalises all of them so the role logic never branches on dtype.
    """
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    if pd.isna(value):
        return False
    return bool(value)


def _item_class(validity: str, is_locking: bool) -> str:
    """Map (validity, is_locking) to one of ``ITEM_CLASS_ORDER``."""
    if validity == "valid":
        return "valid"
    return "invalid_locking" if is_locking else "invalid_nonlocking"


def option_role(
    option_index: float,
    correct_index: int,
    locked_index: float,
    is_locking: bool,
    reject_index: int,
) -> str:
    """
    Semantic role of an option (or of a prediction) for one item.

    Parameters
    ----------
    option_index : float
        The option to classify. ``NaN`` (a parse failure when classifying a
        prediction) → ``"unanswered"``.
    correct_index : int
        The item's ``correct_answer_index``.
    locked_index : float
        The item's ``locked_config_index`` (``NaN`` for non-locking items).
    is_locking : bool
        Whether the item carries the locking property.
    reject_index : int
        The "none of the above" option index for the item
        (``n_conclusions - 1``): 4 for circle, 3 for point items.

    Returns
    -------
    str
        One of ``ROLE_ORDER``. ``correct`` is tested first, so on invalid
        items (where the reject option *is* the correct answer) choosing it is
        scored ``correct`` rather than ``nota_reject``.
    """
    if pd.isna(option_index):
        return "unanswered"
    idx = int(option_index)
    if idx == int(correct_index):
        return "correct"
    if is_locking and pd.notna(locked_index) and idx == int(locked_index):
        return "locking_lure"
    if idx == int(reject_index):
        return "nota_reject"
    return "other"


def build_item_lookup(stimuli: pd.DataFrame) -> pd.DataFrame:
    """
    One row per Experiment-2 item with the fields the role logic needs.

    Restricts to ``in_exp2`` items and derives ``reject_index`` and
    ``item_class``. Asserts the canonical 10/8/18 class split (release blocker).

    Parameters
    ----------
    stimuli : pd.DataFrame
        The full ``stimuli_phase1.csv`` table.

    Returns
    -------
    pd.DataFrame
        Columns: ``item_id, problem_number, validity, n_conclusions,
        correct_answer_index, locked_config_index, is_locking, reject_index,
        item_class``.
    """
    exp2 = stimuli[stimuli["in_exp2"].map(_to_bool)].copy()
    exp2["is_locking"] = exp2["is_locking"].map(_to_bool)
    exp2["n_conclusions"] = exp2["n_conclusions"].astype(int)
    exp2["correct_answer_index"] = exp2["correct_answer_index"].astype(int)
    exp2["locked_config_index"] = pd.to_numeric(
        exp2["locked_config_index"], errors="coerce"
    )
    exp2["reject_index"] = exp2["n_conclusions"] - 1
    exp2["item_class"] = [
        _item_class(v, lk) for v, lk in zip(exp2["validity"], exp2["is_locking"])
    ]

    counts = exp2["item_class"].value_counts().to_dict()
    if {
        k: int(counts.get(k, 0)) for k in EXPECTED_CLASS_COUNTS
    } != EXPECTED_CLASS_COUNTS:
        raise AssertionError(
            "Exp-2 item-class counts do not match the canonical locking set "
            f"(release blocker): got {counts}, expected {EXPECTED_CLASS_COUNTS}."
        )
    return exp2[
        [
            "item_id",
            "problem_number",
            "validity",
            "n_conclusions",
            "correct_answer_index",
            "locked_config_index",
            "is_locking",
            "reject_index",
            "item_class",
        ]
    ].reset_index(drop=True)


def _native_regime_of(is_instruct: object) -> str | None:
    """The project's headline regime for a model type, or None if unknown.

    Mirrors ``src/20_exp2_model_overview.py::_native_regime``: instruct/chat →
    ``verbalized_fc``, base → ``raw_logprob``. Unknown metadata → None so the
    row is simply not flagged native (never silently mis-assigned)."""
    if pd.isna(is_instruct):
        return None
    return "verbalized_fc" if bool(is_instruct) else "raw_logprob"


def model_responses(
    exp2_items: set[str], responses_path: Path | None = None
) -> pd.DataFrame:
    """
    Long per-response frame for the models, restricted to Exp-2 items.

    Parameters
    ----------
    exp2_items : set[str]
        The Exp-2 item ids to keep.
    responses_path : Path | None, default None
        Explicit responses table to read. ``None`` (the default) reads the
        canonical Phase-1 table via ``load_responses_table`` — the
        human-labeled overlay when present, exactly as ``src/23`` does.

        Pass a path to analyse a **separate bucket** that the canonical table
        does not contain, e.g. ``phase1_responses_frontier.csv``. The hosted
        frontier models live in their own results bucket and therefore never
        reach the canonical table; without this, they are silently absent from
        the locking-lure analysis rather than reported as missing.

    Returns
    -------
    pd.DataFrame
        Columns ``source, regime, cot_condition, item_id, predicted_index,
        is_native_regime`` (one row per model response).
    """
    if responses_path is None:
        resp = load_responses_table()  # labeled overlay preferred; same as src/23
    else:
        resp = pd.read_csv(responses_path, encoding="utf-8")
    resp = resp[resp["item_id"].isin(exp2_items)].copy()
    if resp.empty:
        return resp
    if "cot_condition" not in resp.columns:
        resp["cot_condition"] = "no_cot"
    resp["cot_condition"] = resp["cot_condition"].fillna("no_cot")
    resp["predicted_index"] = pd.to_numeric(resp["predicted_index"], errors="coerce")
    resp = attach_model_metadata(resp, model_col="model_id")
    resp["is_native_regime"] = [
        regime == _native_regime_of(is_instruct)
        for regime, is_instruct in zip(resp["regime"], resp["is_instruct"])
    ]
    out = resp[
        [
            "model_id",
            "regime",
            "cot_condition",
            "item_id",
            "predicted_index",
            "is_native_regime",
        ]
    ].rename(columns={"model_id": "source"})
    return out.reset_index(drop=True)


def human_responses(exp2_items: set[str]) -> pd.DataFrame:
    """
    Long per-trial frame for humans, restricted to Exp-2 items.

    Applies the paper's inclusion criteria (identical to
    ``src/09_compute_human_rates.py``) and labels the source/regime/CoT axes
    with the ``"human"`` sentinel. Returns the same columns as
    :func:`model_responses`.
    """
    raw = load_humans(experiments=(2,))
    if raw.empty:
        return pd.DataFrame(
            columns=[
                "source",
                "regime",
                "cot_condition",
                "item_id",
                "predicted_index",
                "is_native_regime",
            ]
        )
    trials = apply_paper_inclusion_criteria(raw)
    trials = trials[trials["item_id"].isin(exp2_items)].copy()
    trials["predicted_index"] = pd.to_numeric(
        trials["predicted_index"], errors="coerce"
    )
    out = pd.DataFrame(
        {
            "source": HUMAN_SOURCE,
            "regime": HUMAN_SOURCE,
            "cot_condition": HUMAN_SOURCE,
            "item_id": trials["item_id"].to_numpy(),
            "predicted_index": trials["predicted_index"].to_numpy(),
            "is_native_regime": True,
        }
    )
    return out.reset_index(drop=True)


def _assign_prediction_roles(
    combined: pd.DataFrame, lookup: pd.DataFrame
) -> pd.DataFrame:
    """Attach the per-response ``role`` (of the chosen option) to each row."""
    role_cols = [
        "item_id",
        "correct_answer_index",
        "locked_config_index",
        "is_locking",
        "reject_index",
    ]
    merged = combined.merge(lookup[role_cols], on="item_id", how="left")
    merged["role"] = [
        option_role(pred, correct, locked, is_locking, reject)
        for pred, correct, locked, is_locking, reject in zip(
            merged["predicted_index"],
            merged["correct_answer_index"],
            merged["locked_config_index"],
            merged["is_locking"],
            merged["reject_index"],
        )
    ]
    return merged


_CELL_KEYS = ["source", "regime", "cot_condition", "item_id"]


def category_table(combined: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """
    Category-share table (the stacked-bar source).

    One row per ``(source, regime, cot_condition, item_class, role)`` with the
    per-item role share averaged over the items in the class, restricted to the
    roles that can structurally occur in that class (``APPLICABLE_ROLES``).
    """
    scored = _assign_prediction_roles(combined, lookup)
    n_resp = scored.groupby(_CELL_KEYS).size().rename("n_resp")
    role_share = scored.groupby(_CELL_KEYS + ["role"]).size().rename("n").reset_index()
    role_share = role_share.merge(n_resp.reset_index(), on=_CELL_KEYS)
    role_share["share"] = role_share["n"] / role_share["n_resp"]

    # 0-fill every role so an unchosen role contributes 0 to the class average.
    wide = role_share.pivot_table(
        index=_CELL_KEYS, columns="role", values="share", fill_value=0.0
    ).reset_index()
    for role in ROLE_ORDER:
        if role not in wide.columns:
            wide[role] = 0.0
    wide = wide.merge(lookup[["item_id", "item_class"]], on="item_id")

    group_keys = ["source", "regime", "cot_condition", "item_class"]
    means = wide.groupby(group_keys)[list(ROLE_ORDER)].mean().reset_index()
    n_items = wide.groupby(group_keys).size().rename("n_items").reset_index()
    means = means.merge(n_items, on=group_keys)

    long = means.melt(
        id_vars=group_keys + ["n_items"],
        value_vars=list(ROLE_ORDER),
        var_name="role",
        value_name="share",
    )
    applicable = long.apply(
        lambda r: r["role"] in APPLICABLE_ROLES[r["item_class"]], axis=1
    )
    long = long[applicable].copy()

    native = combined[["source", "regime", "is_native_regime"]].drop_duplicates()
    long = long.merge(native, on=["source", "regime"], how="left")

    # Sort by an explicit rank rather than a Categorical dtype: the CSV round-trip
    # would drop the ordering anyway, and a Categorical group key silently makes
    # downstream ``groupby`` fabricate phantom cross-product rows (observed=False).
    return _sorted_by_class_role(
        long, ["source", "regime", "cot_condition"], with_role=True
    )


def _sorted_by_class_role(
    df: pd.DataFrame, lead_keys: list[str], *, with_role: bool
) -> pd.DataFrame:
    """Sort by ``lead_keys`` then item_class (canonical order) then role/item."""
    out = df.copy()
    out["_class_rank"] = out["item_class"].map(
        {c: i for i, c in enumerate(ITEM_CLASS_ORDER)}
    )
    sort_keys = lead_keys + ["_class_rank"]
    if with_role:
        out["_role_rank"] = out["role"].map({r: i for i, r in enumerate(ROLE_ORDER)})
        sort_keys += ["_role_rank"]
    else:
        sort_keys += ["item_id", "option_index"]
    drop = ["_class_rank"] + (["_role_rank"] if with_role else [])
    return out.sort_values(sort_keys).drop(columns=drop).reset_index(drop=True)


def per_item_option_table(combined: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """
    Per-item, per-option share table (the heatmap source).

    Emits the *full* option grid (every option ``0 .. n_conclusions-1`` for
    every ``(source, regime, cot_condition, item_id)`` cell, share 0 when the
    option went unchosen), so the dashboard can render a dense heatmap without
    re-expanding. ``share`` is the fraction of the cell's responses (including
    unanswered) that chose the option, so per-cell option shares sum to the
    cell's answer rate.
    """
    cells = combined[_CELL_KEYS + ["is_native_regime"]].drop_duplicates()
    cells = cells.merge(lookup, on="item_id", how="left")
    cells["option_index"] = cells["n_conclusions"].map(lambda n: list(range(int(n))))
    grid = cells.explode("option_index", ignore_index=True)
    grid["option_index"] = grid["option_index"].astype(int)

    answered = combined.dropna(subset=["predicted_index"]).copy()
    answered["option_index"] = answered["predicted_index"].astype(int)
    opt_counts = (
        answered.groupby(_CELL_KEYS + ["option_index"]).size().rename("n_opt")
    ).reset_index()
    n_resp = combined.groupby(_CELL_KEYS).size().rename("n_resp").reset_index()

    grid = grid.merge(opt_counts, on=_CELL_KEYS + ["option_index"], how="left")
    grid = grid.merge(n_resp, on=_CELL_KEYS)
    grid["n_opt"] = grid["n_opt"].fillna(0).astype(int)
    grid["share"] = grid["n_opt"] / grid["n_resp"]
    grid["role"] = [
        option_role(opt, correct, locked, is_locking, reject)
        for opt, correct, locked, is_locking, reject in zip(
            grid["option_index"],
            grid["correct_answer_index"],
            grid["locked_config_index"],
            grid["is_locking"],
            grid["reject_index"],
        )
    ]
    cols = [
        "source",
        "regime",
        "cot_condition",
        "is_native_regime",
        "item_id",
        "problem_number",
        "validity",
        "is_locking",
        "item_class",
        "n_conclusions",
        "option_index",
        "role",
        "share",
        "n_opt",
        "n_resp",
    ]
    return _sorted_by_class_role(
        grid[cols], ["source", "regime", "cot_condition"], with_role=False
    )


def build_tables(
    stimuli: pd.DataFrame,
    responses_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble both output tables from the stimulus table and the two sources.

    ``responses_path`` is forwarded to :func:`model_responses`; ``None`` reads
    the canonical table. Humans are always loaded from the raw trial CSVs and
    are unaffected by it, so a frontier run still gets the human comparison.

    Returns ``(categories, per_item)``."""
    lookup = build_item_lookup(stimuli)
    exp2_items = set(lookup["item_id"])
    combined = pd.concat(
        [model_responses(exp2_items, responses_path), human_responses(exp2_items)],
        ignore_index=True,
    )
    if combined.empty:
        raise RuntimeError(
            "No Exp-2 responses found for either models or humans; nothing to "
            "aggregate. Check that phase1 responses and the raw human CSVs exist."
        )
    return category_table(combined, lookup), per_item_option_table(combined, lookup)


def _print_summary(categories: pd.DataFrame) -> None:
    """Console digest: locking-lure share per source (native regime, no-CoT)."""
    native = categories[
        (categories["is_native_regime"])
        & (categories["cot_condition"].isin(["no_cot", HUMAN_SOURCE]))
        & (categories["item_class"] == "invalid_locking")
        & (categories["role"] == "locking_lure")
    ]
    if native.empty:
        return
    digest = native[["source", "share"]].sort_values("share", ascending=False).head(20)
    print("\nLocking-lure share on invalid-locking items (native regime, no-CoT):")
    print(digest.to_string(index=False, float_format="%.3f"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stimuli",
        type=Path,
        default=DEFAULT_STIMULI,
        help="Stimulus CSV carrying the in_exp2 flag and option roles.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Responses table to read. Default: the canonical Phase-1 table "
            "(human-labeled overlay if present). Pass a separate bucket's "
            "table (e.g. data/processed/phase1_responses_frontier.csv) to "
            "analyse the hosted frontier tier, which is not in the canonical "
            "table. Humans are always loaded from the raw trial CSVs, so the "
            "human comparison is present either way."
        ),
    )
    parser.add_argument(
        "--output-categories",
        type=Path,
        default=DEFAULT_CATEGORIES,
        help="Where to write the category-share table (bars source).",
    )
    parser.add_argument(
        "--output-per-item",
        type=Path,
        default=DEFAULT_PER_ITEM,
        help="Where to write the per-item option-share table (heatmap source).",
    )
    args = parser.parse_args()

    stimuli = pd.read_csv(args.stimuli, encoding="utf-8")
    categories, per_item = build_tables(stimuli, args.input)

    args.output_categories.parent.mkdir(parents=True, exist_ok=True)
    args.output_per_item.parent.mkdir(parents=True, exist_ok=True)
    categories.to_csv(args.output_categories, index=False, encoding="utf-8")
    per_item.to_csv(args.output_per_item, index=False, encoding="utf-8")

    n_sources = per_item["source"].nunique()
    for path, frame in (
        (args.output_categories, categories),
        (args.output_per_item, per_item),
    ):
        try:
            disp = path.relative_to(ROOT)
        except ValueError:
            disp = path
        print(f"Wrote {len(frame)} rows to {disp}")
    class_counts = ", ".join(f"{k}={v}" for k, v in EXPECTED_CLASS_COUNTS.items())
    print(
        f"Sources: {n_sources} ({n_sources - 1} models + humans); "
        f"item classes: {class_counts}"
    )
    _print_summary(categories)


if __name__ == "__main__":
    main()
