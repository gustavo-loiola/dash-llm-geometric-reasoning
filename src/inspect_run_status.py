"""
src/inspect_run_status.py

Read-only diagnostic: per-model run coverage + environment provenance
for the raw Phase-1 JSONL caches under a results root. This is the
one-command "what's left, and what ran where" check after each
cluster → GitHub → local sync.

Per model directory it reports:

- distinct items scored (``variant=full`` / ``full_cot``) and generated
  (``full`` / ``full_cot``), with regime-1 parse counts;
- the distinct environment combos found in row provenance (the
  ``_ENV_KEYS`` fields — legacy rows without the fields show ``?``);
- a coverage gate in the spirit of step 15: logprob-capable models are
  measured on scored ``full`` items, generate-only models (no
  ``scores.jsonl``) on answered ``full`` generations. The authoritative
  gate for the cross-family figure remains
  ``src/15_cross_family_comparison.select_complete_models`` on the
  responses table; this report is an early raw-level approximation.

It also flags cross-directory ``model_id`` collisions (the condition the
step-03 aggregator hard-errors on; see ``docs/methodology_decisions.md``,
2026-06-12 environment-policy entry).

This is a diagnostic utility, not a pipeline step — it writes nothing.

Usage
-----
    python -m src.inspect_run_status [--results-raw results/raw]
                                     [--expected-items 78]
                                     [--min-fraction 0.9]

Inputs
------
    <results-raw>/*/scores.jsonl
    <results-raw>/*/generations.jsonl

Outputs
-------
    None (writes a report to stdout).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.config import RESULTS
from src.utils import discover_model_dirs, find_model_id_collisions

DEFAULT_RESULTS_RAW = RESULTS / "raw"
DEFAULT_EXPECTED_ITEMS = 78
DEFAULT_MIN_FRACTION = 0.9

# ``device`` alone is ambiguous: with ``device_map`` set, accelerate owns
# placement and the requested ``device`` string is ignored (a sharded GPU
# run can record ``device='cpu'``). ``effective_device`` (where the input
# embeddings actually live) is recorded by adapters from 2026-06-12 on;
# older rows show ``?`` there and must be read via device+device_map.
_ENV_KEYS = (
    "device",
    "device_map",
    "effective_device",
    "torch_dtype",
    "torch_version",
    "transformers_version",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file as a list of dicts; empty list if absent."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _variant_items(rows: list[dict[str, Any]], variant: str) -> set[str]:
    """Distinct ``item_id`` values among rows of one ``variant``.

    Generation rows that pre-date the ``variant`` column are by
    construction the no-CoT regime-1 generation (same legacy rule as the
    step-03 aggregator)."""
    return {str(r["item_id"]) for r in rows if r.get("variant", "full") == variant}


def _parsed_items(gen_rows: list[dict[str, Any]], variant: str) -> set[str]:
    """Distinct items whose ``variant`` generation parsed to a letter."""
    return {
        str(r["item_id"])
        for r in gen_rows
        if r.get("variant", "full") == variant and r.get("parsed_letter") is not None
    }


def _env_combos(rows: list[dict[str, Any]]) -> set[tuple[str, ...]]:
    """
    Distinct environment combos across rows' ``sampling_params``.

    Each combo is one value per ``_ENV_KEYS`` field; missing fields
    (legacy CPU-era rows, hosted backends) read as ``"?"``. More than
    one combo within a directory means the cache mixes environments —
    worth surfacing, since logprobs are not bit-identical across them.
    """
    combos: set[tuple[str, ...]] = set()
    for r in rows:
        sp = r.get("sampling_params") or {}
        combos.add(tuple(str(sp.get(k, "?") or "?") for k in _ENV_KEYS))
    return combos


def summarize_model_dir(
    model_dir: Path,
    expected_items: int,
    min_fraction: float,
) -> dict[str, Any]:
    """
    Build the status summary for one model directory.

    Parameters
    ----------
    model_dir : Path
        A directory discovered by ``discover_model_dirs``.
    expected_items : int
        Size of the full stimulus set (78 for Phase 1).
    min_fraction : float
        Completeness-gate fraction (0.9 mirrors step 15).

    Returns
    -------
    dict
        Keys: ``model_id``, ``generate_only``, ``score_items_full``,
        ``score_items_cot``, ``gen_items_full``, ``gen_items_cot``,
        ``parsed_full``, ``parsed_cot``, ``coverage``, ``gate_pass``,
        ``env_combos``, ``dir``.
    """
    if not 0.0 < min_fraction <= 1.0:
        raise ValueError(f"min_fraction must be in (0, 1], got {min_fraction}")
    score_rows = _read_jsonl(model_dir / "scores.jsonl")
    gen_rows = _read_jsonl(model_dir / "generations.jsonl")

    model_id = None
    for rows in (score_rows, gen_rows):
        if rows:
            model_id = rows[0].get("model_id")
            break

    generate_only = not score_rows
    score_items_full = len(_variant_items(score_rows, "full"))
    gen_items_full = len(_variant_items(gen_rows, "full"))
    coverage = gen_items_full if generate_only else score_items_full

    return {
        "dir": model_dir,
        "model_id": model_id,
        "generate_only": generate_only,
        "score_items_full": score_items_full,
        "score_items_cot": len(_variant_items(score_rows, "full_cot")),
        "gen_items_full": gen_items_full,
        "gen_items_cot": len(_variant_items(gen_rows, "full_cot")),
        "parsed_full": len(_parsed_items(gen_rows, "full")),
        "parsed_cot": len(_parsed_items(gen_rows, "full_cot")),
        "coverage": coverage,
        "gate_pass": coverage >= min_fraction * expected_items,
        "env_combos": _env_combos(score_rows + gen_rows),
    }


def _format_status_line(s: dict[str, Any], expected_items: int) -> str:
    """One fixed-width coverage line for the report table."""
    name = str(s["model_id"] or s["dir"].name)
    if s["generate_only"]:
        name += " [gen-only]"
    scores = (
        "    -/-  "
        if s["generate_only"]
        else f"{s['score_items_full']:>3d}/{s['score_items_cot']:<3d}  "
    )
    gens = f"{s['gen_items_full']:>3d}/{s['gen_items_cot']:<3d}"
    parsed = f"{s['parsed_full']:>3d}/{s['parsed_cot']:<3d}"
    gate = "PASS" if s["gate_pass"] else "FAIL"
    return (
        f"{name:<55s} {scores:>9s} {gens:>9s} {parsed:>11s}   "
        f"{gate} {s['coverage']:>3d}/{expected_items}"
    )


def _print_environment_section(summaries: list[dict[str, Any]]) -> None:
    """Per-model distinct environment combos; flags mixed-env caches."""
    print(f"\nEnvironment provenance ({' / '.join(_ENV_KEYS)}):")
    for s in summaries:
        name = str(s["model_id"] or s["dir"].name)
        combos = sorted(s["env_combos"])
        if not combos:
            print(f"  {name:<55s} (no rows)")
            continue
        first, *rest = combos
        suffix = "  [MIXED ENVIRONMENTS]" if rest else ""
        print(f"  {name:<55s} {' / '.join(first)}{suffix}")
        for combo in rest:
            print(f"  {'':<55s} {' / '.join(combo)}")


def main() -> None:
    # Model outputs contain Greek letters (α, β); force UTF-8 on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-raw",
        type=Path,
        default=DEFAULT_RESULTS_RAW,
        help="Results root to scan (default: results/raw/).",
    )
    parser.add_argument(
        "--expected-items",
        type=int,
        default=DEFAULT_EXPECTED_ITEMS,
        help="Full stimulus-set size (default: 78).",
    )
    parser.add_argument(
        "--min-fraction",
        type=float,
        default=DEFAULT_MIN_FRACTION,
        help="Completeness-gate fraction, mirroring step 15 (default: 0.9).",
    )
    args = parser.parse_args()

    model_dirs = discover_model_dirs(args.results_raw)
    if not model_dirs:
        print(f"No model output directories found under {args.results_raw}")
        return

    print(
        f"Run status: {args.results_raw}  "
        f"(expected {args.expected_items} items, "
        f"gate ≥ {args.min_fraction:.0%})"
    )
    print(
        f"\n{'MODEL':<55s} {'SCORED':>9s} {'GENd':>9s} {'PARSED':>11s}   GATE"
        f"\n{'':<55s} {'no/cot':>9s} {'no/cot':>9s} {'no/cot':>11s}"
    )
    summaries = [
        summarize_model_dir(d, args.expected_items, args.min_fraction)
        for d in model_dirs
    ]
    for s in summaries:
        print(_format_status_line(s, args.expected_items))

    _print_environment_section(summaries)

    failing = [s for s in summaries if not s["gate_pass"]]
    collisions = find_model_id_collisions(model_dirs)
    print("\nIssues:")
    if not failing and not collisions:
        print("  none")
    for s in failing:
        print(
            f"  INCOMPLETE  {s['model_id'] or s['dir'].name}: "
            f"{s['coverage']}/{args.expected_items} items "
            f"({s['dir'].name})"
        )
    for model_id, dirs in sorted(collisions.items()):
        print(
            f"  COLLISION   {model_id} appears in "
            + ", ".join(d.name for d in dirs)
            + "  — step 03 will refuse to aggregate until one dir is moved"
        )


if __name__ == "__main__":
    main()
