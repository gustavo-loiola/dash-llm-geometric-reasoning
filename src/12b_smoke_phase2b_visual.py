"""
src/12b_smoke_phase2b_visual.py

Smoke-test the Phase 2b vision panel on ALAMBIC: run each model with
``--limit 1`` and emit a structured pass/fail report so a broken family is
caught (and diagnosed) before the overnight ``run_phase2b_alambic.sbatch``.

Pre-registered gate: docs/methodology_decisions.md (2026-06-18 cross-family
amendment) requires every new family to pass a ``--limit 2`` smoke test
before it enters the panel. This driver automates that gate at ``--limit 1``
(one Exp-4 item exercises baseline + both image conditions + generation).

Design
------
Each model runs in its **own subprocess** (``python -m src.12_run_phase2b_visual
... --limit 1``), so a hard failure in one model (CUDA OOM, segfault, an
``Unrecognized configuration`` for a model the adapter can't map) does not lose
the report for the others. For each model the driver records: exit status,
wall time, a sanity inspection of the produced JSONL (score/generation row
counts, all sequence-logprobs ≤ 0, image-condition coverage, finish reasons,
whether regime-1 parsed), and — on failure — a coarse error category plus the
exception type/message scraped from stderr.

Outputs are written under a scratch dir (``results/_smoke/`` by default), so the
real ``results/raw/`` final-run tree stays pristine.

Usage
-----
    # All 8 panel models (default), 768 px, scratch output, purge weights after
    # each (respects the 200 GB HF quota — the real run re-downloads):
    python -m src.12b_smoke_phase2b_visual --cleanup

    # A subset / a single new family:
    python -m src.12b_smoke_phase2b_visual --models google/gemma-3-12b-it

Outputs
-------
    results/_smoke/smoke_report.json   (machine-readable; one record per model)
    results/_smoke/smoke_report.csv    (flat summary)
    results/_smoke/<model_slug>/exp4_visual/{scores,generations}.jsonl
    results/_smoke/<model_slug>/run.log   (full captured stdout+stderr)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.config import RESULTS, ROOT
from src.runners.phase2b_visual import model_slug

# The 8-model, 4-family panel (mirrors scripts/run_phase2b_alambic.sbatch and
# docs/methodology_decisions.md 2026-06-18). All inline-image-token VLMs.
PANEL_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
    "mistral-community/pixtral-12b",
    "llava-hf/llava-onevision-qwen2-7b-ov-hf",
)

DEFAULT_SMOKE_DIR: Path = RESULTS / "_smoke"

# Tiers that do not fit one L40S (46 GB) at bf16 → shard across both GPUs.
_SHARD_PATTERN = re.compile(r"(27b|32b)", re.IGNORECASE)


def _display(path: Path) -> str:
    """Path relative to ROOT when possible, absolute otherwise (a
    user-supplied --smoke-dir may live outside the repo)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def placement_flags(model_id: str) -> list[str]:
    """CLI placement flags for one model: accelerate sharding for the
    ~27B/32B tiers, single-GPU otherwise (mirrors the sbatch case logic)."""
    if _SHARD_PATTERN.search(model_id):
        return ["--device-map", "auto"]
    return ["--device", "cuda"]


def placement_label(model_id: str) -> str:
    return "device-map auto" if _SHARD_PATTERN.search(model_id) else "device cuda"


# Error-category keyword table, checked in order (first match wins).
_ERROR_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "missing_file",
        ("filenotfounderror", "no such file", "svg not found", "no cached png"),
    ),
    ("cuda_oom", ("out of memory", "outofmemoryerror", "cuda error: out of memory")),
    ("torchvision_missing", ("no module named 'torchvision'", "torchvision")),
    (
        "gated_auth",
        (
            "gatedrepoerror",
            "cannot access gated repo",
            "is restricted",
            "access to model",
            "401 client error",
            "repositorynotfounderror",
            "authentication",
        ),
    ),
    (
        "unrecognized_arch",
        (
            "unrecognized configuration class",
            "unrecognized model",
            "does not recognize this architecture",
            "automodelforvision2seq",
            "no model class",
        ),
    ),
    (
        "image_token_mismatch",
        (
            "image tokens",
            "image features and image tokens",
            "number of image",
            "do not match",
            "features and",
        ),
    ),
    ("chat_template", ("apply_chat_template", "chat template", "chat_template")),
)

_EXC_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception)):\s*(.*)$")


def _extract_exception(stderr: str) -> tuple[str, str]:
    """``(exc_type, exc_message)`` from the last ``SomethingError: msg`` line
    of the traceback, falling back to the last non-empty line."""
    exc_type, exc_message = "Unknown", ""
    for line in reversed(stderr.splitlines()):
        m = _EXC_LINE.match(line.strip())
        if m:
            exc_type, exc_message = m.group(1), m.group(2).strip()
            break
    if not exc_message:
        nonempty = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
        exc_message = nonempty[-1] if nonempty else ""
    return exc_type, exc_message[:300]


def classify_error(stderr: str) -> tuple[str, str, str]:
    """
    Map a captured stderr to ``(category, exc_type, exc_message)``.

    Category is keyed on the **actual exception line first** (authoritative),
    and only then on the whole log as a fallback — so an incidental keyword in
    a warning (e.g. a ``AutoModelForVision2Seq`` deprecation notice printed
    while a run later dies on a missing file) does not mislabel the failure.
    ``"other"`` when nothing matches.
    """
    exc_type, exc_message = _extract_exception(stderr)
    for text in (exc_message, stderr):
        low = text.lower()
        for name, needles in _ERROR_RULES:
            if any(n in low for n in needles):
                return name, exc_type, exc_message
    return "other", exc_type, exc_message


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def inspect_smoke_output(out_dir: Path) -> dict:
    """
    Sanity-check one model's ``--limit 1`` JSONL: row counts, the
    logprobs-≤-0 scoring contract, image-condition coverage, generation
    finish reasons, and whether regime-1 produced a parsed answer.

    Returns the metrics plus a ``warnings`` list (non-fatal but suspicious
    outcomes that downgrade ``ok`` → ``ok_with_warnings``).
    """
    scores = _read_jsonl(out_dir / "scores.jsonl")
    gens = _read_jsonl(out_dir / "generations.jsonl")

    logprobs = [r["sequence_logprob"] for r in scores if "sequence_logprob" in r]
    all_nonpos = bool(logprobs) and all(lp <= 0 for lp in logprobs)

    image_conditions = sorted(
        {r.get("image_condition") for r in scores if r.get("image_condition")}
    )
    finish_reasons = Counter(r.get("finish_reason") for r in gens)
    n_parsed = sum(1 for r in gens if r.get("parsed_index") is not None)

    warnings: list[str] = []
    if not scores:
        warnings.append("no score rows produced")
    elif not all_nonpos:
        warnings.append("some sequence_logprob > 0 (scoring contract violated)")
    if not gens:
        warnings.append("no generation rows produced")
    elif n_parsed == 0:
        warnings.append(
            "generations produced but none parsed (regime-1 verbalized-FC "
            "parser may not match this model's output format)"
        )

    return {
        "n_score_rows": len(scores),
        "n_gen_rows": len(gens),
        "all_logprobs_nonpositive": all_nonpos,
        "image_conditions": image_conditions,
        "finish_reasons": dict(finish_reasons),
        "n_parsed_generations": n_parsed,
        "warnings": warnings,
    }


def _purge_weights(model_id: str) -> None:
    """Remove one model's HF hub cache dir (respects the 200 GB quota)."""
    import os

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return
    cache = Path(hf_home) / "hub" / f"models--{model_slug(model_id)}"
    if cache.is_dir():
        shutil.rmtree(cache, ignore_errors=True)


def run_one(model_id: str, args: argparse.Namespace) -> dict:
    """Run one model's ``--limit 1`` subprocess and build its report record."""
    out_dir = args.smoke_dir / model_slug(model_id) / "exp4_visual"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "src.12_run_phase2b_visual",
        "--model",
        model_id,
        "--limit",
        "1",
        "--image-width",
        str(args.image_width),
        "--dtype",
        args.dtype,
        "--log-every",
        "1",
        "--output-dir",
        str(out_dir),
        *placement_flags(model_id),
    ]

    record: dict = {
        "model_id": model_id,
        "placement": placement_label(model_id),
        "dtype": args.dtype,
        "log_path": _display(args.smoke_dir / model_slug(model_id) / "run.log"),
    }

    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=args.timeout,
            cwd=ROOT,
        )
        returncode, stdout, stderr, timed_out = (
            proc.returncode,
            proc.stdout,
            proc.stderr,
            False,
        )
    except subprocess.TimeoutExpired as exc:
        returncode, stdout, stderr, timed_out = (
            None,
            exc.stdout or "",
            exc.stderr or "",
            True,
        )
    record["elapsed_s"] = round(time.monotonic() - start, 1)
    record["returncode"] = returncode

    log_path = args.smoke_dir / model_slug(model_id) / "run.log"
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n=== STDOUT ===\n{stdout}\n\n=== STDERR ===\n{stderr}\n",
        encoding="utf-8",
    )

    if timed_out:
        record.update(
            status="timeout",
            error_category="timeout",
            error_type="TimeoutExpired",
            error_message=f"exceeded {args.timeout}s",
        )
    elif returncode != 0:
        category, exc_type, exc_message = classify_error(stderr)
        record.update(
            status="error",
            error_category=category,
            error_type=exc_type,
            error_message=exc_message,
        )
    else:
        inspected = inspect_smoke_output(out_dir)
        record.update(inspected)
        record["status"] = "ok_with_warnings" if inspected["warnings"] else "ok"

    if args.cleanup:
        _purge_weights(model_id)
    return record


def environment_summary() -> dict:
    """Best-effort interpreter/torch/GPU provenance for the report header."""
    env: dict = {}
    try:
        import torch

        env["torch"] = torch.__version__
        env["n_gpus"] = torch.cuda.device_count()
        env["gpus"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    except Exception:  # noqa: BLE001 — provenance only
        pass
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import torchvision

        env["torchvision"] = torchvision.__version__
    except Exception:  # noqa: BLE001
        env["torchvision"] = "MISSING"
    env["python"] = sys.version.split()[0]
    return env


def _print_table(records: list[dict]) -> None:
    print(
        f"\n{'MODEL':42s} {'PLACEMENT':16s} {'STATUS':16s} {'TIME':>7s} "
        f"{'SCORES':>6s} {'GENS':>5s}  NOTE"
    )
    for r in records:
        note = ""
        if r["status"] in ("error", "timeout"):
            note = f"{r.get('error_category')}: {r.get('error_type')}: {r.get('error_message', '')[:60]}"
        elif r["status"] == "ok_with_warnings":
            note = "; ".join(r.get("warnings", []))
        print(
            f"{r['model_id']:42s} {r['placement']:16s} {r['status']:16s} "
            f"{str(r.get('elapsed_s', '?')) + 's':>7s} "
            f"{str(r.get('n_score_rows', '-')):>6s} {str(r.get('n_gen_rows', '-')):>5s}  {note}"
        )


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(PANEL_MODELS),
        help="Model ids to smoke-test (default: the 8-model panel).",
    )
    parser.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    parser.add_argument("--image-width", type=int, default=768)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16", "auto"],
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-model wall-clock cap in seconds (default 3600; covers a "
        "cold weight download of the largest tier).",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Purge each model's HF weights after its run (200 GB quota). The "
        "real run re-downloads; recommended on the cluster.",
    )
    args = parser.parse_args()
    args.smoke_dir = args.smoke_dir.resolve()
    args.smoke_dir.mkdir(parents=True, exist_ok=True)

    env = environment_summary()
    print("Phase 2b vision smoke test")
    print(f"  env: {env}")
    if env.get("torchvision") == "MISSING":
        print(
            "  [warn] torchvision is MISSING — the Qwen2.5-VL/Gemma3 image "
            "processors need it; expect torchvision_missing errors."
        )
    print(
        f"  models: {len(args.models)}   width: {args.image_width}px   "
        f"timeout: {args.timeout}s   cleanup: {args.cleanup}"
    )

    records: list[dict] = []
    for i, model_id in enumerate(args.models, 1):
        print(
            f"\n[{i}/{len(args.models)}] {model_id}  ({placement_label(model_id)}) ...",
            flush=True,
        )
        record = run_one(model_id, args)
        print(
            f"    → {record['status']}  ({record.get('elapsed_s', '?')}s)", flush=True
        )
        records.append(record)

    counts = Counter(r["status"] for r in records)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env,
        "image_width": args.image_width,
        "n_models": len(records),
        "counts": dict(counts),
        "models": records,
    }
    report_json = args.smoke_dir / "smoke_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _write_csv(records, args.smoke_dir / "smoke_report.csv")

    _print_table(records)
    print(
        f"\nSUMMARY: {counts.get('ok', 0)} ok, "
        f"{counts.get('ok_with_warnings', 0)} warn, "
        f"{counts.get('error', 0)} error, {counts.get('timeout', 0)} timeout"
    )
    print(f"Report: {_display(report_json)}")

    # Non-zero exit if any model failed outright, so the sbatch surfaces it.
    if counts.get("error", 0) or counts.get("timeout", 0):
        sys.exit(1)


def _write_csv(records: list[dict], path: Path) -> None:
    import csv

    fields = [
        "model_id",
        "placement",
        "dtype",
        "status",
        "returncode",
        "elapsed_s",
        "n_score_rows",
        "n_gen_rows",
        "all_logprobs_nonpositive",
        "n_parsed_generations",
        "error_category",
        "error_type",
        "error_message",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


if __name__ == "__main__":
    main()
