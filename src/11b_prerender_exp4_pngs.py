"""
src/11b_prerender_exp4_pngs.py

Pre-render the 32 Exp 4 diagram PNGs (16 items × {locked, nonlocked}) from
their source SVGs, so the rasterized bytes can be committed and consumed
unchanged on the ALAMBIC cluster.

Why this exists
---------------
The source SVGs live under the gitignored ``experiments/`` tree and are
**not** synced to the cluster, and ``svglib`` is intentionally absent from
the cluster environment (``requirements-gpu.txt``). Pre-rendering locally
(where ``svglib`` is installed) and committing the PNGs means the cluster
scores against the exact bytes the runner hashes into its image-SHA-256
cache key — full provenance, no rasterization dependency on the GPU host.
Pre-registered in ``docs/methodology_decisions.md`` (2026-06-18 entry,
decision (4)).

The conversion is deterministic (svglib + reportlab fixed-seed emitter),
so re-running is a no-op once the PNGs exist.

Committing the output
---------------------
``data/processed`` is gitignored, so the rendered PNGs must be
**force-added**::

    git add -f data/processed/exp4_diagrams_png/*_w768.png

(This mirrors how the tracked ``data/processed/*.csv`` artifacts got into
the repo.) The user reviews the diff and commits.

Usage
-----
    python -m src.11b_prerender_exp4_pngs                 # 768 px (final)
    python -m src.11b_prerender_exp4_pngs --image-width 384   # validation

Inputs
------
    data/processed/exp4_visual_manifest.csv
    experiments/.../img_{locked,nonlocked}/*.svg

Outputs
-------
    data/processed/exp4_diagrams_png/{PPCC_n}_{condition}_w{width}.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, ROOT
from src.stimuli.exp4_visual import resolve_manifest_path
from src.stimuli.svg_to_png import DEFAULT_PNG_DIR, ensure_png

# The final-run width pre-registered for the GPU panel (2026-06-18 entry,
# decision (4)). Overridable for the 384 px validation comparison.
FINAL_WIDTH_PX: int = 768

DEFAULT_MANIFEST = DATA_PROCESSED / "exp4_visual_manifest.csv"


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def prerender(
    manifest: pd.DataFrame,
    out_dir: Path = DEFAULT_PNG_DIR,
    width_px: int = FINAL_WIDTH_PX,
) -> list[Path]:
    """
    Render every (item × {locked, nonlocked}) diagram to a cached PNG.

    Parameters
    ----------
    manifest : pd.DataFrame
        Loaded ``exp4_visual_manifest.csv`` with ``locked_image_path`` and
        ``nonlocked_image_path`` columns (relative POSIX paths).
    out_dir : Path
        Destination directory for the PNGs.
    width_px : int
        Target width in pixels (aspect ratio preserved).

    Returns
    -------
    list[Path]
        The 2 × len(manifest) PNG paths produced (existing or newly written),
        in manifest order.
    """
    png_paths: list[Path] = []
    for _, row in manifest.iterrows():
        for condition in ("locked", "nonlocked"):
            svg_path = resolve_manifest_path(row[f"{condition}_image_path"])
            png_paths.append(
                ensure_png(
                    svg_path,
                    out_dir=out_dir,
                    width_px=width_px,
                    condition=condition,
                )
            )
    return png_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to the Exp 4 visual manifest CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_PNG_DIR,
        help="Destination directory for the rendered PNGs.",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=FINAL_WIDTH_PX,
        help=(
            f"Target PNG width in px (default {FINAL_WIDTH_PX}, the "
            "pre-registered final-run width). PNGs at different widths "
            "coexist as separate cache entries."
        ),
    )
    args = parser.parse_args()

    manifest = pd.read_csv(
        args.manifest_csv,
        encoding="utf-8",
        keep_default_na=False,
    )

    existing_before = {p.name for p in args.out_dir.glob("*.png")}
    png_paths = prerender(manifest, out_dir=args.out_dir, width_px=args.image_width)
    n_new = sum(1 for p in png_paths if p.name not in existing_before)

    print(
        f"Rendered {len(png_paths)} PNGs at {args.image_width}px "
        f"({n_new} new, {len(png_paths) - n_new} cached) into "
        f"{_display(args.out_dir)}"
    )
    print(
        "\nThese live under the gitignored data/processed; force-add them so "
        "the cluster gets the exact bytes:\n"
        f"    git add -f {_display(args.out_dir)}/*_w{args.image_width}.png"
    )


if __name__ == "__main__":
    main()
