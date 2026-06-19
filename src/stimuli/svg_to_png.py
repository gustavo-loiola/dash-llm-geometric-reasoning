"""
src/stimuli/svg_to_png.py

One-shot SVG → PNG conversion helper for the Phase 2b vision pipeline.

Most multimodal models accept raster input only; the H&A 2024 Exp 4
diagrams ship as SVG. This module converts an SVG file to a PNG at a
fixed target width, caching the result so a re-run does not
re-rasterize.

Backend: ``svglib`` + ``reportlab`` — pure-Python wheels that work on
Windows without native deps. Rejected alternative ``cairosvg`` would
require the cairo native library; documented in
``docs/methodology_decisions.md`` (2026-05-30 entry).

Target dimension is **width** (not height) because the H&A Exp 4
diagrams are roughly landscape. Width is fixed at 768 px by default —
this is the standard image input size for Qwen2.5-VL and LLaVA-1.6,
and large enough to preserve diagrammatic detail (point labels A/B and
the two circles α/β remain legible at this size).

The output PNG bytes are deterministic given the SVG input (svglib +
reportlab use a fixed-seed PDF emitter), so the same SVG always
produces the same PNG bytes — which is what the runner's image-hash
cache key needs.
"""

from __future__ import annotations

from pathlib import Path

from src.config import DATA_PROCESSED

DEFAULT_PNG_DIR: Path = DATA_PROCESSED / "exp4_diagrams_png"
# Default raised then lowered for throughput. 768 was the
# original choice (matches Qwen2.5-VL's pre-processor block size and
# leaves diagrammatic detail comfortably resolvable). 384 quarters
# the vision-token count (≈600 → ≈150 visible tokens after Qwen-VL
# patch merging) which yields ~3-4× speedup on every CPU forward pass.
# The two points A/B and labels α/β stay legible at 384 px. See
# docs/methodology_decisions.md (2026-05-31 entry).
DEFAULT_WIDTH_PX: int = 384


def ensure_png(
    svg_path: Path,
    out_dir: Path = DEFAULT_PNG_DIR,
    width_px: int = DEFAULT_WIDTH_PX,
    condition: str | None = None,
) -> Path:
    """
    Convert an SVG to a cached PNG and return the PNG path.

    Parameters
    ----------
    svg_path : Path
        Source SVG file.
    out_dir : Path
        Directory the PNG is written to. Created on demand.
    width_px : int
        Target width in pixels. Aspect ratio is preserved.
    condition : str | None
        Optional suffix to disambiguate the output filename when the
        same SVG basename appears in multiple input directories
        (e.g. ``"locked"`` vs ``"nonlocked"`` for Exp 4). The output
        is ``{stem}_{condition}.png`` when provided, else ``{stem}.png``.

    Returns
    -------
    Path
        The PNG file (existing or newly written).

    Raises
    ------
    FileNotFoundError
        Only on a cache MISS where the source SVG is also absent (e.g. on
        the cluster, if the pre-rendered PNG was not committed). A cached
        PNG is returned without needing the SVG.
    ImportError
        If ``svglib`` / ``reportlab`` is not installed (cache-miss path
        only). The error message instructs the user to
        ``pip install svglib reportlab``.
    """
    if width_px < 16:
        raise ValueError(
            f"width_px must be >= 16 (got {width_px}); the model "
            "needs at least a usable image."
        )

    # Passthrough: a PNG input is already in the desired format. This
    # keeps the runner code symmetric across SVG and pre-rendered PNG
    # manifests without an extension branch upstream.
    if svg_path.suffix.lower() == ".png":
        return svg_path

    stem = svg_path.stem
    # Width is part of the filename so PNGs at different resolutions
    # coexist as separate cache entries. The runner's image-bytes
    # SHA-256 then propagates the change into the JSONL cache key.
    suffix_parts = [stem]
    if condition:
        suffix_parts.append(condition)
    suffix_parts.append(f"w{width_px}")
    name = "_".join(suffix_parts) + ".png"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / name

    # Cache hit first: a pre-rendered PNG (e.g. the committed final-run
    # 768 px set) is returned WITHOUT touching the source SVG. This is what
    # lets the ALAMBIC cluster — which has the committed PNGs but neither the
    # SVGs (gitignored under experiments/) nor svglib — score the diagrams.
    # See docs/methodology_decisions.md (2026-06-18 entry, decision (4)).
    if png_path.exists():
        return png_path

    # Only a cache MISS needs the SVG to rasterize.
    if not svg_path.exists():
        raise FileNotFoundError(
            f"No cached PNG at {png_path} and the source SVG is missing: "
            f"{svg_path}. The pre-rendered PNGs must be committed for the "
            f"cluster (run src/11b_prerender_exp4_pngs.py and git add -f them) "
            f"— the SVGs under experiments/ are not synced there."
        )
    _convert_svg_to_png(svg_path, png_path, width_px)
    return png_path


def _convert_svg_to_png(svg_path: Path, png_path: Path, width_px: int) -> None:
    """
    Rasterize ``svg_path`` to a PNG of ``width_px`` width, preserving
    aspect ratio. Uses ``svglib`` to load the SVG into a reportlab
    drawing, scales it, and emits PNG via reportlab's renderPM.
    """
    try:
        from reportlab.graphics import renderPM
        from svglib.svglib import svg2rlg
    except ImportError as exc:
        raise ImportError(
            "svglib + reportlab are required for SVG → PNG conversion. "
            "Install with: pip install svglib reportlab"
        ) from exc

    drawing = svg2rlg(str(svg_path))
    if drawing is None:
        raise ValueError(f"svg2rlg returned None for {svg_path}")

    if drawing.width <= 0 or drawing.height <= 0:
        raise ValueError(
            f"SVG {svg_path} has non-positive intrinsic size "
            f"({drawing.width} x {drawing.height})"
        )

    scale = width_px / float(drawing.width)
    drawing.width = drawing.width * scale
    drawing.height = drawing.height * scale
    drawing.scale(scale, scale)

    renderPM.drawToFile(drawing, str(png_path), fmt="PNG")
