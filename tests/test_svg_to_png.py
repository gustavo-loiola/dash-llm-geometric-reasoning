"""
tests/test_svg_to_png.py

Tests for ``src.stimuli.svg_to_png``: SVG → PNG conversion + caching
for the Phase 2b vision pipeline.

Skipped automatically if svglib / reportlab is not installed (covered
by the import check inside ``ensure_png`` — we surface that as a skip
rather than a failure so the rest of the test suite still passes on
machines without the optional vision dependencies).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.stimuli.svg_to_png import DEFAULT_WIDTH_PX, ensure_png


_HAS_SVGLIB = True
try:
    import reportlab.graphics.renderPM  # noqa: F401
    import svglib.svglib  # noqa: F401
except ImportError:
    _HAS_SVGLIB = False


pytestmark = pytest.mark.skipif(
    not _HAS_SVGLIB,
    reason="svglib + reportlab not installed (optional vision dep).",
)


_MINIMAL_SVG = """<?xml version='1.0' encoding='UTF-8'?>
<svg xmlns='http://www.w3.org/2000/svg' width='100' height='80' viewBox='0 0 100 80'>
  <rect x='0' y='0' width='100' height='80' fill='white'/>
  <circle cx='30' cy='40' r='20' stroke='black' fill='none'/>
  <circle cx='60' cy='40' r='15' stroke='black' fill='none'/>
</svg>
"""


def _write_svg(path: Path, content: str = _MINIMAL_SVG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_ensure_png_creates_file(tmp_path: Path) -> None:
    svg = tmp_path / "src" / "tiny.svg"
    _write_svg(svg)
    out_dir = tmp_path / "out"
    png = ensure_png(svg, out_dir=out_dir)
    assert png.exists()
    assert png.parent == out_dir
    assert png.suffix == ".png"


def test_ensure_png_respects_width(tmp_path: Path) -> None:
    svg = tmp_path / "tiny.svg"
    _write_svg(svg)
    out_dir = tmp_path / "out"
    png = ensure_png(svg, out_dir=out_dir, width_px=256)
    img = Image.open(png)
    assert img.size[0] == 256


def test_ensure_png_default_width(tmp_path: Path) -> None:
    svg = tmp_path / "tiny.svg"
    _write_svg(svg)
    png = ensure_png(svg, out_dir=tmp_path / "out")
    assert Image.open(png).size[0] == DEFAULT_WIDTH_PX


def test_ensure_png_condition_and_width_suffix(tmp_path: Path) -> None:
    """``condition="locked"`` disambiguates same-name SVGs from
    different dirs; ``width_px`` is appended so PNGs at different
    resolutions coexist as separate cache entries."""
    svg = tmp_path / "PPCC_1.svg"
    _write_svg(svg)
    out_dir = tmp_path / "out"
    png_default = ensure_png(svg, out_dir=out_dir, condition="locked")
    assert png_default.name.startswith("PPCC_1_locked_w")
    assert png_default.name.endswith(".png")
    png_768 = ensure_png(svg, out_dir=out_dir, condition="locked", width_px=768)
    png_384 = ensure_png(svg, out_dir=out_dir, condition="locked", width_px=384)
    assert png_768 != png_384  # distinct cache files


def test_ensure_png_caches_existing(tmp_path: Path) -> None:
    """Re-running with the same args returns the same PNG without
    re-rasterizing (mtime stays the same)."""
    svg = tmp_path / "tiny.svg"
    _write_svg(svg)
    out_dir = tmp_path / "out"
    first = ensure_png(svg, out_dir=out_dir)
    mtime_first = first.stat().st_mtime_ns
    second = ensure_png(svg, out_dir=out_dir)
    assert second == first
    assert second.stat().st_mtime_ns == mtime_first


def test_ensure_png_passthrough_on_png(tmp_path: Path) -> None:
    """A pre-rendered PNG must be returned as-is so the runner can
    accept either input format."""
    src_png = tmp_path / "src.png"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(src_png, format="PNG")
    out = ensure_png(src_png, out_dir=tmp_path / "should_not_be_used")
    assert out == src_png


def test_ensure_png_returns_cached_png_without_svg(tmp_path: Path) -> None:
    """The cluster case: the pre-rendered PNG is committed but the source
    SVG is absent. ensure_png must return the cached PNG without touching
    the SVG (cache check happens before the SVG-existence check)."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cached = out_dir / "PPCC_1_locked_w768.png"
    Image.new("RGB", (768, 600), (255, 255, 255)).save(cached, format="PNG")
    missing_svg = tmp_path / "experiments" / "img_locked" / "PPCC_1.svg"  # absent
    out = ensure_png(missing_svg, out_dir=out_dir, condition="locked", width_px=768)
    assert out == cached


def test_ensure_png_missing_input_raises(tmp_path: Path) -> None:
    """Cache MISS + absent SVG → the only case that still raises."""
    with pytest.raises(FileNotFoundError, match="no cached PNG|No cached PNG"):
        ensure_png(tmp_path / "does_not_exist.svg", out_dir=tmp_path / "out")


def test_ensure_png_rejects_tiny_width(tmp_path: Path) -> None:
    svg = tmp_path / "tiny.svg"
    _write_svg(svg)
    with pytest.raises(ValueError, match="width_px"):
        ensure_png(svg, out_dir=tmp_path / "out", width_px=4)
