"""
scripts/dashboard_public.py

Public, supervisor-facing entry point for the Phase-1 results dashboard.

This is a thin wrapper: it sets ``DASHBOARD_PUBLIC=1`` and then launches the
single source-of-truth dashboard in ``scripts/dashboard.py``, which in that
mode renders five read-only tabs — *Overview*, *Model Overview (Exp 2)*,
*Statistical Results*, *Raw Inspector* and *Vision (Exp 4)*. Compared to the
local research view it:

* pins every result-folder choice to the canonical sources (Phase 1:
  ``raw-tok1024``; Exp 4 vision: ``raw``) — no Source picker anywhere;
* drops the labelling workflows (Parse Audit tab, vision "Parse audit &
  labeling" sub-tab), i.e. the dashboard's only write paths;
* drops the Figures gallery (the vision tab embeds only its own six
  ``fig09``–``fig15`` result figures).

Point a hosting platform (e.g. Streamlit Community Cloud) at THIS file so the
hosted app is the supervisor view. Deploy checklist: ``docs/dashboard_deploy.md``.

Usage
-----
    .venv/Scripts/streamlit run scripts/dashboard_public.py

Inputs
------
    data/processed/phase1_responses_tok1024.csv   (+ *_labeled.csv overlay)
    data/processed/stimuli_phase1.csv
    data/processed/human_aggregates.csv
    data/processed/human_per_item_rates.csv
    data/processed/exp4_visual_responses.csv      (+ *_labeled.csv overlay)
    data/processed/exp4_visual_manifest.csv
    data/processed/exp4_diagrams_png/*.png
    results/raw-tok1024/<model_slug>/{generations,scores}.jsonl
    results/raw/<model_slug>/exp4_visual/{generations,scores}.jsonl
    results/tables/*.csv
    results/figures/fig{09,11,12,13,14,15}_exp4_visual_*.png

Outputs
-------
    None (read-only; the manual parse-labelling write paths live only in the
    full local dashboard and are not rendered in public mode).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The public-mode gate (dashboard._public_mode) reads DASHBOARD_PUBLIC live when
# main() runs, so order vs. the import below is not load-bearing; we still set it
# up front for clarity. Force it on (not setdefault): this file's whole purpose
# is the public view, so an inherited DASHBOARD_PUBLIC=0 must not win.
os.environ["DASHBOARD_PUBLIC"] = "1"

# Make the sibling ``dashboard`` module importable regardless of how the host
# launches this file (Streamlit does not guarantee the script's directory is on
# sys.path the way ``python scripts/dashboard_public.py`` would).
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dashboard import main  # noqa: E402  (import after sys.path / env setup)

main()
