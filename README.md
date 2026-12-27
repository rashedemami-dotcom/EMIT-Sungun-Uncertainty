# Beyond Spectral Reconstruction: Uncertainty and Identifiability of Subpixel Mineral Abundance Estimates from EMIT Data over Sungun

**R41 code-and-summary staging candidate; NOT a public release or a complete end-to-end reproduction.**

Study: EMIT L2A acquisition 2024-10-08 (Sungun, Iran), 248 selected bands, 25,855 valid grid cells and 18,712 unique source observations. The same-scene EMIT L2B product is complementary evidence, not independent ground truth. The work assesses uncertainty and identifiability rather than validated ore grade or definitive mineral maps.

## Contents
- `sungun_private/`: exact R35-R40 analysis/figure source files from the verified compact evidence archive. The unchanged historical directory name is needed by these scripts.
- `historical/`: archived R19, R20 and R21A scripts. These are historical workflow components, not a verified end-to-end runner.
- `results/verified_summaries/`: exact small numerical summaries, for manual publication/privacy/licensing review.
- `data/Input_Manifest.csv`: required external and privately retained inputs with checksums when available.
- `requirements.txt`: known Python dependencies, not a frozen or tested lockfile.
- `Code_and_Summary_SHA256.csv`: integrity of staged source and summaries.

## Reproduction (in a separate working copy only)
1. Restore the exact input files at the paths in `data/Input_Manifest.csv`. The original results ZIP and compact R35-R39 archive remain in the private supervisor/evidence bundle. EMIT L2A/L2B and DEM acquisition must use official authorized sources; honor third-party licenses. Do not publish private or restricted sources automatically.
2. Create a Python environment (`python -m venv .venv`) and install the listed dependencies (`python -m pip install -r requirements.txt` using the environment's Python). Record actual versions on a validated run.
3. Run from the repository root in order (these can be computationally expensive). Preserve all paths and make a working copy because the scripts write intermediate and summary files.

```text
python sungun_private/r35_compare.py
python sungun_private/r36_scene.py
python sungun_private/r37_compare.py
python sungun_private/r38_context.py
python sungun_private/r39_terrain.py
python sungun_private/r39_postcheck.py
mkdir sungun_private/r40_figures
python sungun_private/r40_figures.py
```

The R35 upstream download/alignment generator and standalone R36 random-control generator were not included in the compact evidence release. The baseline archive is a processed-result archive, not all original source code. Restore the remaining original project source, validate the environment and rerun before claiming full reproduction. No new computation or publication was performed by the packaging script.

## Before making public
Review source/summary rights, personal identifiers, credentials, citations, OSM attribution and third-party data licenses. Complete author names, ORCIDs, license and data availability statements. Create an actual archive DOI only after the authors approve release. Check anonymous-review rules before making the repository public. No license or DOI has been invented. Do not add the dissertation, manuscripts, editor materials, project inventory, credentials, raw data or third-party figure scans to this repository by default.