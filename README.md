# Beyond Spectral Reconstruction: Uncertainty and Identifiability of Subpixel Mineral Abundance Estimates from EMIT Data over Sungun

**R41 research code and aggregate-results archive. This is not a complete, independently validated end-to-end reproduction.**

Study: EMIT L2A acquisition 2024-10-08 (Sungun, Iran), 248 selected bands, 25,855 valid grid cells and 18,712 unique source observations. The same-scene EMIT L2B product is complementary evidence, not independent ground truth. The work assesses uncertainty and identifiability rather than validated ore grade or definitive mineral maps.

## Contents
- `sungun_private/`: exact R35-R40 analysis/figure source files from the verified compact evidence archive. The unchanged historical directory name is needed by these scripts.
- `historical/`: 23 archived scripts covering R19, R20, R21A and R26-R31, including earlier and recovery variants. See `historical/WORKFLOW.md` for their roles and dependencies. These are historical workflow components, not a verified end-to-end runner.
- `results/verified_summaries/`: five unchanged aggregate numerical summaries, authorized for public sharing under CC BY 4.0 (see `results/LICENSE.md`).
- `data/Input_Manifest.csv`: required external and privately retained inputs with checksums when available.
- `data/Historical_Input_Inventory.csv`: selected required inputs located in the original local project inventory (file sizes only; data not supplied here).
- `requirements.txt`: dependencies identified from static inspection of all 31 scripts, not a frozen or tested lockfile.
- `Code_and_Summary_SHA256.csv`: archived-source and summary SHA-256 integrity.
- `PACKAGE_SHA256.csv`: file-integrity manifest for this release candidate, excluding the manifest itself.
- `CITATION.cff`: authors, affiliations and citation metadata.
- `data/DATA_SOURCES.md`: data-source links and present access limitations.

## Reproduction of the R35-R40 revision (in a separate working copy only)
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

The R35 upstream download/alignment generator and standalone R36 random-control generator were not included in the compact evidence release. The baseline archive is a processed-result archive, not all original source code. The additional historical scripts recovered for R26-R31 are now provided, but the complete initial preprocessing, spectral-library construction, and synthetic-mixture generation workflow has not been recovered/verified. The historical workflow uses separate original project inputs; see `historical/WORKFLOW.md`.

## Verification status
All 31 Python source files were parsed and compiled without executing application code; SHA-256 checks matched the respective recovered source files, and the five existing numerical summaries were retained unchanged. Static credential-pattern screening found no obvious credential literals. This is not a security guarantee, a scientific rerun, or independent end-to-end validation. No scientific computations were rerun during the preparation of this archive.

## Authors and citation
Rashed Emami and Reyhaneh Modirzadeh, University of Tabriz, Iran. Use `CITATION.cff` to cite this research software. A release DOI may be added after an actual archival record is created; none is asserted here. The archive is not the published article or an independent field-validated mineral map.

## Licensing and data access
The authors have approved public sharing of their original code under MIT and their five aggregate numerical summary files under CC BY 4.0. See `LICENSE`, `results/LICENSE.md` and `LICENSE_REVIEW_REQUIRED.md` for scope and third-party material. The raw scenes, spectral libraries, DEM tiles, OpenStreetMap extracts, exact preprocessed arrays, private archives and unpublished manuscript are **not included**. The access manifest identifies known external/locally retained inputs, but does not itself provide them or establish complete reproducibility. A complete processed-data deposit and related data availability statement remain to be finalized before journal submission; see `data/DATA_SOURCES.md`. No external repository DOI or journal acceptance is claimed.
