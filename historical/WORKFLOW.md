# Historical workflow and archived source

These 23 files preserve recovered original source bytes. The earlier or recovery variants are intentionally retained for provenance; do not run all variants in sequence or infer that the latest filename is necessarily the exact source of every archived result. Protocols/checkpoints can enforce input and source hashes.

| Stage | Recovered source | Role and main dependencies |
|---|---|---|
| R19 | `12_Major_Revision/R19_Real_Expanded_MESMA/R19_Real_Expanded_MESMA.py` | Expanded MESMA over the real scene; preprocessed cube, existing MESMA results and model mapping |
| R20 | `12_Major_Revision/R20_Brightness_Sensitivity/R20_Brightness_Sensitivity.py` | Brightness threshold sensitivity; original project arrays |
| R21A | `12_Major_Revision/R21A_MC_Convergence/R21A_MC_Convergence.py` | Monte Carlo convergence; cube, spectral library, model results, candidate mapping and R19 code/results |
| R26–R28 | `12_Major_Revision/R26_R28_Search_Validation/R26_R28_Benchmark.py`, `12_Major_Revision/R26_R28_Full_Scene/R26_R28_Full_Scene.py` | Approximate vs exhaustive search and discrete ambiguity; R19 protocol, solver and checkpoint, original cube/results/mapping |
| R28B | `12_Major_Revision/R28B_Continuous_Identifiability/*`, `12_Major_Revision/R28B_Full_Scene/*` | Continuous identifiability pilot and full-scene bounds; R19 and R26/28 artifacts, CVXPY and Clarabel. Original, V2, and recovery variants are retained; use the matching protocols to identify the appropriate one |
| R29 | `R29_Nonlinear_Sensitivity.py`, `R29_Nonlinear_Sensitivity_V2.py` | Nonlinear mixture sensitivity; resampled USGS library, grouped validation splits and ten R18 inputs; V2 includes migration/checkpoint logic |
| R30 | `R30_Statistical_Analysis.py` | Statistical assessment using completed R29 full results; checks for 504,000 evaluations |
| R31 | `R31_*.py` | Abundance/exhaustive/difference/ambiguity/uncertainty figures, statistical figures, review, recovery and publication packaging; derived R18–R30 outputs and reference raster geometry |

## Reproduction cautions
- `historical/` mirrors the original project-relative tree. It is an archive, not the execution root. In a separate working copy, restore its content to the matching original project tree and restore the necessary input/protocol/checkpoint files.
- Many scripts contain the original absolute Windows project root (not a credential). Review all paths and point copies to an isolated working tree before any execution. Some scripts recover, migrate, or overwrite their output/checkpoint files. Do not execute against the preserved original project. Record any portability edits; they may change source-hash validation. The R29 and R30 scripts accept a root parameter; check their CLI help/source in context before executing.
- `data/Historical_Input_Inventory.csv` lists selected source/intermediate files present in the user's original project inventory, not supplied with this repository. It is not an exhaustive dependency manifest. Their presence has been established from a file index, not independent content validation. Earlier code for initial processing and mixture generation is still not fully recovered. R35 upstream alignment and the R36 standalone random control are also missing from the archived scripts.
- Requirements are based on static imports; versions and solver configuration must be recovered from provenance or checked in a separate environment. No claim is made that the code has been rerun from this repository or that all results are independently reproducible.
- Do not redistribute third-party datasets or personal records without reviewing their terms. Keep all private input archives out of Git. Use a suitable approved data repository for eligible research data and link actual persistent identifiers after deposit.
