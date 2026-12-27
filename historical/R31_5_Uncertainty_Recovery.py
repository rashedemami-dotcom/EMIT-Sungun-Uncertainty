from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

R21 = REV / "R21A_MC_Convergence"
R22 = REV / "R22_Final_Convergence_Figures"

OUT = REV / "R31_Final_Figures/05_Monte_Carlo_Uncertainty"

FIG = OUT / "Figures"
DATA = OUT / "Statistics"
OLD = OUT / "Legacy_Full_Scene"

for p in [FIG, DATA, OLD]:
    p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Preserve existing final figures
# --------------------------------------------------

copied = []

for stem in [
    "R22_01_MC_Convergence",
    "R22_02_Groupwise_Uncertainty"
]:

    for ext in ["png", "pdf", "svg"]:

        src = R22 / f"{stem}.{ext}"

        assert src.is_file(), src

        dst = FIG / src.name

        shutil.copy2(src, dst)

        copied.append(str(dst))

        print("REUSED:", src.name)

# --------------------------------------------------
# 2. Preserve existing statistical results
# --------------------------------------------------

sources = [
    R21 / "R21A_All_Convergence_Statistics.csv",
    R21 / "R21A_Fixed_Support_Convergence.csv",
    R21 / "R21A_Convergence_500.csv",
    R21 / "R21A_Selected_Observations.csv",
    R21 / "R21A_Protocol.json",
    R22 / "R22_Convergence_Summary.csv"
]

for src in sources:

    assert src.is_file(), src

    shutil.copy2(src, DATA / src.name)

    print("STATISTICS REUSED:", src.name)

# --------------------------------------------------
# 3. Preserve legacy full-scene figures
# --------------------------------------------------

for name in [
    "07_Final_Uncertainty.png",
    "20_Uncertainty_Source_Comparison.png",
    "21_Combined_Uncertainty_Maps.png"
]:

    src = ROOT / "08_Figures" / name

    assert src.is_file(), src

    shutil.copy2(src, OLD / name)

    print("LEGACY FIGURE REUSED:", name)

# --------------------------------------------------
# 4. Recover existing uncertainty GeoTIFFs
# --------------------------------------------------

mc_tifs = sorted(
    (ROOT / "07_Maps").rglob("MC_*.tif")
)

for src in mc_tifs:

    shutil.copy2(src, OLD / src.name)

    print("LEGACY GEOTIFF REUSED:", src.name)

print("LEGACY MC GEOTIFF COUNT:", len(mc_tifs))

# --------------------------------------------------
# 5. Inspect actual saved statistical schema
# --------------------------------------------------

fixed = pd.read_csv(
    R21 / "R21A_Fixed_Support_Convergence.csv"
)

summary = pd.read_csv(
    R22 / "R22_Convergence_Summary.csv"
)

print("\nFIXED SUPPORT COLUMNS:")
print(fixed.columns.tolist())

print(fixed.head(3).to_string(index=False))

print("\nR22 SUMMARY COLUMNS:")
print(summary.columns.tolist())

print(summary.to_string(index=False))

# --------------------------------------------------
# 6. Inspect stored Monte Carlo arrays
# --------------------------------------------------

schemas = {}

for path in [
    ROOT / "05_Models/Monte_Carlo_Results.npz",
    R21 / "R21A_Checkpoint.npz"
]:

    print("\n" + "=" * 65)
    print(path.name)
    print("=" * 65)

    schemas[path.name] = {}

    with np.load(path, allow_pickle=False) as d:

        for key in d.files:

            a = d[key]

            info = {
                "shape": list(a.shape),
                "dtype": str(a.dtype)
            }

            schemas[path.name][key] = info

            print(
                key,
                "| shape:", a.shape,
                "| dtype:", a.dtype
            )

            if a.size <= 30:
                print("VALUES:", a)

# --------------------------------------------------
# 7. Save recovery report
# --------------------------------------------------

report = {
    "status": "RECOVERY_PASS",
    "reused_final_figure_files": len(copied),
    "reused_statistical_files": len(sources),
    "reused_legacy_figures": 3,
    "reused_legacy_geotiffs": len(mc_tifs),
    "npz_schemas": schemas,
    "monte_carlo_rerun": False,
    "model_rerun": False,
    "full_scene_expanded_uncertainty": False
}

(OUT / "R31_5_Recovery_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nR31.5 RECOVERY COMPLETED")
print("NO MONTE CARLO RERUN")
print("OUTPUT:", OUT)
