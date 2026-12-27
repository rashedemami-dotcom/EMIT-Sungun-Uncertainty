from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
OUT = ROOT / "12_Major_Revision" / "R20_Brightness_Sensitivity"

GROUPS = [
    "Kaolinite", "Muscovite_Illite", "Chlorite",
    "Calcite", "Iron_Oxides", "Soil_Rock",
    "Vegetation"
]

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]

print("="*72)
print("R20 - BRIGHTNESS THRESHOLD SENSITIVITY")
print("="*72)

cube = np.load(
    ROOT / "04_Preprocessed" /
    "Sungun_EMIT_Final_60m.npz"
)

valid = cube["valid_mask"].astype(bool)

paths = {
    "Shade_FCLS":
        ROOT / "05_Models" /
        "Shade_FCLS_Results.npz",

    "Restricted_MESMA":
        ROOT / "05_Models" /
        "MESMA_Results.npz",

    "Expanded_MESMA":
        ROOT / "12_Major_Revision" /
        "R19_Real_Expanded_MESMA" /
        "R19_Expanded_MESMA_Results.npz"
}

models = {}

for name, path in paths.items():

    with np.load(path, allow_pickle=True) as z:

        raw = np.asarray(
            z["raw_abundance"],
            dtype=np.float64
        )

        assert np.array_equal(
            valid, z["valid_mask"]
        )

        classes = z["classes"].astype(str).tolist()

        assert classes[:7] == GROUPS

        assert raw.shape[:2] == valid.shape
        assert raw.shape[2] in [7, 8]

        material = raw[:, :, :7]

        assert np.isfinite(material[valid]).all()

        brightness = np.full(
            valid.shape, np.nan
        )

        brightness[valid] = material[valid].sum(axis=1)

        assert brightness[valid].min() >= -1e-6
        assert brightness[valid].max() <= 1+1e-5

        rmse = np.asarray(
            z["rmse"], dtype=np.float64
        )

        assert np.isfinite(rmse[valid]).all()

        models[name] = {
            "raw": material,
            "brightness": brightness,
            "rmse": rmse
        }

print("VALID PIXELS:", valid.sum())
print("MODELS LOADED:", list(models))

# =================================================
# 1. Threshold-specific coverage and statistics
# =================================================

coverage_rows = []
group_rows = []
common_rows = []
transition_rows = []

for threshold in THRESHOLDS:

    masks = {}

    for name, data in models.items():

        b = data["brightness"]
        r = data["rmse"]

        accepted = valid & (b >= threshold)
        excluded = valid & ~accepted

        masks[name] = accepted

        norm = (
            data["raw"][accepted] /
            b[accepted, None]
        )

        assert np.allclose(
            norm.sum(axis=1),
            1.0, atol=1e-6
        )

        coverage_rows.append({
            "model": name,
            "threshold": threshold,
            "accepted_pixels": int(accepted.sum()),
            "excluded_pixels": int(excluded.sum()),
            "coverage_pct":
                100*accepted.sum()/valid.sum(),
            "accepted_area_km2":
                accepted.sum()*0.0036,
            "accepted_mean_rmse":
                np.mean(r[accepted]),
            "excluded_mean_rmse":
                np.mean(r[excluded])
                if excluded.any() else np.nan,
            "accepted_median_brightness":
                np.median(b[accepted])
        })

        for j,g in enumerate(GROUPS):

            values = 100*norm[:,j]

            group_rows.append({
                "model": name,
                "threshold": threshold,
                "group": g,
                "accepted_pixels": int(accepted.sum()),
                "mean_pct": np.mean(values),
                "median_pct": np.median(values),
                "p95_pct": np.percentile(values,95),
                "sd_pp": np.std(values)
            })

        reference = valid & (b >= 0.20)

        transition_rows.append({
            "model": name,
            "threshold": threshold,
            "added_vs_020":
                int((accepted & ~reference).sum()),
            "removed_vs_020":
                int((reference & ~accepted).sum())
        })

    # Common accepted pixels across all models

    common = valid.copy()

    for mask in masks.values():
        common &= mask

    for name,data in models.items():

        norm = (
            data["raw"][common] /
            data["brightness"][common,None]
        )

        for j,g in enumerate(GROUPS):

            common_rows.append({
                "threshold": threshold,
                "model": name,
                "group": g,
                "common_pixels": int(common.sum()),
                "mean_pct": 100*np.mean(norm[:,j]),
                "median_pct": 100*np.median(norm[:,j])
            })

coverage = pd.DataFrame(coverage_rows)
groups = pd.DataFrame(group_rows)
common = pd.DataFrame(common_rows)
transitions = pd.DataFrame(transition_rows)

coverage.to_csv(
    OUT / "R20_Coverage.csv", index=False
)

groups.to_csv(
    OUT / "R20_Group_Statistics.csv", index=False
)

common.to_csv(
    OUT / "R20_Common_Pixel_Statistics.csv", index=False
)

transitions.to_csv(
    OUT / "R20_Threshold_Transitions.csv", index=False
)

# =================================================
# 2. Abundance sensitivity relative to threshold 0.20
# =================================================

reference = groups[
    np.isclose(groups["threshold"],0.20)
][["model","group","mean_pct"]].rename(
    columns={"mean_pct":"reference_mean_pct"}
)

sensitivity = groups.merge(
    reference,
    on=["model","group"],
    validate="many_to_one"
)

sensitivity["change_vs_020_pp"] = (
    sensitivity["mean_pct"] -
    sensitivity["reference_mean_pct"]
)

sensitivity.to_csv(
    OUT / "R20_Abundance_Sensitivity.csv",
    index=False
)

# =================================================
# 3. Fixed-support control
# =================================================

fixed = valid.copy()

for data in models.values():

    fixed &= (
        data["brightness"] >= max(THRESHOLDS)
    )

fixed_rows = []

for name,data in models.items():

    norm = (
        data["raw"][fixed] /
        data["brightness"][fixed,None]
    )

    for j,g in enumerate(GROUPS):

        fixed_rows.append({
            "model": name,
            "group": g,
            "fixed_common_pixels": int(fixed.sum()),
            "mean_pct": 100*np.mean(norm[:,j])
        })

pd.DataFrame(fixed_rows).to_csv(
    OUT / "R20_Fixed_Support_Statistics.csv",
    index=False
)

# =================================================
# 4. Publication-quality charts
# =================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white"
})

colors = {
    "Shade_FCLS": "#64748B",
    "Restricted_MESMA": "#2563EB",
    "Expanded_MESMA": "#B45309"
}

labels = {
    "Shade_FCLS": "Shade-FCLS",
    "Restricted_MESMA": "Restricted MESMA",
    "Expanded_MESMA": "Expanded MESMA"
}

def save_figure(fig, name):

    for ext in ["png","pdf","svg"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

fig,ax = plt.subplots(figsize=(7.5,4.8))

for name,p in coverage.groupby("model"):

    p = p.sort_values("threshold")

    ax.plot(
        p["threshold"],
        p["coverage_pct"],
        marker="o",
        linewidth=2,
        color=colors[name],
        label=labels[name]
    )

ax.axvline(
    0.20, linestyle="--",
    color="black", linewidth=1
)

ax.set_xlabel("Brightness threshold")
ax.set_ylabel("Accepted grid pixels (%)")
ax.set_xticks(THRESHOLDS)
ax.grid(alpha=0.2)
ax.legend(frameon=False)

save_figure(fig,"R20_Coverage_Sensitivity")

# Mineral abundance sensitivity

fig,axes = plt.subplots(
    2,4,figsize=(14,7),
    constrained_layout=True
)

for j,g in enumerate(GROUPS):

    ax = axes.flat[j]

    p = groups[groups["group"] == g]

    for name,q in p.groupby("model"):

        q = q.sort_values("threshold")

        ax.plot(
            q["threshold"],
            q["mean_pct"],
            marker="o",
            linewidth=1.8,
            color=colors[name],
            label=labels[name]
        )

    ax.axvline(
        0.20, linestyle="--",
        color="black", linewidth=0.8
    )

    ax.set_title(
        f"({chr(97+j)}) {g.replace('_',' ')}"
    )

    ax.set_xlabel("Brightness threshold")
    ax.set_ylabel("Mean abundance (%)")
    ax.set_xticks(THRESHOLDS)
    ax.grid(alpha=0.15)

axes.flat[7].axis("off")

handles, legend_labels = axes.flat[0].get_legend_handles_labels()

axes.flat[7].legend(
    handles, legend_labels,
    loc="center", frameon=False
)

save_figure(fig,"R20_Group_Sensitivity")

# =================================================
# 5. Final report
# =================================================

print("\n=== COVERAGE SENSITIVITY ===")
print(coverage.round(5).to_string(index=False))

print("\n=== EXPANDED MESMA ABUNDANCE SENSITIVITY ===")

p = groups[
    groups["model"] == "Expanded_MESMA"
].pivot(
    index="group",
    columns="threshold",
    values="mean_pct"
)

print(p.round(4).to_string())

print("\n=== MAXIMUM MEAN ABUNDANCE CHANGE VS 0.20 ===")

max_change = sensitivity.groupby(
    ["model","group"]
)["change_vs_020_pp"].apply(
    lambda x: np.max(np.abs(x))
)

print(max_change.round(4).to_string())

print("\n=== THRESHOLD TRANSITIONS ===")
print(transitions.to_string(index=False))

print("\nFIXED COMMON SUPPORT:", fixed.sum())

protocol = {
    "thresholds": THRESHOLDS,
    "reference_threshold": 0.20,
    "valid_pixels": int(valid.sum()),
    "fixed_common_pixels": int(fixed.sum()),
    "model_rerun": False,
    "threshold_optimized": False,
    "interpretation":
        "Threshold changes acceptance, not raw estimates."
}

(OUT / "R20_Protocol.json").write_text(
    json.dumps(protocol,indent=2),
    encoding="utf-8"
)

print("\nR20 FINISHED")
print("NO MODELS RERUN")
print("ORIGINAL DATA PRESERVED")
print("OUTPUT:", OUT)

