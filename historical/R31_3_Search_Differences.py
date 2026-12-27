from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

OUT = REV / "R31_Final_Figures/03_Search_Differences"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite",
    "Chlorite", "Calcite",
    "Iron_Oxides", "Soil_Rock", "Vegetation"
]

df = pd.read_csv(
    REV / "R26_R28_Full_Scene/03_R26_Optimality.csv"
)

assert len(df) == 18712
assert not df.duplicated(
    ["source_row", "source_col"]
).any()

with np.load(
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    allow_pickle=False
) as d:

    valid = d["valid_mask"].astype(bool)
    sr = d["source_row"]
    sc = d["source_col"]

assert valid.sum() == 25855

lookup = pd.MultiIndex.from_frame(
    df[["source_row", "source_col"]]
)

idx = lookup.get_indexer(
    pd.MultiIndex.from_arrays(
        [sr[valid], sc[valid]]
    )
)

assert (idx >= 0).all()
assert len(np.unique(idx)) == 18712

with rasterio.open(
    ROOT / "07_Maps/FCLS_Kaolinite.tif"
) as src:

    profile = src.profile.copy()
    bounds = src.bounds
    crs = src.crs

    assert src.shape == valid.shape
    assert crs.is_projected
    assert src.transform.b == 0
    assert src.transform.d == 0

def grid(values):
    a = np.full(valid.shape, np.nan, dtype=np.float32)
    a[valid] = np.asarray(values)[idx]
    return a

def write_tif(name, a, description):

    p = profile.copy()

    p.update(
        count=1,
        dtype="float32",
        nodata=-9999.0,
        compress="deflate"
    )

    with rasterio.open(OUT / name, "w", **p) as dst:

        dst.write(
            np.where(np.isfinite(a), a, -9999)
            .astype("float32"), 1
        )

        dst.set_band_description(1, description)

def read_bool(name):

    x = df[name].astype(str).str.strip().str.lower()

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    y = x.map(mapping)

    assert y.notna().all(), name

    return y.to_numpy(bool)

A = df[
    [f"{g}_approx_raw" for g in GROUPS]
].to_numpy(float)

E = df[
    [f"{g}_exhaustive_raw" for g in GROUPS]
].to_numpy(float)

ba = df["approx_brightness"].to_numpy(float)
be = df["exhaustive_brightness"].to_numpy(float)

ra = df["approx_rmse"].to_numpy(float)
re = df["exhaustive_rmse"].to_numpy(float)

assert np.isfinite(A).all()
assert np.isfinite(E).all()
assert np.isfinite(ra).all()
assert np.isfinite(re).all()

assert np.allclose(A.sum(axis=1), ba, atol=1e-6)
assert np.allclose(E.sum(axis=1), be, atol=1e-6)

aa = ba >= 0.2
ae = be >= 0.2

common = aa & ae

assert aa.sum() == 16718
assert ae.sum() == 16726
assert common.sum() == 16718

match = read_bool("optimum_match")

assert match.sum() == 18463
assert (~match).sum() == 249

gap = ra - re

assert gap.min() >= -1e-8

assert np.allclose(
    gap,
    df["absolute_gap"].to_numpy(float),
    atol=1e-8
)

relative = df["relative_gap_pct"].to_numpy(float)

assert np.isfinite(relative).all()

# Signed difference:
# Exhaustive minus approximate, percentage points.

delta = np.full_like(A, np.nan)

delta[common] = 100 * (
    E[common] / be[common, None]
    -
    A[common] / ba[common, None]
)

assert np.allclose(
    delta[common].sum(axis=1),
    0, atol=1e-5
)

signed_maps = {}
absolute_maps = {}

for j, g in enumerate(GROUPS):

    signed_maps[g] = grid(delta[:, j])
    absolute_maps[g] = grid(np.abs(delta[:, j]))

    write_tif(
        f"{g}_Signed_Difference_pp.tif",
        signed_maps[g],
        "Exhaustive minus approximate abundance (pp)"
    )

    write_tif(
        f"{g}_Absolute_Difference_pp.tif",
        absolute_maps[g],
        "Absolute abundance difference (pp)"
    )

mean_abs = np.full(len(df), np.nan)
mean_abs[common] = np.abs(delta[common]).mean(axis=1)

max_abs = np.full(len(df), np.nan)
max_abs[common] = np.abs(delta[common]).max(axis=1)

# Acceptance categories:
# 0 = both rejected
# 1 = both accepted
# 2 = exhaustive only
# 3 = approximate only

acceptance = np.zeros(len(df), dtype=int)

acceptance[common] = 1
acceptance[ae & ~aa] = 2
acceptance[aa & ~ae] = 3

extra = {
    "RMSE_Approximate": (
        grid(ra), "Approximate spectral RMSE"
    ),
    "RMSE_Exhaustive": (
        grid(re), "Exhaustive spectral RMSE"
    ),
    "RMSE_Absolute_Gap": (
        grid(gap), "Approximate minus exhaustive RMSE"
    ),
    "RMSE_Relative_Gap_Percent": (
        grid(relative), "Relative RMSE gap (%)"
    ),
    "Optimum_Mismatch": (
        grid((~match).astype(float)),
        "0 match, 1 mismatch"
    ),
    "Mean_Absolute_Abundance_Difference_pp": (
        grid(mean_abs), "Mean absolute difference (pp)"
    ),
    "Maximum_Absolute_Abundance_Difference_pp": (
        grid(max_abs), "Maximum absolute difference (pp)"
    ),
    "Acceptance_Comparison": (
        grid(acceptance), "Acceptance category"
    )
}

for name, (a, description) in extra.items():
    write_tif(name + ".tif", a, description)

print("ALL GEOTIFFS SAVED")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

extent = [
    bounds.left / 1000,
    bounds.right / 1000,
    bounds.bottom / 1000,
    bounds.top / 1000
]

def cmap(name):
    c = plt.get_cmap(name).copy()
    c.set_bad("#dedede")
    return c

def draw(ax, a, title, cm, lo, hi):

    im = ax.imshow(
        a, extent=extent,
        origin="upper",
        cmap=cm, vmin=lo, vmax=hi,
        interpolation="nearest"
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal")

    return im

def save(fig, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)
    print("SAVED:", name)

# Figure 1: signed differences, common scale.
# Preserve the full observed range.

limit = max(
    1.0,
    np.ceil(np.nanmax(np.abs(delta)))
)

fig, axes = plt.subplots(
    2, 4, figsize=(14, 7.5),
    layout="constrained"
)

axes = axes.ravel()

for j, g in enumerate(GROUPS):

    im = draw(
        axes[j], signed_maps[g],
        f"({chr(97+j)}) {g.replace('_', ' ')}",
        cmap("RdBu_r"), -limit, limit
    )

axes[7].axis("off")

axes[7].text(
    0.05, 0.8,
    "Exhaustive minus approximate\n\n"
    "Positive: higher exhaustive abundance\n"
    "Negative: lower exhaustive abundance\n"
    "Gray: outside common accepted support\n\n"
    "EMIT | Sungun | 60 m",
    transform=axes[7].transAxes,
    va="top", linespacing=1.5
)

fig.colorbar(
    im, ax=list(axes[:7]),
    shrink=0.8,
    label="Signed abundance difference (pp)"
)

fig.suptitle(
    "Spatial differences in normalized abundance",
    fontsize=15, fontweight="bold"
)

save(fig, "01_Signed_Abundance_Differences")

# Figure 2: absolute differences.

fig, axes = plt.subplots(
    2, 4, figsize=(14, 7.5),
    layout="constrained"
)

axes = axes.ravel()

for j, g in enumerate(GROUPS):

    im = draw(
        axes[j], absolute_maps[g],
        f"({chr(97+j)}) {g.replace('_', ' ')}",
        cmap("magma"), 0, limit
    )

axes[7].axis("off")

axes[7].text(
    0.05, 0.8,
    "Common accepted support\n"
    "Full observed difference range\n\n"
    "Gray: unavailable comparison\n"
    "Zero: identical abundance",
    transform=axes[7].transAxes,
    va="top", linespacing=1.5
)

fig.colorbar(
    im, ax=list(axes[:7]),
    shrink=0.8,
    label="Absolute abundance difference (pp)"
)

fig.suptitle(
    "Magnitude of abundance differences",
    fontsize=15, fontweight="bold"
)

save(fig, "02_Absolute_Abundance_Differences")

# Figure 3: RMSE comparison.

fig, axes = plt.subplots(
    2, 2, figsize=(10, 9),
    layout="constrained"
)

rmax = max(ra.max(), re.max())

items = [
    (grid(ra), "(a) Approximate RMSE",
     "viridis", rmax, "RMSE"),

    (grid(re), "(b) Exhaustive RMSE",
     "viridis", rmax, "RMSE"),

    (grid(gap), "(c) Absolute RMSE gap",
     "magma", gap.max(), "RMSE difference"),

    (grid(relative), "(d) Relative RMSE gap",
     "magma", relative.max(), "Relative gap (%)")
]

for ax, (a, title, cm, hi, label) in zip(
    axes.ravel(), items
):

    im = draw(ax, a, title, cmap(cm), 0, hi)

    fig.colorbar(
        im, ax=ax, shrink=0.8, label=label
    )

save(fig, "03_RMSE_Comparison")

# Figure 4: search mismatch and acceptance.

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5.5),
    layout="constrained"
)

cm1 = ListedColormap(["#eeeeee", "#b2182b"])
cm1.set_bad("#bdbdbd")

axes[0].imshow(
    grid((~match).astype(float)),
    extent=extent, origin="upper",
    cmap=cm1,
    norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
    interpolation="nearest"
)

axes[0].set_title("(a) Search optimality")

axes[0].legend(
    handles=[
        Patch(color="#eeeeee", label="Matched"),
        Patch(color="#b2182b", label="Nonmatched"),
        Patch(color="#bdbdbd", label="No data")
    ],
    loc="upper right", fontsize=8
)

colors = [
    "#bdbdbd", "#d9f0d3",
    "#2166ac", "#b2182b"
]

cm2 = ListedColormap(colors)
cm2.set_bad("#ffffff")

axes[1].imshow(
    grid(acceptance),
    extent=extent, origin="upper",
    cmap=cm2,
    norm=BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5], 4
    ),
    interpolation="nearest"
)

axes[1].set_title("(b) Acceptance comparison")

axes[1].legend(
    handles=[
        Patch(color=colors[0], label="Both rejected"),
        Patch(color=colors[1], label="Both accepted"),
        Patch(color=colors[2], label="Exhaustive only"),
        Patch(color=colors[3], label="Approximate only"),
        Patch(
            facecolor="white", edgecolor="gray",
            label="No data"
        )
    ],
    loc="upper right", fontsize=8
)

for ax in axes:
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal")

save(fig, "04_Search_Mismatch_and_Acceptance")

# Figure 5: overall abundance discrepancy.

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5.5),
    layout="constrained"
)

for ax, a, title in [
    (axes[0], grid(mean_abs),
     "(a) Mean absolute difference"),
    (axes[1], grid(max_abs),
     "(b) Maximum absolute difference")
]:

    im = draw(
        ax, a, title,
        cmap("magma"), 0, limit
    )

    fig.colorbar(
        im, ax=ax, shrink=0.8,
        label="Abundance difference (pp)"
    )

save(fig, "05_Overall_Abundance_Discrepancy")

summary = []

for j, g in enumerate(GROUPS):

    x = delta[common, j]

    summary.append({
        "group": g,
        "mean_signed_pp": float(x.mean()),
        "mean_absolute_pp": float(np.abs(x).mean()),
        "p95_absolute_pp": float(
            np.percentile(np.abs(x), 95)
        ),
        "max_absolute_pp": float(np.abs(x).max())
    })

pd.DataFrame(summary).to_csv(
    OUT / "Group_Difference_Summary.csv",
    index=False
)

report = {
    "status": "PASS",
    "unique_observations": len(df),
    "unique_common_accepted": int(common.sum()),
    "grid_common_accepted": int(common[idx].sum()),
    "unique_nonmatched": int((~match).sum()),
    "grid_nonmatched": int((~match[idx]).sum()),
    "unique_exhaustive_only": int((ae & ~aa).sum()),
    "grid_exhaustive_only": int((ae & ~aa)[idx].sum()),
    "max_absolute_difference_pp": float(
        np.nanmax(np.abs(delta))
    ),
    "mean_absolute_rmse_gap": float(np.abs(gap).mean()),
    "geotiffs": 22,
    "figures": 5,
    "figure_formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "model_rerun": False
}

(OUT / "R31_3_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("R31.3 COMPLETED")
print("NO MODEL RERUN")
print("OUTPUT:", OUT)
