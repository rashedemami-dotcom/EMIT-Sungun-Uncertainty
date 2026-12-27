from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

CSV = REV / "R26_R28_Full_Scene/03_R26_Optimality.csv"
CUBE = ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz"
REF = ROOT / "07_Maps/FCLS_Kaolinite.tif"

OUT = REV / "R31_Final_Figures/02_Exhaustive"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite",
    "Chlorite", "Calcite",
    "Iron_Oxides", "Soil_Rock", "Vegetation"
]

df = pd.read_csv(CSV)

assert len(df) == 18712

assert not df.duplicated(
    ["source_row", "source_col"]
).any()

with np.load(CUBE, allow_pickle=False) as d:
    valid = d["valid_mask"].astype(bool)
    sr = d["source_row"]
    sc = d["source_col"]

assert valid.sum() == 25855

with rasterio.open(REF) as src:
    profile = src.profile.copy()
    bounds = src.bounds
    crs = src.crs
    transform = src.transform
    assert src.shape == valid.shape

assert crs.is_projected
assert transform.b == 0
assert transform.d == 0

# Match by actual source coordinates, not row order.

lookup = pd.MultiIndex.from_frame(
    df[["source_row", "source_col"]]
)

keys = pd.MultiIndex.from_arrays(
    [sr[valid], sc[valid]]
)

idx = lookup.get_indexer(keys)

assert (idx >= 0).all()
assert len(np.unique(idx)) == 18712

print("SOURCE PIXEL MATCH: PASS")

raw = df[
    [f"{g}_exhaustive_raw" for g in GROUPS]
].to_numpy(float)

brightness = df["exhaustive_brightness"].to_numpy(float)
rmse = df["exhaustive_rmse"].to_numpy(float)

assert np.isfinite(raw).all()
assert np.isfinite(rmse).all()
assert np.isfinite(brightness).all()
assert raw.min() >= -1e-7
assert brightness.max() <= 1.000001

assert np.allclose(
    raw.sum(axis=1), brightness,
    atol=1e-6
)

accepted = brightness >= 0.2

assert accepted.sum() == 16726

abundance = np.full_like(raw, np.nan)

abundance[accepted] = (
    raw[accepted] /
    brightness[accepted, None] * 100
)

assert np.allclose(
    abundance[accepted].sum(axis=1),
    100, atol=1e-5
)

def grid(values):
    a = np.full(valid.shape, np.nan, dtype=np.float32)
    a[valid] = values[idx]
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

maps = {}

for j, g in enumerate(GROUPS):
    a = grid(abundance[:, j])
    maps[g] = a

    write_tif(
        f"Exhaustive_{g}_Percent.tif",
        a, f"{g} normalized abundance (%)"
    )

write_tif(
    "Exhaustive_RMSE.tif",
    grid(rmse), "Spectral RMSE"
)

write_tif(
    "Exhaustive_Brightness.tif",
    grid(brightness), "Brightness"
)

write_tif(
    "Exhaustive_Acceptance.tif",
    grid(accepted.astype(float)),
    "Acceptance: 1 accepted, 0 rejected"
)

accepted_grid = grid(accepted.astype(float))

print("UNIQUE ACCEPTED:", accepted.sum())
print("GRID ACCEPTED:", np.sum(accepted_grid == 1))

# Publication figure.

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

cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("#dedede")

fig, axes = plt.subplots(
    2, 4, figsize=(14, 7.5),
    layout="constrained"
)

axes = axes.ravel()

for j, g in enumerate(GROUPS):

    ax = axes[j]

    im = ax.imshow(
        maps[g], extent=extent,
        origin="upper", cmap=cmap,
        vmin=0, vmax=100,
        interpolation="nearest"
    )

    ax.set_title(
        f"({chr(97+j)}) {g.replace('_', ' ')}",
        fontweight="bold"
    )

    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal")

axes[7].axis("off")

axes[7].text(
    0.05, 0.8,
    "Sungun study area\n"
    "EMIT | 8 October 2024\n"
    "Grid spacing: 60 m\n"
    f"{crs.to_string()}\n\n"
    "Exhaustive spectral search\n"
    "10,368 candidate matrices\n"
    "Brightness threshold: 0.20\n"
    "Gray: unavailable abundance",
    transform=axes[7].transAxes,
    va="top", linespacing=1.5
)

fig.colorbar(
    im, ax=list(axes[:7]),
    shrink=0.8,
    label="Normalized abundance (%)"
)

fig.suptitle(
    "Expanded MESMA - Exhaustive search",
    fontsize=15, fontweight="bold"
)

for ext in ["png", "pdf", "svg"]:
    fig.savefig(
        OUT / f"Exhaustive_Abundance.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

report = {
    "status": "PASS",
    "unique_observations": len(df),
    "unique_accepted": int(accepted.sum()),
    "valid_grid_pixels": int(valid.sum()),
    "accepted_grid_pixels": int(
        np.sum(accepted_grid == 1)
    ),
    "mean_unique_rmse": float(rmse.mean()),
    "brightness_threshold": 0.2,
    "geotiffs": 10,
    "figure_formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "model_rerun": False
}

(OUT / "R31_2_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("R31.2 COMPLETED")
print("NO MODEL RERUN")
print("OUTPUT:", OUT)
