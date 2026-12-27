from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
MAP = ROOT / "07_Maps"
EXP = ROOT / "12_Major_Revision/R19_Real_Expanded_MESMA/Maps"
OUT = ROOT / "12_Major_Revision/R31_Final_Figures/01_Abundance"

OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite",
    "Chlorite", "Calcite",
    "Iron_Oxides", "Soil_Rock", "Vegetation"
]

MODELS = [
    "FCLS", "Shade-FCLS",
    "Restricted MESMA", "Expanded MESMA"
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

with rasterio.open(
    MAP / "FCLS_Kaolinite.tif"
) as src:
    REF = (src.shape, src.crs, src.transform)
    bounds = src.bounds
    CRS = src.crs

assert CRS is not None
assert CRS.is_projected

extent = [
    bounds.left / 1000,
    bounds.right / 1000,
    bounds.bottom / 1000,
    bounds.top / 1000
]

def read_raster(path):
    with rasterio.open(path) as src:
        assert src.shape == REF[0], path
        assert src.crs == REF[1], path
        assert src.transform.almost_equals(REF[2]), path

        a = src.read(masked=True).astype(float)
        return a.filled(np.nan), src.descriptions

def normalize_units(a, name):
    valid = a[np.isfinite(a)]

    assert valid.size > 0, name
    assert valid.min() >= -1e-4, name
    assert valid.max() <= 100.001, name

    return a

data = {m: {} for m in MODELS}

for g in GROUPS:
    data["FCLS"][g] = read_raster(
        MAP / f"FCLS_{g}.tif"
    )[0][0]

    data["Restricted MESMA"][g] = read_raster(
        MAP / f"MESMA_{g}.tif"
    )[0][0]

    data["Expanded MESMA"][g] = read_raster(
        EXP / f"Expanded_{g}_Percent.tif"
    )[0][0]

shade, descriptions = read_raster(
    MAP / "Shade_FCLS_Normalized_Abundances.tif"
)

assert shade.shape[0] == 7

print("SHADE BAND DESCRIPTIONS:", descriptions)

# Recover band order from the original model result.
with np.load(
    ROOT / "05_Models/Shade_FCLS_Results.npz",
    allow_pickle=False
) as d:

    assert "classes" in d.files, (
        "Class order unavailable; stop rather than guess."
    )

    classes = [str(x) for x in d["classes"]]

# Exclude shade from normalized material abundance.
assert classes.count("Shade") == 1, classes

classes = [c for c in classes if c != "Shade"]

assert len(classes) == 7, classes
assert set(classes) == set(GROUPS), classes

print("NORMALIZED MATERIAL CLASSES:", classes)
print("SHADE COMPONENT EXCLUDED: PASS")


if all(descriptions):
    assert list(descriptions) == classes, (
        descriptions, classes
    )

for g in GROUPS:
    data["Shade-FCLS"][g] = shade[classes.index(g)]

# Determine abundance units using closure, not maxima.
report = []

for m in MODELS:

    stack = np.stack([data[m][g] for g in GROUPS])

    valid = np.isfinite(stack).all(axis=0)

    assert valid.any(), m

    sums = stack[:, valid].sum(axis=0)
    median = float(np.median(sums))

    if np.isclose(median, 1, atol=0.01):
        factor = 100.0
    elif np.isclose(median, 100, atol=1):
        factor = 1.0
    else:
        raise RuntimeError(
            f"Unknown abundance units: {m}, {median}"
        )

    stack *= factor

    assert np.max(
        np.abs(stack[:, valid].sum(axis=0) - 100)
    ) < 0.1, m

    for j, g in enumerate(GROUPS):

        a = stack[j].copy()
        a[~valid] = np.nan

        data[m][g] = normalize_units(a, m + g)

    report.append({
        "model": m,
        "valid_pixels": int(valid.sum()),
        "conversion_factor": factor,
        "closure_median_before_conversion": median
    })

    print("DATA CHECK PASS:", m, valid.sum())

cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("#dedede")

def draw(ax, a, title):

    im = ax.imshow(
        a,
        extent=extent,
        origin="upper",
        cmap=cmap,
        vmin=0,
        vmax=100,
        interpolation="nearest"
    )

    ax.set_title(title, pad=7)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=8)

    ax.set_xlabel("Easting (km)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)

    return im

def save(fig, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12
        )

    plt.close(fig)
    print("SAVED:", name)

# Four independent model plates.

for m in MODELS:

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 7.5),
        layout="constrained"
    )

    axes = axes.ravel()

    for i, g in enumerate(GROUPS):

        im = draw(
            axes[i], data[m][g],
            f"({chr(97+i)}) {g.replace('_', ' ')}"
        )

    axes[7].axis("off")

    axes[7].text(
        0.05, 0.75,
        "Sungun study area\n"
        "EMIT | 8 October 2024\n"
        "Grid spacing: 60 m\n"
        f"{CRS.to_string()}\n\n"
        "Gray: unavailable abundance\n"
        "Grid north: upward",
        transform=axes[7].transAxes,
        fontsize=10,
        va="top",
        linespacing=1.6
    )

    fig.colorbar(
        im, ax=list(axes[:7]),
        shrink=0.8,
        label="Normalized abundance (%)"
    )

    fig.suptitle(
        f"{m} - Spectral abundance",
        fontsize=15, fontweight="bold"
    )

    save(
        fig,
        "Model_" + m.replace(" ", "_").replace("-", "_")
    )

# Seven group-wise comparison plates.

for g in GROUPS:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(8.5, 8),
        layout="constrained"
    )

    for i, (ax, m) in enumerate(
        zip(axes.ravel(), MODELS)
    ):

        im = draw(
            ax, data[m][g],
            f"({chr(97+i)}) {m}"
        )

    fig.colorbar(
        im, ax=list(axes.ravel()),
        shrink=0.8,
        label="Normalized abundance (%)"
    )

    fig.suptitle(
        g.replace("_", " "),
        fontsize=15,
        fontweight="bold"
    )

    save(fig, "Comparison_" + g)

(OUT / "R31_1_Report.json").write_text(
    json.dumps({
        "status": "PASS",
        "models": report,
        "groups": GROUPS,
        "figures": 11,
        "formats": ["PNG", "PDF", "SVG"],
        "dpi": 600,
        "color_limits_percent": [0, 100],
        "crs": CRS.to_string(),
        "expanded_search": "Approximate R19",
        "model_rerun": False
    }, indent=2),
    encoding="utf-8"
)

print("R31.1 COMPLETED")
print("NO MODEL RERUN")
print("OUTPUT:", OUT)
