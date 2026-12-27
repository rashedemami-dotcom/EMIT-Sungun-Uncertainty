from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
BASE = ROOT / "12_Major_Revision/R31_Final_Figures"

OUT = ROOT / "12_Major_Revision/R31_Publication_Final"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite",
    "Muscovite_Illite",
    "Chlorite",
    "Calcite",
    "Iron_Oxides",
    "Soil_Rock",
    "Vegetation"
]

LABELS = [
    "Kaolinite",
    "Muscovite-Illite",
    "Chlorite",
    "Calcite",
    "Iron oxides",
    "Soil-Rock",
    "Vegetation"
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

CMAP = plt.get_cmap("viridis").copy()
CMAP.set_bad("#d9d9d9")

REF = BASE / "02_Exhaustive/Exhaustive_Kaolinite_Percent.tif"

with rasterio.open(REF) as src:

    CRS = src.crs
    TRANSFORM = src.transform
    SHAPE = src.shape
    BOUNDS = src.bounds

assert CRS.to_epsg() == 32638
assert TRANSFORM.b == 0
assert TRANSFORM.d == 0
assert TRANSFORM.a > 0
assert TRANSFORM.e < 0

EXTENT = [
    BOUNDS.left / 1000,
    BOUNDS.right / 1000,
    BOUNDS.bottom / 1000,
    BOUNDS.top / 1000
]

def read(path, band=1):

    assert path.is_file(), path

    with rasterio.open(path) as src:

        assert src.crs == CRS, path
        assert src.shape == SHAPE, path
        assert src.transform.almost_equals(
            TRANSFORM
        ), path

        a = src.read(
            band, masked=True
        ).astype("float64").filled(np.nan)

    return a

def validate_percent(a):

    valid = a[np.isfinite(a)]

    assert valid.size > 0
    assert valid.min() >= -0.001
    assert valid.max() <= 100.001

    return np.clip(a, 0, 100)

def map_elements(ax):

    ax.set_aspect("equal")

    ax.xaxis.set_major_locator(
        MaxNLocator(3)
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(3)
    )

    ax.tick_params(labelsize=8)

    # Grid north, not magnetic north

    ax.annotate(
        "",
        xy=(0.91, 0.94),
        xytext=(0.91, 0.79),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            linewidth=1.5
        )
    )

    ax.text(
        0.91, 0.955, "GN",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.85,
            pad=1
        )
    )

    # Actual 2 km grid-distance scale bar

    xmin, xmax, ymin, ymax = EXTENT

    x = xmin + 0.07*(xmax-xmin)
    y = ymin + 0.07*(ymax-ymin)

    ax.plot(
        [x, x+2], [y, y],
        color="white",
        linewidth=5,
        solid_capstyle="butt"
    )

    ax.plot(
        [x, x+2], [y, y],
        color="black",
        linewidth=2.5,
        solid_capstyle="butt"
    )

    ax.text(
        x+1,
        y+0.18,
        "2 km",
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.85,
            pad=1
        )
    )

def save(fig, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.15
        )

    plt.close(fig)
    print("SAVED:", name)

# ==================================================
# 1. Recover exhaustive abundance maps
# ==================================================

maps = {}

for g in GROUPS:

    p = BASE / "02_Exhaustive" / (
        f"Exhaustive_{g}_Percent.tif"
    )

    maps[g] = validate_percent(read(p))

masks = [
    np.isfinite(maps[g])
    for g in GROUPS
]

assert all(
    np.array_equal(masks[0], m)
    for m in masks
)

assert masks[0].sum() == 23130

stack = np.stack(
    [maps[g] for g in GROUPS]
)

assert np.allclose(
    stack[:, masks[0]].sum(axis=0),
    100,
    atol=0.01
)

print("ABUNDANCE AND SPATIAL VALIDATION: PASS")

# ==================================================
# 2. Final exhaustive abundance maps
# ==================================================

fig, axes = plt.subplots(
    2, 4,
    figsize=(15, 8),
    layout="constrained"
)

for j, g in enumerate(GROUPS):

    ax = axes.ravel()[j]

    im = ax.imshow(
        maps[g],
        extent=EXTENT,
        origin="upper",
        cmap=CMAP,
        vmin=0,
        vmax=100,
        interpolation="nearest"
    )

    ax.set_title(
        f"({chr(97+j)}) {LABELS[j]}"
    )

    map_elements(ax)

    if j >= 4:
        ax.set_xlabel("Easting (km)")

    if j % 4 == 0:
        ax.set_ylabel("Northing (km)")

axes.ravel()[7].axis("off")

axes.ravel()[7].legend(
    handles=[
        Patch(
            facecolor="#d9d9d9",
            edgecolor="#888888",
            label="No accepted estimate / NoData"
        )
    ],
    loc="center",
    frameon=False
)

fig.colorbar(
    im,
    ax=list(axes.ravel()[:7]),
    shrink=0.8,
    label="Normalized abundance (%)"
)

fig.suptitle(
    "Exhaustive Expanded MESMA | Sungun",
    fontsize=15,
    fontweight="bold"
)

save(fig, "P01_Final_Exhaustive_Abundance")

# ==================================================
# 3. Complementary low-abundance maps
# ==================================================

LOW = [
    "Kaolinite",
    "Muscovite_Illite",
    "Chlorite",
    "Calcite",
    "Soil_Rock"
]

limits = {}

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 9),
    layout="constrained"
)

for j, g in enumerate(LOW):

    a = maps[g]

    positive = a[
        np.isfinite(a) & (a > 0)
    ]

    assert positive.size > 0

    q99 = float(
        np.percentile(positive, 99)
    )

    vmax = min(
        100.0,
        max(1.0, float(np.ceil(q99)))
    )

    limits[g] = {
        "positive_p99": q99,
        "display_max_percent": vmax,
        "actual_max_percent":
            float(np.nanmax(a)),
        "pixels_above_display_max":
            int(np.sum(a > vmax))
    }

    ax = axes.ravel()[j]

    im = ax.imshow(
        a,
        extent=EXTENT,
        origin="upper",
        cmap=CMAP,
        vmin=0,
        vmax=vmax,
        interpolation="nearest"
    )

    ax.set_title(
        f"({chr(97+j)}) "
        + g.replace("_", " ")
    )

    map_elements(ax)

    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")

    fig.colorbar(
        im,
        ax=ax,
        shrink=0.75,
        extend=(
            "max"
            if np.nanmax(a) > vmax
            else "neither"
        ),
        label="Abundance (%)"
    )

axes.ravel()[5].axis("off")

axes.ravel()[5].text(
    0.05, 0.65,
    "Complementary display\n\n"
    "Group-specific colour limits\n"
    "99th percentile of positive values\n"
    "Upper-tail saturation is visual only\n"
    "Original abundance values preserved",
    transform=axes.ravel()[5].transAxes,
    va="center",
    fontsize=10,
    linespacing=1.5
)

axes.ravel()[5].legend(
    handles=[
        Patch(
            facecolor="#d9d9d9",
            label="No accepted estimate / NoData"
        )
    ],
    loc="lower left",
    frameon=False
)

fig.suptitle(
    "Spatial detail of low-abundance groups",
    fontsize=15,
    fontweight="bold"
)

save(fig, "P02_Low_Abundance_Detail")

# ==================================================
# 4. Search discrepancy maps
# ==================================================

D = BASE / "03_Search_Differences"

signed = {}
absolute = {}

for g in GROUPS:

    signed[g] = read(
        D / f"{g}_Signed_Difference_pp.tif"
    )

    absolute[g] = read(
        D / f"{g}_Absolute_Difference_pp.tif"
    )

    assert np.array_equal(
        np.isfinite(signed[g]),
        np.isfinite(absolute[g])
    )

    assert np.allclose(
        np.abs(signed[g]),
        absolute[g],
        atol=1e-4,
        equal_nan=True
    )

assert np.isfinite(
    signed[GROUPS[0]]
).sum() == 23119

for kind, data in [
    ("Signed", signed),
    ("Absolute", absolute)
]:

    cmap = plt.get_cmap(
        "RdBu_r"
        if kind == "Signed"
        else "magma"
    ).copy()

    cmap.set_bad("#d9d9d9")

    vmax = float(np.ceil(max(
        np.nanmax(np.abs(a))
        for a in data.values()
    )))

    vmin = (
        -vmax
        if kind == "Signed"
        else 0
    )

    fig, axes = plt.subplots(
        2, 4,
        figsize=(15, 8),
        layout="constrained"
    )

    for j, g in enumerate(GROUPS):

        ax = axes.ravel()[j]

        im = ax.imshow(
            data[g],
            extent=EXTENT,
            origin="upper",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest"
        )

        ax.set_title(
            f"({chr(97+j)}) {LABELS[j]}"
        )

        map_elements(ax)

        if j >= 4:
            ax.set_xlabel("Easting (km)")

        if j % 4 == 0:
            ax.set_ylabel("Northing (km)")

    axes.ravel()[7].axis("off")

    axes.ravel()[7].legend(
        handles=[
            Patch(
                facecolor="#d9d9d9",
                label="Outside common support"
            )
        ],
        loc="center",
        frameon=False
    )

    fig.colorbar(
        im,
        ax=list(axes.ravel()[:7]),
        shrink=0.8,
        label=(
            "Exhaustive minus approximate (pp)"
            if kind == "Signed"
            else "Absolute abundance difference (pp)"
        )
    )

    fig.suptitle(
        f"{kind} abundance discrepancy",
        fontsize=15,
        fontweight="bold"
    )

    save(
        fig,
        f"P03_{kind}_Search_Discrepancy"
    )

# ==================================================
# 5. Save report
# ==================================================

report = {
    "status": "PASS",
    "crs": str(CRS),
    "grid_shape": list(SHAPE),
    "exhaustive_accepted_grid_pixels": 23130,
    "search_common_grid_pixels": 23119,
    "scale_bar_km": 2,
    "north_reference": "Grid north",
    "low_abundance_display_limits": limits,
    "new_figures": 4,
    "formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "original_geotiffs_modified": False,
    "model_rerun": False,
    "optimization_rerun": False
}

(OUT / "P01_P03_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("R31.9C PART 1 COMPLETED")
print("OUTPUT:", OUT)
