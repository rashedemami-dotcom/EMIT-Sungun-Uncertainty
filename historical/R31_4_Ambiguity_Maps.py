from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import json

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

OUT = REV / "R31_Final_Figures/04_Abundance_Ambiguity"
TIF = OUT / "GeoTIFF"
FIG = OUT / "Figures"

for p in [OUT, TIF, FIG]:
    p.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite",
    "Chlorite", "Calcite",
    "Iron_Oxides", "Soil_Rock", "Vegetation"
]

TOLS = [0.1, 1.0, 5.0]

# --------------------------------------------------
# 1. Load completed results
# --------------------------------------------------

mapping = pd.read_csv(
    REV / "R26_R28_Full_Scene/03_R26_Optimality.csv"
)

discrete = pd.read_csv(
    REV / "R26_R28_Full_Scene/05_R28_Abundance_Ambiguity.csv"
)

continuous = pd.read_csv(
    REV / "R28B_Full_Scene/03_Full_Scene_Bounds.csv"
)

reference = pd.read_csv(
    REV / "R28B_Full_Scene/06_Common_Support_Comparison.csv"
)

assert len(mapping) == 18712
assert len(discrete) == 392952
assert len(continuous) == 351246
assert len(reference) == 21

assert mapping["observation_id"].is_unique

assert not mapping.duplicated(
    ["source_row", "source_col"]
).any()

KEY = [
    "observation_id",
    "relative_tolerance_pct",
    "group"
]

for df in [discrete, continuous]:

    assert not df.duplicated(KEY).any()
    assert set(df["group"]) == set(GROUPS)
    assert set(df["relative_tolerance_pct"]) == set(TOLS)

    assert set(df["observation_id"]).issubset(
        set(mapping["observation_id"])
    )

assert discrete.groupby("observation_id").size().eq(21).all()
assert continuous.groupby("observation_id").size().eq(21).all()

mapping = mapping.set_index("observation_id")

ids = mapping.index.to_numpy()

expected = set(
    mapping.index[
        mapping["exhaustive_brightness"] >= 0.2
    ]
)

assert len(expected) == 16726

assert set(continuous["observation_id"]) == expected

# Verify continuous observation coordinates.

coords = mapping.loc[
    continuous["observation_id"],
    ["source_row", "source_col"]
].to_numpy()

assert np.array_equal(
    coords,
    continuous[["source_row", "source_col"]].to_numpy()
)

assert continuous["max_constraint_violation"].max() < 1e-6

lo = continuous["lower_bound_pct"].to_numpy(float)
hi = continuous["upper_bound_pct"].to_numpy(float)
ref = continuous["reference_abundance_pct"].to_numpy(float)
width = continuous["continuous_range_pp"].to_numpy(float)

assert np.isfinite(width).all()
assert np.isfinite(lo).all()
assert np.isfinite(hi).all()

assert lo.min() >= -1e-3
assert hi.max() <= 100.001
assert (hi >= lo - 1e-5).all()

assert np.allclose(
    hi - lo, width, atol=1e-4
)

assert (ref >= lo - 1e-3).all()
assert (ref <= hi + 1e-3).all()

assert (
    discrete["accepted_matrices"]
    <= discrete["near_optimal_matrices"]
).all()

assert discrete["accepted_matrices"].min() >= 0

print("INPUT VALIDATION: PASS")

# --------------------------------------------------
# 2. Recover geospatial grid
# --------------------------------------------------

with np.load(
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    allow_pickle=False
) as d:

    valid = d["valid_mask"].astype(bool)
    sr = d["source_row"]
    sc = d["source_col"]

assert valid.sum() == 25855

lookup = pd.MultiIndex.from_frame(
    mapping[["source_row", "source_col"]]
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

profile.update(
    count=1,
    dtype="float32",
    nodata=-9999.0,
    compress="deflate"
)

extent = [
    bounds.left / 1000,
    bounds.right / 1000,
    bounds.bottom / 1000,
    bounds.top / 1000
]

def grid(values):

    values = np.asarray(values, dtype=float)

    assert len(values) == len(mapping)

    a = np.full(valid.shape, np.nan, dtype=np.float32)
    a[valid] = values[idx]

    return a

def write_tif(name, a, description):

    with rasterio.open(
        TIF / f"{name}.tif", "w", **profile
    ) as dst:

        dst.write(
            np.where(np.isfinite(a), a, -9999)
            .astype("float32"), 1
        )

        dst.set_band_description(1, description)

        dst.update_tags(
            units="percentage_points",
            interpretation="Feasible abundance range",
            confidence_interval="False"
        )

print("SOURCE PIXEL MATCH: PASS")

# --------------------------------------------------
# 3. Build ambiguity layers
# --------------------------------------------------

maps = {}
summary = []
geotiff_count = 0

for tol in TOLS:

    tag = str(tol).replace(".", "p")

    for g in GROUPS:

        ds = discrete.loc[
            (discrete["relative_tolerance_pct"] == tol)
            & (discrete["group"] == g)
        ].set_index("observation_id").reindex(ids)

        cs = continuous.loc[
            (continuous["relative_tolerance_pct"] == tol)
            & (continuous["group"] == g)
        ].set_index("observation_id").reindex(ids)

        dv = ds["abundance_range_pp"].to_numpy(dtype=float, copy=True)
        cv = cs["continuous_range_pp"].to_numpy(float)

        eligible = (
            ds["accepted_matrices"].to_numpy(float) > 0
        )

        dv[~eligible] = np.nan

        assert np.isfinite(dv[eligible]).all()

        for v in [dv, cv]:

            finite = np.isfinite(v)

            assert v[finite].min() >= -1e-4
            assert v[finite].max() <= 100.001

        common = np.isfinite(dv) & np.isfinite(cv)

        assert common.sum() == 16726

        assert set(ids[common]) == expected

        dc = np.where(common, dv, np.nan)

        layers = {
            "Discrete": dv,
            "Continuous": cv,
            "Discrete_Common": dc
        }

        for kind, values in layers.items():

            a = grid(values)

            maps[(kind, tol, g)] = a

            write_tif(
                f"{kind}_{tag}pct_{g}",
                a,
                f"{kind}; RMSE tolerance {tol}%; {g}; pp"
            )

            geotiff_count += 1

            x = values[np.isfinite(values)]

            summary.append({
                "ambiguity_type": kind,
                "relative_tolerance_pct": tol,
                "group": g,
                "unique_observations": len(x),
                "grid_pixels": int(np.isfinite(a).sum()),
                "mean_pp": float(x.mean()),
                "median_pp": float(np.median(x)),
                "p95_pp": float(np.percentile(x, 95)),
                "max_pp": float(x.max())
            })

        # Verify against the completed R28B summary.

        r = reference.loc[
            (reference["relative_tolerance_pct"] == tol)
            & (reference["group"] == g)
        ]

        assert len(r) == 1

        r = r.iloc[0]

        assert int(r["observations"]) == common.sum()

        assert np.isclose(
            dv[common].mean(),
            r["discrete_mean_pp"],
            atol=1e-5
        )

        assert np.isclose(
            cv[common].mean(),
            r["continuous_mean_pp"],
            atol=1e-5
        )

    print("LAYERS COMPLETED:", tol, "%")

assert geotiff_count == 63

stats = pd.DataFrame(summary)

stats.to_csv(
    OUT / "01_Ambiguity_Map_Statistics.csv",
    index=False
)

print("COMMON SUPPORT VALIDATION: PASS")
print("ALL 63 GEOTIFFS SAVED")

# --------------------------------------------------
# 4. Figure styling
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

cm = plt.get_cmap("magma").copy()
cm.set_bad("#d9d9d9")

figure_count = 0

def save(fig, name):

    global figure_count

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12
        )

    plt.close(fig)

    figure_count += 1

    print("SAVED:", name)

def draw(ax, a, title, vmax):

    im = ax.imshow(
        a,
        extent=extent,
        origin="upper",
        cmap=cm,
        vmin=0,
        vmax=vmax,
        interpolation="nearest"
    )

    ax.set_title(title, pad=5)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=7)

    ax.set_xlabel("Easting (km)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)

    return im

# --------------------------------------------------
# 5. Independent ambiguity map plates
# --------------------------------------------------

for tol in TOLS:

    tag = str(tol).replace(".", "p")

    vmax = max(
        np.nanmax(maps[(kind, tol, g)])
        for kind in ["Discrete", "Continuous"]
        for g in GROUPS
    )

    vmax = max(1.0, float(np.ceil(vmax)))

    for kind in ["Discrete", "Continuous"]:

        fig, axes = plt.subplots(
            2, 4,
            figsize=(14, 7.5),
            layout="constrained"
        )

        axes = axes.ravel()

        for j, g in enumerate(GROUPS):

            im = draw(
                axes[j],
                maps[(kind, tol, g)],
                f"({chr(97+j)}) {g.replace('_', ' ')}",
                vmax
            )

        axes[7].axis("off")

        method = (
            "Near-optimal candidate matrices"
            if kind == "Discrete"
            else "Fixed selected spectral matrix"
        )

        axes[7].text(
            0.05, 0.85,
            "Sungun | EMIT | 60 m\n\n"
            f"{method}\n"
            f"Relative RMSE tolerance: {tol:g}%\n"
            f"Shared color range: 0-{vmax:g} pp\n\n"
            "Gray: unavailable estimate\n"
            "Not a confidence interval",
            transform=axes[7].transAxes,
            va="top",
            fontsize=9,
            linespacing=1.5
        )

        fig.colorbar(
            im,
            ax=list(axes[:7]),
            shrink=0.8,
            label="Feasible abundance range (pp)"
        )

        fig.suptitle(
            f"{kind} abundance ambiguity | {tol:g}% tolerance",
            fontsize=15,
            fontweight="bold"
        )

        save(fig, f"01_{kind}_{tag}pct")

# --------------------------------------------------
# 6. Common-support comparison
# --------------------------------------------------

for tol in TOLS:

    tag = str(tol).replace(".", "p")

    vmax = max(
        np.nanmax(maps[(kind, tol, g)])
        for kind in ["Discrete_Common", "Continuous"]
        for g in GROUPS
    )

    vmax = max(1.0, float(np.ceil(vmax)))

    fig, axes = plt.subplots(
        2, 7,
        figsize=(19, 6.8),
        layout="constrained"
    )

    for i, kind in enumerate(
        ["Discrete_Common", "Continuous"]
    ):

        for j, g in enumerate(GROUPS):

            title = (
                g.replace("_", " ")
                if i == 0 else ""
            )

            im = draw(
                axes[i, j],
                maps[(kind, tol, g)],
                title,
                vmax
            )

            if j != 0:
                axes[i, j].set_ylabel("")
                axes[i, j].tick_params(labelleft=False)

    axes[0, 0].set_ylabel(
        "Discrete\nNorthing (km)"
    )

    axes[1, 0].set_ylabel(
        "Continuous\nNorthing (km)"
    )

    fig.colorbar(
        im,
        ax=list(axes.ravel()),
        shrink=0.8,
        label="Abundance range (pp)"
    )

    fig.suptitle(
        f"Common-support ambiguity comparison | "
        f"{tol:g}% RMSE tolerance\n"
        "16,726 unique source observations",
        fontsize=14,
        fontweight="bold"
    )

    save(fig, f"02_Common_Comparison_{tag}pct")

# --------------------------------------------------
# 7. Tolerance sensitivity chart
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 4,
    figsize=(13, 7.5),
    layout="constrained"
)

axes = axes.ravel()

for j, g in enumerate(GROUPS):

    ax = axes[j]

    for kind, color, marker, label in [
        ("Discrete_Common", "#2166ac", "o", "Discrete"),
        ("Continuous", "#b2182b", "s", "Continuous")
    ]:

        sub = stats.loc[
            (stats["ambiguity_type"] == kind)
            & (stats["group"] == g)
        ].sort_values("relative_tolerance_pct")

        ax.plot(
            sub["relative_tolerance_pct"],
            sub["mean_pp"],
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label=label
        )

    ax.set_xscale("log")
    ax.set_xticks(TOLS)
    ax.set_xticklabels(["0.1", "1", "5"])
    ax.set_ylim(bottom=0)

    ax.set_title(
        f"({chr(97+j)}) {g.replace('_', ' ')}"
    )

    ax.set_xlabel("Relative RMSE tolerance (%)")
    ax.set_ylabel("Mean range (pp)")
    ax.grid(alpha=0.2)

axes[7].axis("off")

handles, labels = axes[0].get_legend_handles_labels()

axes[7].legend(
    handles, labels,
    loc="upper left",
    frameon=False
)

axes[7].text(
    0.05, 0.55,
    "Common support:\n"
    "16,726 unique observations\n\n"
    "Group-specific vertical scales\n"
    "Descriptive statistics",
    transform=axes[7].transAxes,
    va="top",
    linespacing=1.5
)

fig.suptitle(
    "Sensitivity of abundance ambiguity to RMSE tolerance",
    fontsize=15,
    fontweight="bold"
)

save(fig, "03_Tolerance_Sensitivity")

# --------------------------------------------------
# 8. Mean and upper-tail ambiguity at 1%
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    layout="constrained"
)

x = np.arange(len(GROUPS))
bar_width = 0.36

for ax, metric, title in [
    (axes[0], "mean_pp", "(a) Mean ambiguity"),
    (axes[1], "p95_pp", "(b) 95th percentile")
]:

    for kind, offset, color, label in [
        ("Discrete_Common", -bar_width/2,
         "#2166ac", "Discrete"),

        ("Continuous", bar_width/2,
         "#b2182b", "Continuous")
    ]:

        sub = stats.loc[
            (stats["ambiguity_type"] == kind)
            & (stats["relative_tolerance_pct"] == 1.0)
        ].set_index("group").loc[GROUPS]

        ax.bar(
            x + offset,
            sub[metric],
            width=bar_width,
            color=color,
            label=label
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [g.replace("_", " ") for g in GROUPS],
        rotation=35,
        ha="right"
    )

    ax.set_ylabel("Abundance range (pp)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

fig.suptitle(
    "Abundance ambiguity at 1% relative RMSE tolerance",
    fontsize=14,
    fontweight="bold"
)

save(fig, "04_Mean_and_Upper_Tail_Comparison")

# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

assert figure_count == 11

report = {
    "status": "PASS",
    "unique_source_observations": 18712,
    "valid_grid_pixels": 25855,
    "common_unique_observations": 16726,
    "common_grid_pixels": int(
        np.isfinite(
            maps[("Continuous", 1.0, "Kaolinite")]
        ).sum()
    ),
    "discrete_input_records": len(discrete),
    "continuous_input_records": len(continuous),
    "relative_rmse_tolerances_pct": TOLS,
    "groups": GROUPS,
    "geotiffs": geotiff_count,
    "discrete_layers": 21,
    "continuous_layers": 21,
    "discrete_common_support_layers": 21,
    "figures": figure_count,
    "figure_formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "crs": crs.to_string(),
    "model_rerun": False,
    "optimization_rerun": False,
    "limitations": [
        "Discrete ambiguity uses candidate-wise optima.",
        "Continuous ambiguity is conditional on a fixed matrix.",
        "Neither ambiguity range is a confidence interval.",
        "The two ranges must not be added.",
        "No field abundance validation."
    ]
}

assert report["common_grid_pixels"] == 23130

(OUT / "R31_4_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

print("R31.4 COMPLETED")
print("NO MODEL RERUN")
print("NO OPTIMIZATION RERUN")
print("OUTPUT:", OUT)
