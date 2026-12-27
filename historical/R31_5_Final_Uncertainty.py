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
R21 = REV / "R21A_MC_Convergence"
R22 = REV / "R22_Final_Convergence_Figures"

OUT = REV / "R31_Final_Figures/05_Monte_Carlo_Uncertainty"
FIG = OUT / "Figures"

FIG.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite",
    "Chlorite", "Calcite",
    "Iron_Oxides", "Soil_Rock", "Vegetation"
]

SCENARIOS = [
    "Sensor_Only",
    "Endmember_Only",
    "Combined"
]

LABELS = [
    "Sensor only",
    "Within-family variability",
    "Combined"
]

COLORS = ["#3978b5", "#d69a42", "#348779"]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

def save(fig, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12
        )

    plt.close(fig)
    print("SAVED:", name)

# ==================================================
# 1. Validate completed convergence statistics
# ==================================================

fixed = pd.read_csv(
    R21 / "R21A_Fixed_Support_Convergence.csv"
)

summary = pd.read_csv(
    R22 / "R22_Convergence_Summary.csv"
)

assert len(fixed) == 84

assert set(fixed["scenario"]) == set(SCENARIOS)
assert set(fixed["group"]) == set(GROUPS)
assert set(fixed["draws"]) == {50, 100, 200, 500}
assert fixed["common_pixels"].eq(884).all()

assert not fixed.duplicated(
    ["scenario", "group", "draws"]
).any()

final = fixed.loc[fixed["draws"] == 500]

means = []

for scenario in SCENARIOS:

    sub = final.loc[
        final["scenario"] == scenario
    ]

    assert len(sub) == 7

    value = sub["mean_sd_pp"].mean()

    ref = summary.loc[
        (summary["scenario"] == scenario)
        & (summary["draws"] == 500),
        "mean_sd_pp"
    ]

    assert len(ref) == 1
    assert np.isclose(value, ref.iloc[0], atol=1e-6)

    means.append(float(value))

print("R21A STATISTICAL VALIDATION: PASS")

# ==================================================
# 2. Expanded MESMA uncertainty source comparison
# ==================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5),
    layout="constrained"
)

bars = ax.bar(
    np.arange(3),
    means,
    color=COLORS,
    width=0.58,
    edgecolor="#333333",
    linewidth=0.6
)

ax.bar_label(
    bars,
    labels=[f"{v:.3f}" for v in means],
    padding=5,
    fontsize=11,
    fontweight="bold"
)

ax.set_xticks(np.arange(3))

ax.set_xticklabels([
    "Sensor only",
    "Within-family\nvariability",
    "Combined"
])

ax.set_ylabel("Mean abundance SD (pp)")
ax.set_ylim(0, max(means) * 1.25)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.set_title(
    "Expanded MESMA: uncertainty source sensitivity\n"
    "500 draws | 884 common eligible observations",
    pad=12
)

save(fig, "R31_05_01_Expanded_Uncertainty_Sources")

# ==================================================
# 3. Recover legacy Monte Carlo spatial arrays
# ==================================================

with np.load(
    ROOT / "05_Models/Monte_Carlo_Results.npz",
    allow_pickle=False
) as d:

    classes = d["classes"].astype(str).tolist()

    valid = d["valid_mask"].astype(bool)
    inverse = d["source_inverse"]
    first = d["unique_first"]

    common = d["common_unique_mask"].astype(bool)

    legacy = {
        s: d[f"{s}_sd"].copy()
        for s in SCENARIOS
    }

    eligibility = {
        s: d[f"{s}_eligible"].astype(bool)
        for s in SCENARIOS
    }

assert classes == GROUPS
assert valid.sum() == 25855
assert len(inverse) == 25855
assert len(first) == 18712
assert common.sum() == 16211

assert np.array_equal(
    common,
    np.logical_and.reduce(
        list(eligibility.values())
    )
)

with np.load(
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    allow_pickle=False
) as d:

    cube_valid = d["valid_mask"].astype(bool)

    sr = d["source_row"][cube_valid]
    sc = d["source_col"][cube_valid]

assert np.array_equal(valid, cube_valid)

keys = np.column_stack([sr, sc])

assert np.array_equal(
    keys[first][inverse],
    keys
)

assert len(np.unique(keys[first], axis=0)) == 18712

with rasterio.open(
    ROOT / "07_Maps/FCLS_Kaolinite.tif"
) as src:

    assert src.shape == valid.shape

    bounds = src.bounds
    transform = src.transform
    crs = src.crs

assert crs.to_epsg() == 32638
assert transform.b == 0
assert transform.d == 0

extent = [
    bounds.left / 1000,
    bounds.right / 1000,
    bounds.bottom / 1000,
    bounds.top / 1000
]

def grid(values):

    a = np.full(
        valid.shape, np.nan, dtype=np.float32
    )

    a[valid] = np.asarray(values)[inverse]

    return a

# Validate units using the known legacy common-support
# means, rather than assuming fraction or percent.

reference_means = np.array([
    1.08125748,
    10.50322186,
    10.62842372
])

stored_means = np.array([
    np.mean(legacy[s][common])
    for s in SCENARIOS
])

if np.allclose(
    stored_means * 100,
    reference_means,
    atol=0.001
):

    factor = 100.0

elif np.allclose(
    stored_means,
    reference_means,
    atol=0.001
):

    factor = 1.0

else:

    raise RuntimeError(
        f"Unexpected legacy SD units: {stored_means}"
    )

maps = {}

for s in SCENARIOS:

    assert legacy[s].shape == (18712, 7)

    assert np.isfinite(legacy[s][common]).all()
    assert legacy[s][common].min() >= 0

    for j, g in enumerate(GROUPS):

        values = np.where(
            common,
            legacy[s][:, j] * factor,
            np.nan
        )

        maps[(s, g)] = grid(values)

print("LEGACY MONTE CARLO VALIDATION: PASS")

# ==================================================
# 4. Legacy uncertainty map comparison
# ==================================================

cmap = plt.get_cmap("magma").copy()
cmap.set_bad("#d9d9d9")

vmax = float(np.ceil(
    max(np.nanmax(a) for a in maps.values())
))

fig, axes = plt.subplots(
    3, 7,
    figsize=(20, 10),
    layout="constrained"
)

legacy_labels = [
    "Sensor only",
    "Endmember only",
    "Combined"
]

for i, s in enumerate(SCENARIOS):

    for j, g in enumerate(GROUPS):

        ax = axes[i, j]

        im = ax.imshow(
            maps[(s, g)],
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            interpolation="nearest"
        )

        ax.set_aspect("equal")
        ax.locator_params(nbins=3)
        ax.tick_params(labelsize=7)

        if i == 0:
            ax.set_title(g.replace("_", " "))

        if i == 2:
            ax.set_xlabel("Easting (km)", fontsize=8)
        else:
            ax.tick_params(labelbottom=False)

        if j == 0:

            ax.set_ylabel(
                legacy_labels[i] + "\nNorthing (km)"
            )

        else:

            ax.tick_params(labelleft=False)

fig.colorbar(
    im,
    ax=list(axes.ravel()),
    shrink=0.75,
    label="Abundance SD (pp)"
)

fig.suptitle(
    "Legacy Monte Carlo experiment: spatial uncertainty\n"
    "50 draws | 16,211 common eligible source observations",
    fontsize=15,
    fontweight="bold"
)

save(fig, "R31_05_02_Legacy_Uncertainty_Maps")

# ==================================================
# 5. Expanded Monte Carlo sample locations
# ==================================================

with np.load(
    R21 / "R21A_Checkpoint.npz",
    allow_pickle=False
) as d:

    selected = d["selected"]
    accepted = d["accepted"]
    finished = d["finished"]

assert selected.shape == (1000,)
assert accepted.shape == (3, 500, 1000)
assert finished.shape == (500,)
assert finished.all()

assert len(np.unique(selected)) == 1000
assert selected.min() >= 0
assert selected.max() < 18712

# Reproduce the fixed eligibility support across
# all scenarios and all four convergence prefixes.

fixed_support = np.ones(1000, dtype=bool)

for n in [50, 100, 200, 500]:

    fixed_support &= (
        accepted[:, :n, :].mean(axis=1) >= 0.8
    ).all(axis=0)

assert fixed_support.sum() == 884

# Verify the selected indices against the saved
# observation table before plotting locations.

selected_table = pd.read_csv(
    R21 / "R21A_Selected_Observations.csv"
)

assert len(selected_table) == 1000

required = {"source_row", "source_col"}

if required.issubset(selected_table.columns):

    saved_keys = selected_table[
        ["source_row", "source_col"]
    ].to_numpy()

    recovered_keys = keys[first[selected]]

    assert np.array_equal(
        saved_keys, recovered_keys
    ), "Selected observation mapping mismatch"

else:

    print("SELECTED TABLE COLUMNS:",
          selected_table.columns.tolist())

    raise RuntimeError(
        "Sample coordinate provenance must be verified "
        "before plotting."
    )

rows, cols = np.where(valid)

representative = first[selected]

x, y = rasterio.transform.xy(
    transform,
    rows[representative],
    cols[representative],
    offset="center"
)

x = np.asarray(x) / 1000
y = np.asarray(y) / 1000

background = np.where(valid, 1.0, np.nan)

fig, ax = plt.subplots(
    figsize=(8, 7.5),
    layout="constrained"
)

ax.imshow(
    background,
    extent=extent,
    origin="upper",
    cmap="Greys",
    vmin=0,
    vmax=5,
    interpolation="nearest"
)

ax.scatter(
    x[~fixed_support],
    y[~fixed_support],
    s=11,
    marker="x",
    color="#b2182b",
    linewidths=0.7,
    label="Outside fixed support (116)"
)

ax.scatter(
    x[fixed_support],
    y[fixed_support],
    s=9,
    color="#2166ac",
    alpha=0.85,
    linewidths=0,
    label="Common eligible sample (884)"
)

ax.set_xlim(extent[:2])
ax.set_ylim(extent[2:])
ax.set_aspect("equal")

ax.set_xlabel("Easting (km)")
ax.set_ylabel("Northing (km)")

ax.legend(
    loc="upper right",
    fontsize=9,
    framealpha=0.95
)

ax.set_title(
    "Expanded MESMA Monte Carlo sample distribution\n"
    "1,000 selected source observations | 500 draws"
)

save(fig, "R31_05_03_MC_Sample_Distribution")

# ==================================================
# 6. Final report
# ==================================================

report = {
    "status": "PASS",
    "legacy_draws": 50,
    "legacy_unique_observations": 18712,
    "legacy_common_observations": 16211,
    "expanded_draws": 500,
    "expanded_selected_observations": 1000,
    "expanded_fixed_support": 884,
    "expanded_mean_sd_pp": dict(
        zip(SCENARIOS, means)
    ),
    "legacy_sd_conversion_factor": factor,
    "new_figures": 3,
    "reused_R22_figures": 2,
    "reused_legacy_geotiffs": 18,
    "formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "monte_carlo_rerun": False,
    "model_rerun": False,
    "limitations": [
        "Legacy and expanded protocols differ.",
        "Expanded uncertainty is sample-based.",
        "No full-scene expanded uncertainty interpolation.",
        "Uncertainty sources are not additive variance components.",
        "No field calibration of uncertainty."
    ]
}

(OUT / "R31_5_Final_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

print("R31.5 COMPLETED")
print("NO MONTE CARLO RERUN")
print("NO MODEL RERUN")
print("OUTPUT:", OUT)
