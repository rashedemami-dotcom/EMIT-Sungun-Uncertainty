from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"
BASE = REV / "R31_Final_Figures"
OUT = REV / "R31_Publication_Final"

# ==================================================
# 1. Reuse verified cartographic functions
# ==================================================

previous = ROOT / "R31_9C_Publication_Maps.py"

source = previous.read_text(encoding="utf-8-sig")

tree = ast.parse(source)

nodes = []

for node in tree.body:

    if isinstance(node, ast.FunctionDef):
        continue

    nodes.append(node)

    if (
        isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "EXTENT"
            for t in node.targets
        )
    ):
        break

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in [
        "read", "validate_percent",
        "map_elements", "save"
    ]
]

assert len(functions) == 4

module = ast.Module(
    body=nodes + functions,
    type_ignores=[]
)

exec(
    compile(module, str(previous), "exec"),
    globals()
)

print("CARTOGRAPHIC FUNCTIONS RECOVERED: PASS")

created = []

def save_new(fig, name):

    save(fig, name)
    created.append(name)

def nodata_legend(ax, label):

    ax.axis("off")

    ax.legend(
        handles=[
            Patch(
                facecolor="#d9d9d9",
                edgecolor="#888888",
                label=label
            )
        ],
        loc="center",
        frameon=False
    )

# ==================================================
# 2. Four-model abundance comparison
# ==================================================

MODELS = [
    "FCLS",
    "Shade-FCLS",
    "Restricted MESMA",
    "Expanded MESMA"
]

shade_path = (
    ROOT / "07_Maps/"
    "Shade_FCLS_Normalized_Abundances.tif"
)

with rasterio.open(shade_path) as src:

    assert src.count == 7
    descriptions = list(src.descriptions)

assert set(descriptions) == set(GROUPS), descriptions

comparison = {}

for g in GROUPS:

    comparison[g] = [
        validate_percent(
            read(ROOT / f"07_Maps/FCLS_{g}.tif")
        ),
        validate_percent(
            read(
                shade_path,
                descriptions.index(g)+1
            )
        ),
        validate_percent(
            read(ROOT / f"07_Maps/MESMA_{g}.tif")
        ),
        validate_percent(
            read(
                REV / "R19_Real_Expanded_MESMA"
                / "Maps"
                / f"Expanded_{g}_Percent.tif"
            )
        )
    ]


# ABUNDANCE UNIT CONVERSION - VERIFIED

UNIT_FACTORS = [100.0, 100.0, 100.0, 1.0]
EXPECTED_CLOSURE = [1.0, 1.0, 1.0, 100.0]

for j, model in enumerate(MODELS):

    stack = np.stack([
        comparison[g][j]
        for g in GROUPS
    ])

    valid_units = np.all(
        np.isfinite(stack), axis=0
    )

    sums = stack[:, valid_units].sum(axis=0)

    assert np.allclose(
        sums,
        EXPECTED_CLOSURE[j],
        atol=0.0005
    ), f"Unexpected abundance unit: {model}"

    for g in GROUPS:

        comparison[g][j] = validate_percent(
            comparison[g][j] * UNIT_FACTORS[j]
        )

    print(
        "UNIT CONVERSION:",
        model,
        "| Factor:", UNIT_FACTORS[j],
        "| PASS"
    )


expected = [25855, 23082, 23147, 23119]

for j in range(4):

    arrays = [
        comparison[g][j]
        for g in GROUPS
    ]

    valid = np.isfinite(arrays[0])

    assert valid.sum() == expected[j]

    assert all(
        np.array_equal(
            valid, np.isfinite(a)
        )
        for a in arrays
    )

    assert np.allclose(
        np.stack(arrays)[:, valid].sum(axis=0),
        100,
        atol=0.05
    )

print("FOUR MODEL ABUNDANCE VALIDATION: PASS")

comparison_limits = {}

for j, g in enumerate(GROUPS):

    arrays = comparison[g]

    pooled = np.concatenate([
        a[np.isfinite(a) & (a > 0)]
        for a in arrays
    ])

    vmax = (
        min(
            100.0,
            max(
                1.0,
                float(np.ceil(
                    np.percentile(pooled, 99)
                ))
            )
        )
        if pooled.size
        else 1.0
    )

    comparison_limits[g] = vmax

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 9),
        layout="constrained"
    )

    for i, ax in enumerate(axes.ravel()):

        im = ax.imshow(
            arrays[i],
            extent=EXTENT,
            origin="upper",
            cmap=CMAP,
            vmin=0,
            vmax=vmax,
            interpolation="nearest"
        )

        ax.set_title(
            f"({chr(97+i)}) {MODELS[i]}"
        )

        map_elements(ax)

        if i >= 2:
            ax.set_xlabel("Easting (km)")

        if i % 2 == 0:
            ax.set_ylabel("Northing (km)")

    fig.colorbar(
        im,
        ax=list(axes.ravel()),
        shrink=0.8,
        extend=(
            "max"
            if any(
                np.nanmax(a) > vmax
                for a in arrays
            )
            else "neither"
        ),
        label="Normalized abundance (%)"
    )

    fig.legend(
        handles=[
            Patch(
                facecolor="#d9d9d9",
                label="No accepted estimate / NoData"
            )
        ],
        loc="outside lower center",
        frameon=False
    )

    fig.suptitle(
        f"{LABELS[j]}: four-model comparison\n"
        f"Common display range: 0-{vmax:g}%",
        fontsize=14,
        fontweight="bold"
    )

    save_new(fig, f"P04_Comparison_{g}")

# ==================================================
# 3. Abundance ambiguity maps
# Recover saved tables instead of rerunning solvers
# ==================================================

R26 = REV / "R26_R28_Full_Scene"
R28B = REV / "R28B_Full_Scene"

locations = pd.read_csv(
    R26 / "03_R26_Optimality.csv"
)

discrete = pd.read_csv(
    R26 / "05_R28_Abundance_Ambiguity.csv"
)

continuous = pd.read_csv(
    R28B / "03_Full_Scene_Bounds.csv"
)

assert len(locations) == 18712
assert len(discrete) == 392952
assert len(continuous) == 351246

required = {
    "observation_id",
    "relative_tolerance_pct",
    "group"
}

assert required.issubset(discrete.columns)
assert required.issubset(continuous.columns), (
    continuous.columns.tolist()
)

def range_column(df):

    candidates = [
        c for c in df.columns
        if c in [
            "abundance_range_pp",
            "range_pp",
            "continuous_range_pp",
            "interval_width_pp",
            "width_pp"
        ]
    ]

    assert len(candidates) == 1, (
        df.columns.tolist()
    )

    return candidates[0]

dcol = range_column(discrete)
ccol = range_column(continuous)

with np.load(
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    allow_pickle=False
) as d:

    valid = d["valid_mask"].astype(bool)
    sr = d["source_row"][valid]
    sc = d["source_col"][valid]

assert valid.sum() == 25855

grid_keys = pd.MultiIndex.from_arrays(
    [sr, sc]
)

source_keys = pd.MultiIndex.from_frame(
    locations[["source_row", "source_col"]]
)

assert source_keys.is_unique

idx = source_keys.get_indexer(grid_keys)

assert (idx >= 0).all()

def restore(values):

    a = np.full(
        valid.shape,
        np.nan,
        dtype=float
    )

    a[valid] = np.asarray(values)[idx]

    return a

ids = locations["observation_id"]

assert ids.is_unique

ambiguity_max = {}

for tolerance in [0.1, 1.0, 5.0]:

    arrays = {}

    for g in GROUPS:

        d = discrete.loc[
            np.isclose(
                discrete["relative_tolerance_pct"],
                tolerance
            )
            & (discrete["group"] == g)
        ].set_index("observation_id")

        c = continuous.loc[
            np.isclose(
                continuous["relative_tolerance_pct"],
                tolerance
            )
            & (continuous["group"] == g)
        ].set_index("observation_id")

        assert d.index.is_unique
        assert c.index.is_unique

        dv = d[dcol].reindex(ids).to_numpy(
            dtype=float, copy=True
        )

        cv = c[ccol].reindex(ids).to_numpy(
            dtype=float, copy=True
        )

        accepted = (
            d["accepted_matrices"]
            .reindex(ids)
            .fillna(0)
            .to_numpy() > 0
        )

        dv[~accepted] = np.nan

        common = (
            np.isfinite(dv)
            & np.isfinite(cv)
        )

        assert common.sum() == 16726

        assert dv[common].min() >= -1e-4
        assert cv[common].min() >= -1e-4

        dv[~common] = np.nan
        cv[~common] = np.nan

        arrays[g] = [
            restore(np.maximum(dv, 0)),
            restore(np.maximum(cv, 0))
        ]

        assert np.isfinite(
            arrays[g][0]
        ).sum() == 23130

    vmax = float(np.ceil(max(
        np.nanmax(a)
        for pair in arrays.values()
        for a in pair
    )))

    ambiguity_max[str(tolerance)] = vmax

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#d9d9d9")

    # Split into two readable figures per tolerance.
    for block, groups in enumerate(
        [GROUPS[:4], GROUPS[4:]],
        start=1
    ):

        fig, axes = plt.subplots(
            2, len(groups),
            figsize=(4*len(groups), 8),
            squeeze=False,
            layout="constrained"
        )

        for j, g in enumerate(groups):

            for i in range(2):

                ax = axes[i, j]

                im = ax.imshow(
                    arrays[g][i],
                    extent=EXTENT,
                    origin="upper",
                    cmap=cmap,
                    vmin=0,
                    vmax=vmax,
                    interpolation="nearest"
                )

                map_elements(ax)

                if i == 0:
                    ax.set_title(
                        g.replace("_", " ")
                    )

                if j == 0:

                    ax.set_ylabel(
                        (
                            "Discrete"
                            if i == 0
                            else "Continuous"
                        )
                        + "\nNorthing (km)"
                    )

                if i == 1:
                    ax.set_xlabel("Easting (km)")

        fig.colorbar(
            im,
            ax=list(axes.ravel()),
            shrink=0.8,
            label="Abundance range (pp)"
        )

        fig.legend(
            handles=[
                Patch(
                    facecolor="#d9d9d9",
                    label="Outside common support"
                )
            ],
            loc="outside lower center",
            frameon=False
        )

        fig.suptitle(
            f"Abundance ambiguity | RMSE tolerance "
            f"{tolerance:g}%\n"
            "16,726 common source observations",
            fontsize=14,
            fontweight="bold"
        )

        tag = str(tolerance).replace(".", "p")

        save_new(
            fig,
            f"P05_Ambiguity_{tag}_Part_{block}"
        )

print("AMBIGUITY COMMON SUPPORT: PASS")

# ==================================================
# 4. Legacy Monte Carlo uncertainty
# ==================================================

SCENARIOS = [
    "Sensor_Only",
    "Endmember_Only",
    "Combined"
]

with np.load(
    ROOT / "05_Models/Monte_Carlo_Results.npz",
    allow_pickle=False
) as d:

    assert d["classes"].tolist() == GROUPS

    mc_valid = d["valid_mask"].astype(bool)
    inverse = d["source_inverse"]
    first = d["unique_first"]
    common = d["common_unique_mask"].astype(bool)

    sd = {
        s: d[f"{s}_sd"].copy()
        for s in SCENARIOS
    }

assert np.array_equal(valid, mc_valid)
assert common.sum() == 16211

keys = np.column_stack([sr, sc])

assert np.array_equal(
    keys[first][inverse], keys
)

reference = [
    1.08125748,
    10.50322186,
    10.62842372
]

assert np.allclose(
    [
        sd[s][common].mean()*100
        for s in SCENARIOS
    ],
    reference,
    atol=0.001
)

mc_maps = {}

for s in SCENARIOS:

    for j, g in enumerate(GROUPS):

        a = np.full(
            valid.shape,
            np.nan,
            dtype=float
        )

        values = np.where(
            common,
            sd[s][:, j]*100,
            np.nan
        )

        a[valid] = values[inverse]

        mc_maps[(s, g)] = a

vmax = float(np.ceil(max(
    np.nanmax(a)
    for a in mc_maps.values()
)))

cmap = plt.get_cmap("magma").copy()
cmap.set_bad("#d9d9d9")

for i, s in enumerate(SCENARIOS):

    fig, axes = plt.subplots(
        2, 4,
        figsize=(15, 8),
        layout="constrained"
    )

    for j, g in enumerate(GROUPS):

        ax = axes.ravel()[j]

        im = ax.imshow(
            mc_maps[(s, g)],
            extent=EXTENT,
            origin="upper",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            interpolation="nearest"
        )

        map_elements(ax)

        ax.set_title(
            f"({chr(97+j)}) {LABELS[j]}"
        )

        if j >= 4:
            ax.set_xlabel("Easting (km)")

        if j % 4 == 0:
            ax.set_ylabel("Northing (km)")

    nodata_legend(
        axes.ravel()[7],
        "Outside common support"
    )

    fig.colorbar(
        im,
        ax=list(axes.ravel()[:7]),
        shrink=0.8,
        label="Abundance SD (pp)"
    )

    fig.suptitle(
        "Legacy Monte Carlo: "
        + s.replace("_", " ")
        + "\n50 draws | Common support",
        fontsize=14,
        fontweight="bold"
    )

    save_new(fig, f"P06_Legacy_MC_{s}")

print("MONTE CARLO MAP VALIDATION: PASS")

# ==================================================
# 5. Improved groupwise validation chart
# ==================================================

raw = pd.read_csv(
    REV / "R29_Nonlinear_Sensitivity/Full/All_Results.csv",
    usecols=[
        "mixing", "coefficient",
        "model", "common"
    ] + [
        f"error_{g}_pp" for g in GROUPS
    ]
)

common_flag = (
    raw["common"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

raw = raw.loc[
    (raw["mixing"] == "LMM")
    & np.isclose(raw["coefficient"], 0)
    & common_flag
]

MODEL_KEYS = [
    "FCLS",
    "Shade_FCLS",
    "Restricted_MESMA",
    "Expanded_MESMA"
]

assert len(raw) == 17824*4

errors = []

for m in MODEL_KEYS:

    e = raw.loc[
        raw["model"] == m,
        [f"error_{g}_pp" for g in GROUPS]
    ].to_numpy(float)

    assert e.shape == (17824, 7)
    assert np.isfinite(e).all()

    errors.append(e)

mae = np.array([
    np.abs(e).mean(axis=0)
    for e in errors
])

rmse = np.array([
    np.sqrt((e**2).mean(axis=0))
    for e in errors
])

colors = [
    "#7b8794",
    "#4477aa",
    "#cc6677",
    "#228833"
]

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 9),
    layout="constrained"
)

x = np.arange(7)
w = 0.19

for ax, data, metric in [
    (axes[0], mae, "MAE"),
    (axes[1], rmse, "RMSE")
]:

    for i in range(4):

        ax.bar(
            x+(i-1.5)*w,
            data[i],
            width=w,
            color=colors[i],
            label=MODELS[i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        LABELS,
        rotation=20,
        ha="right"
    )

    ax.set_ylabel(f"{metric} (pp)")
    ax.set_title(metric)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="outside upper center",
    ncol=4,
    frameon=False
)

save_new(
    fig,
    "P07_Groupwise_Validation"
)

# ==================================================
# 6. Final report
# ==================================================

assert len(created) == 17

for name in created:

    for ext in ["png", "pdf", "svg"]:

        p = OUT / f"{name}.{ext}"

        assert p.is_file()
        assert p.stat().st_size > 0

report = {
    "status": "PASS",
    "new_figures_part2": len(created),
    "new_figures_part1": 4,
    "total_revised_figures": 21,
    "figure_files_part2": len(created)*3,
    "comparison_display_limits": comparison_limits,
    "ambiguity_display_max_pp": ambiguity_max,
    "legacy_mc_display_max_pp": vmax,
    "created_figures": created,
    "formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "model_rerun": False,
    "optimization_rerun": False,
    "monte_carlo_rerun": False,
    "bootstrap_rerun": False,
    "original_geotiffs_modified": False,
    "visual_review_pending": True,
    "limitations": [
        "Colour saturation is display-only.",
        "Discrete and continuous ranges are not additive.",
        "Legacy MC differs from expanded MC.",
        "No field abundance validation."
    ]
}

(OUT / "P04_P07_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

print("R31.9C PART 2 COMPLETED")
print("NO MODEL RERUN")
print("NO OPTIMIZATION RERUN")
print("OUTPUT:", OUT)
