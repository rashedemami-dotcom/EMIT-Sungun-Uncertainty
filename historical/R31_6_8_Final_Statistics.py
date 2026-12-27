from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import json
import hashlib

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"
R18 = REV / "R18_Expanded_MESMA"
R29 = REV / "R29_Nonlinear_Sensitivity/Full"
R30 = REV / "R30_Statistical_Analysis"

BASE = REV / "R31_Final_Figures"

OUT6 = BASE / "06_Synthetic_Validation"
OUT7 = BASE / "07_Nonlinear_Sensitivity"
OUT8 = BASE / "08_Statistical_Analysis"

for p in [OUT6, OUT7, OUT8]:
    p.mkdir(parents=True, exist_ok=True)

MODELS = [
    "FCLS",
    "Shade_FCLS",
    "Restricted_MESMA",
    "Expanded_MESMA"
]

LABELS = [
    "FCLS",
    "Shade-FCLS",
    "Restricted MESMA",
    "Expanded MESMA"
]

GROUPS = [
    "Kaolinite",
    "Muscovite_Illite",
    "Chlorite",
    "Calcite",
    "Iron_Oxides",
    "Soil_Rock",
    "Vegetation"
]

SHORT = [
    "Kaolinite",
    "Muscovite-Illite",
    "Chlorite",
    "Calcite",
    "Iron oxides",
    "Soil-Rock",
    "Vegetation"
]

COLORS = [
    "#7b8794",
    "#4477aa",
    "#cc6677",
    "#228833"
]

MARKERS = ["o", "s", "^", "D"]

CASES = [
    ("LMM", 0.0),
    ("GBM", 0.25),
    ("GBM", 0.50),
    ("GBM", 1.00),
    ("PPNMM", 0.10),
    ("PPNMM", 0.30),
    ("PPNMM", 0.50)
]

CASE_LABELS = [
    "LMM",
    "GBM 0.25",
    "GBM 0.50",
    "GBM 1.00",
    "PPNMM 0.10",
    "PPNMM 0.30",
    "PPNMM 0.50"
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

counts = {
    "R31.6": 0,
    "R31.7": 0,
    "R31.8": 0
}

def save(fig, folder, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            folder / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.12
        )

    plt.close(fig)

    stage = {
        OUT6: "R31.6",
        OUT7: "R31.7",
        OUT8: "R31.8"
    }[folder]

    counts[stage] += 1

    print("SAVED:", stage, name)

def style(ax):

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

def subset(df, mixing, coefficient):

    return df.loc[
        (df["mixing"] == mixing)
        & np.isclose(
            df["coefficient"], coefficient
        )
    ].copy()

# ==================================================
# 1. Load and validate completed results
# ==================================================

overall = pd.read_csv(R30 / "04_Overall.csv")
conditions = pd.read_csv(R30 / "02_Conditions.csv")
mixtures = pd.read_csv(R30 / "03_Mixture_Type.csv")
acceptance = pd.read_csv(R30 / "05_Acceptance.csv")
paired = pd.read_csv(R30 / "01_Paired_Comparisons.csv")

r18 = pd.read_csv(R18 / "R18_Paired_Metrics.csv")

with open(
    R30 / "06_Report.json",
    encoding="utf-8-sig"
) as f:

    report30 = json.load(f)

assert report30["status"] == "PASS"
assert report30["bootstrap"] == 5000
assert report30["holm_tests"] == 66
assert report30["evaluations"] == 504000
assert report30["common_observations"] == 17824
assert report30["clusters"] == 1996

raw_path = R29 / "All_Results.csv"

h = hashlib.sha256()

with raw_path.open("rb") as f:

    for chunk in iter(
        lambda: f.read(1024 * 1024), b""
    ):
        h.update(chunk)

assert h.hexdigest() == report30["input_sha256"]

assert len(overall) == 28
assert len(conditions) == 252
assert len(mixtures) == 56
assert len(acceptance) == 28

assert overall["observations"].eq(17824).all()
assert acceptance["observations"].eq(18000).all()

assert not overall.duplicated(
    ["mixing", "coefficient", "model"]
).any()

assert set(overall["model"]) == set(MODELS)

assert set(
    zip(overall["mixing"], overall["coefficient"])
) == set(CASES)

assert paired["p_Holm"].between(0, 1).all()

linear = subset(overall, "LMM", 0.0)
linear = linear.set_index("model").loc[MODELS]

old = r18.loc[
    (r18["subset"] == "All")
    & (r18["condition"] == "All")
    & (r18["group"] == "All")
].set_index("model").loc[MODELS]

for metric in ["MAE_pp", "RMSE_pp"]:

    assert np.allclose(
        linear[metric],
        old[metric],
        atol=1e-4
    )

print("R18-R29-R30 CONSISTENCY: PASS")
print("INPUT SHA256: PASS")

# Load only columns needed for linear validation.

err_cols = [
    f"error_{g}_pp" for g in GROUPS
]

usecols = [
    "repeat", "row", "mixture",
    "mixing", "coefficient",
    "illumination", "noise",
    "active_groups", "model",
    "accepted", "common",
    "mae_pp", "mse_pp2"
] + err_cols

parts = []
total_rows = 0

for chunk in pd.read_csv(
    raw_path,
    usecols=usecols,
    chunksize=100000
):

    total_rows += len(chunk)

    part = chunk.loc[
        (chunk["mixing"] == "LMM")
        & np.isclose(chunk["coefficient"], 0.0)
    ]

    parts.append(part.copy())

assert total_rows == 504000

raw = pd.concat(parts, ignore_index=True)

assert len(raw) == 72000

def bool_array(series):

    values = series.astype(str).str.lower().str.strip()

    result = values.map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    })

    assert result.notna().all()

    return result.to_numpy(bool)

common = raw.loc[
    bool_array(raw["common"])
].copy()

assert len(common) == 17824 * 4

assert bool_array(common["accepted"]).all()

assert common.groupby("model").size().eq(17824).all()

assert not common.duplicated(
    ["repeat", "row", "model"]
).any()

assert common.groupby(
    ["repeat", "row"]
).size().eq(4).all()

assert np.isfinite(
    common[err_cols].to_numpy(float)
).all()

for m in MODELS:

    sub = common.loc[common["model"] == m]

    e = sub[err_cols].to_numpy(float)

    assert np.isclose(
        np.abs(e).mean(),
        linear.loc[m, "MAE_pp"],
        atol=1e-5
    )

    assert np.isclose(
        np.sqrt(np.mean(e**2)),
        linear.loc[m, "RMSE_pp"],
        atol=1e-5
    )

print("LINEAR COMMON SUPPORT: PASS")

# ==================================================
# R31.6 - Figure 1: overall performance
# ==================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5),
    layout="constrained"
)

for ax, metric, title in [
    (axes[0], "MAE_pp", "(a) MAE"),
    (axes[1], "RMSE_pp", "(b) RMSE")
]:

    values = linear[metric].to_numpy()

    bars = ax.bar(
        range(4), values,
        color=COLORS,
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_xticks(range(4))
    ax.set_xticklabels(
        LABELS, rotation=20, ha="right"
    )

    ax.set_ylim(0, values.max()*1.18)
    ax.set_ylabel("Abundance error (pp)")
    ax.set_title(title)

    style(ax)

fig.suptitle(
    "Linear synthetic validation\n"
    "17,824 common accepted observations",
    fontweight="bold"
)

save(fig, OUT6, "01_Overall_Performance")

# ==================================================
# R31.6 - Figure 2: groupwise MAE and RMSE
# ==================================================

group_mae = np.zeros((4, 7))
group_rmse = np.zeros((4, 7))

for i, m in enumerate(MODELS):

    e = common.loc[
        common["model"] == m, err_cols
    ].to_numpy(float)

    group_mae[i] = np.abs(e).mean(axis=0)
    group_rmse[i] = np.sqrt((e**2).mean(axis=0))

    assert np.allclose(
        group_mae[i],
        linear.loc[
            m,
            [f"{g}_MAE_pp" for g in GROUPS]
        ].to_numpy(float),
        atol=1e-5
    )

fig, axes = plt.subplots(
    2, 1, figsize=(12, 9),
    layout="constrained"
)

x = np.arange(7)
w = 0.19

for ax, values, title in [
    (axes[0], group_mae, "(a) Groupwise MAE"),
    (axes[1], group_rmse, "(b) Groupwise RMSE")
]:

    for i, m in enumerate(MODELS):

        ax.bar(
            x + (i-1.5)*w,
            values[i],
            width=w,
            color=COLORS[i],
            label=LABELS[i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        SHORT, rotation=20, ha="right"
    )

    ax.set_ylabel("Abundance error (pp)")
    ax.set_title(title)
    style(ax)

axes[0].legend(
    ncol=4, frameon=False,
    loc="upper center"
)

save(fig, OUT6, "02_Groupwise_Performance")

# ==================================================
# R31.6 - Figure 3: true versus estimated
# Recover actual truth from original R18 inputs.
# ==================================================

truth_parts = []

for repeat in range(1, 11):

    path = R18 / f"R18_Inputs_{repeat:02d}.npz"

    assert path.is_file(), path

    with np.load(path, allow_pickle=False) as d:

        truth = d["truth"]
        mixture = d["mixture"]
        illumination = d["illumination"]
        noise = d["noise_scale"]

    assert truth.shape == (1800, 7)

    assert np.allclose(
        truth.sum(axis=1), 1.0, atol=1e-6
    )

    frame = pd.DataFrame(
        truth * 100,
        columns=[f"truth_{g}" for g in GROUPS]
    )

    frame["repeat"] = repeat
    frame["row"] = np.arange(1800)
    frame["truth_mixture"] = mixture
    frame["truth_illumination"] = illumination
    frame["truth_noise"] = noise

    truth_parts.append(frame)

truth_df = pd.concat(
    truth_parts, ignore_index=True
)

joined = common.merge(
    truth_df,
    on=["repeat", "row"],
    how="left",
    validate="many_to_one"
)

assert len(joined) == len(common)

assert np.array_equal(
    joined["mixture"],
    joined["truth_mixture"]
)

assert np.allclose(
    joined["illumination"],
    joined["truth_illumination"]
)

assert np.allclose(
    joined["noise"],
    joined["truth_noise"]
)

truth_cols = [
    f"truth_{g}" for g in GROUPS
]

assert np.isfinite(
    joined[truth_cols].to_numpy(float)
).all()

fig, axes = plt.subplots(
    2, 2, figsize=(10, 9),
    layout="constrained"
)

# Common logarithmic density scale.

histograms = []

for m in MODELS:

    sub = joined.loc[joined["model"] == m]

    t = sub[truth_cols].to_numpy(float)
    e = sub[err_cols].to_numpy(float)

    # Determine the stored error sign using
    # feasibility of the reconstructed abundance.

    plus = t + e
    minus = t - e

    plus_ok = (
        plus.min() >= -1e-4
        and plus.max() <= 100.0001
    )

    minus_ok = (
        minus.min() >= -1e-4
        and minus.max() <= 100.0001
    )

    assert plus_ok and not minus_ok, (
        "Unexpected error sign", m
    )

    pred = plus

    assert np.allclose(
        pred.sum(axis=1), 100, atol=1e-4
    )

    hist, _, _ = np.histogram2d(
        t.ravel(),
        pred.ravel(),
        bins=50,
        range=[[0, 100], [0, 100]]
    )

    histograms.append(hist)

from matplotlib.colors import LogNorm

vmax = max(h.max() for h in histograms)

for i, ax in enumerate(axes.ravel()):

    h = np.ma.masked_less_equal(
        histograms[i].T, 0
    )

    im = ax.imshow(
        h,
        extent=[0, 100, 0, 100],
        origin="lower",
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=vmax),
        interpolation="nearest"
    )

    ax.plot(
        [0, 100], [0, 100],
        "--", color="#b2182b",
        linewidth=1.2
    )

    ax.set_aspect("equal")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    ax.set_xlabel("True abundance (%)")
    ax.set_ylabel("Estimated abundance (%)")

    ax.set_title(
        LABELS[i]
        + f" | RMSE {linear.iloc[i]['RMSE_pp']:.2f} pp"
    )

fig.colorbar(
    im, ax=list(axes.ravel()),
    label="Number of abundance records",
    shrink=0.85
)

save(fig, OUT6, "03_True_vs_Estimated")

print("TRUTH RECONSTRUCTION: PASS")

# ==================================================
# R31.6 - Figure 4: signed error distributions
# ==================================================

fig, axes = plt.subplots(
    2, 2, figsize=(11, 8),
    layout="constrained"
)

bins = np.linspace(-100, 100, 101)

for i, ax in enumerate(axes.ravel()):

    e = common.loc[
        common["model"] == MODELS[i],
        err_cols
    ].to_numpy(float).ravel()

    ax.hist(
        e,
        bins=bins,
        weights=np.ones(len(e))*100/len(e),
        color=COLORS[i],
        alpha=0.9
    )

    ax.axvline(
        0, color="black",
        linestyle="--", linewidth=1
    )

    ax.set_xlim(-100, 100)
    ax.set_xlabel("Estimated minus true abundance (pp)")
    ax.set_ylabel("Records per bin (%)")
    ax.set_title(LABELS[i])

    style(ax)

save(fig, OUT6, "04_Error_Distributions")

# ==================================================
# R31.6 - Figure 5: pure and mixed samples
# ==================================================

mix = subset(mixtures, "LMM", 0.0)

assert set(mix["mixture_type"]) == {
    "Pure", "Mixed"
}

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    layout="constrained"
)

x = np.arange(4)

for ax, metric in zip(
    axes, ["MAE_pp", "RMSE_pp"]
):

    for typ, offset, color in [
        ("Pure", -0.18, "#cc6677"),
        ("Mixed", 0.18, "#4477aa")
    ]:

        sub = mix.loc[
            mix["mixture_type"] == typ
        ].set_index("model").loc[MODELS]

        n = int(sub["observations"].iloc[0])

        ax.bar(
            x+offset,
            sub[metric],
            width=0.36,
            color=color,
            label=f"{typ} (n={n:,})"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        LABELS, rotation=20, ha="right"
    )

    ax.set_ylabel("Abundance error (pp)")
    ax.set_title(metric.replace("_pp", ""))
    ax.legend(frameon=False)
    style(ax)

save(fig, OUT6, "05_Pure_vs_Mixed")

# ==================================================
# R31.6 - Figures 6 and 7:
# illumination and noise sensitivity
# ==================================================

cond = subset(conditions, "LMM", 0.0)

assert len(cond) == 36

for variable, xlabel, filename in [
    (
        "illumination",
        "Illumination factor",
        "06_Illumination_Sensitivity"
    ),
    (
        "noise",
        "Sensor noise scale",
        "07_Noise_Sensitivity"
    )
]:

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5),
        layout="constrained"
    )

    for i, m in enumerate(MODELS):

        sub = cond.loc[cond["model"] == m]

        records = []

        for value, block in sub.groupby(variable):

            n = block["observations"].to_numpy()

            mae = np.average(
                block["MAE_pp"], weights=n
            )

            rmse = np.sqrt(
                np.average(
                    block["RMSE_pp"]**2,
                    weights=n
                )
            )

            records.append({
                variable: value,
                "MAE": mae,
                "RMSE": rmse
            })

        agg = pd.DataFrame(records).sort_values(
            variable
        )

        for ax, metric in zip(
            axes, ["MAE", "RMSE"]
        ):

            ax.plot(
                agg[variable],
                agg[metric],
                marker=MARKERS[i],
                color=COLORS[i],
                linewidth=1.8,
                label=LABELS[i]
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Abundance error (pp)")
            ax.set_title(metric)
            style(ax)

    axes[0].legend(frameon=False)

    save(fig, OUT6, filename)

# ==================================================
# R31.6 - Figure 8: joint sensitivity heatmaps
# ==================================================

fig, axes = plt.subplots(
    2, 4, figsize=(14, 7),
    layout="constrained"
)

for r, metric in enumerate(
    ["MAE_pp", "RMSE_pp"]
):

    vmax = cond[metric].max()

    for i, m in enumerate(MODELS):

        matrix = cond.loc[
            cond["model"] == m
        ].pivot(
            index="illumination",
            columns="noise",
            values=metric
        ).sort_index(ascending=False)

        assert matrix.shape == (3, 3)

        ax = axes[r, i]

        im = ax.imshow(
            matrix,
            cmap="viridis",
            vmin=0,
            vmax=vmax
        )

        for a in range(3):
            for b in range(3):

                value = matrix.iloc[a, b]

                ax.text(
                    b, a, f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=(
                        "black"
                        if value > vmax*0.6
                        else "white"
                    ),
                    fontsize=9
                )

        ax.set_xticks(range(3))
        ax.set_xticklabels(matrix.columns)

        ax.set_yticks(range(3))
        ax.set_yticklabels(matrix.index)

        ax.set_xlabel("Noise scale")

        if i == 0:
            ax.set_ylabel(
                metric.replace("_pp", "")
                + "\nIllumination"
            )

        if r == 0:
            ax.set_title(LABELS[i])

    fig.colorbar(
        im, ax=list(axes[r]),
        shrink=0.85,
        label=metric.replace("_pp", "")+" (pp)"
    )

save(fig, OUT6, "08_Illumination_Noise_Interaction")

# ==================================================
# R31.6 - Figure 9: acceptance
# ==================================================

acc = subset(
    acceptance, "LMM", 0.0
).set_index("model").loc[MODELS]

fig, ax = plt.subplots(
    figsize=(8.5, 5),
    layout="constrained"
)

bars = ax.bar(
    range(4),
    acc["acceptance"]*100,
    color=COLORS,
    width=0.6
)

ax.bar_label(
    bars, fmt="%.2f%%",
    padding=4
)

ax.set_xticks(range(4))
ax.set_xticklabels(
    LABELS, rotation=15, ha="right"
)

ax.set_ylim(0, 110)
ax.set_ylabel("Accepted observations (%)")

ax.set_title(
    "Abundance acceptance | Linear mixing\n"
    "18,000 observations per model"
)

style(ax)

save(fig, OUT6, "09_Acceptance")

print("R31.6 COMPLETED")

# ==================================================
# R31.7 - Figures 1 and 2:
# GBM and PPNMM sensitivity
# ==================================================

for family in ["GBM", "PPNMM"]:

    data = overall.loc[
        overall["mixing"].isin(["LMM", family])
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5),
        layout="constrained"
    )

    for i, m in enumerate(MODELS):

        sub = data.loc[
            data["model"] == m
        ].sort_values("coefficient")

        for ax, metric in zip(
            axes, ["MAE_pp", "RMSE_pp"]
        ):

            ax.plot(
                sub["coefficient"],
                sub[metric],
                color=COLORS[i],
                marker=MARKERS[i],
                linewidth=1.8,
                label=LABELS[i]
            )

            ax.set_xlabel(
                "GBM coefficient"
                if family == "GBM"
                else "PPNMM coefficient"
            )

            ax.set_ylabel("Abundance error (pp)")
            ax.set_title(metric.replace("_pp", ""))
            style(ax)

    axes[0].legend(frameon=False)

    fig.suptitle(
        f"{family}: sensitivity to nonlinear mixing",
        fontweight="bold"
    )

    save(
        fig, OUT7,
        f"0{1 if family=='GBM' else 2}_{family}_Sensitivity"
    )

# ==================================================
# R31.7 - Figure 3: relative change from LMM
# ==================================================

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5.5),
    layout="constrained"
)

for ax, metric in zip(
    axes, ["MAE_pp", "RMSE_pp"]
):

    matrix = np.zeros((4, 6))

    for i, m in enumerate(MODELS):

        baseline = linear.loc[m, metric]

        for j, (family, coefficient) in enumerate(
            CASES[1:]
        ):

            value = subset(
                overall, family, coefficient
            ).set_index("model").loc[m, metric]

            matrix[i, j] = (
                100*(value-baseline)/baseline
            )

    limit = max(
        1, np.ceil(np.abs(matrix).max())
    )

    im = ax.imshow(
        matrix,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit
        ),
        aspect="auto"
    )

    for i in range(4):
        for j in range(6):

            ax.text(
                j, i,
                f"{matrix[i,j]:+.2f}",
                ha="center", va="center",
                fontsize=9,
                color=(
                    "white"
                    if abs(matrix[i,j]) > limit*0.65
                    else "black"
                )
            )

    ax.set_xticks(range(6))
    ax.set_xticklabels(
        CASE_LABELS[1:],
        rotation=35, ha="right"
    )

    ax.set_yticks(range(4))
    ax.set_yticklabels(LABELS)
    ax.set_title(metric.replace("_pp", ""))

    fig.colorbar(
        im, ax=ax,
        label="Change from LMM (%)",
        shrink=0.8
    )

save(fig, OUT7, "03_Relative_Error_Change")

# ==================================================
# R31.7 - Figure 4: groupwise nonlinear sensitivity
# ==================================================

fig, axes = plt.subplots(
    2, 2, figsize=(13, 9),
    layout="constrained"
)

matrices = []

for m in MODELS:

    rows = []

    for family, coefficient in CASES:

        row = subset(
            overall, family, coefficient
        ).set_index("model").loc[m]

        rows.append([
            row[f"{g}_MAE_pp"] for g in GROUPS
        ])

    matrices.append(np.array(rows))

vmax = max(a.max() for a in matrices)

for i, ax in enumerate(axes.ravel()):

    im = ax.imshow(
        matrices[i],
        cmap="viridis",
        vmin=0, vmax=vmax,
        aspect="auto"
    )

    ax.set_xticks(range(7))
    ax.set_xticklabels(
        SHORT, rotation=40, ha="right"
    )

    ax.set_yticks(range(7))
    ax.set_yticklabels(CASE_LABELS)

    ax.set_title(LABELS[i])

fig.colorbar(
    im, ax=list(axes.ravel()),
    shrink=0.85,
    label="Groupwise MAE (pp)"
)

save(fig, OUT7, "04_Groupwise_Nonlinear_Sensitivity")

print("R31.7 COMPLETED")

# ==================================================
# R31.8 - Figures 1 and 2: paired confidence intervals
# Restricted minus Expanded
# ==================================================

comparison = paired.loc[
    (paired["model_A"] == "Restricted_MESMA")
    & (paired["model_B"] == "Expanded_MESMA")
    & paired["mixing"].isin(
        ["LMM", "GBM", "PPNMM"]
    )
].copy()

assert len(comparison) == 7

assert comparison["observations"].eq(17824).all()
assert comparison["clusters"].eq(1996).all()

comparison = comparison.set_index(
    ["mixing", "coefficient"]
).loc[CASES].reset_index()

for metric in ["MAE", "RMSE"]:

    delta = comparison[
        f"delta_{metric}_pp"
    ].to_numpy()

    lo = comparison[
        f"{metric}_CI_low"
    ].to_numpy()

    hi = comparison[
        f"{metric}_CI_high"
    ].to_numpy()

    assert (lo <= delta).all()
    assert (hi >= delta).all()

    fig, ax = plt.subplots(
        figsize=(9, 6),
        layout="constrained"
    )

    y = np.arange(7)

    for i in range(7):

        significant = (
            comparison.iloc[i]["p_Holm"] < 0.05
        )

        color = (
            "#228833"
            if metric == "MAE" and significant
            else "#4477aa"
        )

        ax.errorbar(
            delta[i], y[i],
            xerr=[
                [delta[i]-lo[i]],
                [hi[i]-delta[i]]
            ],
            fmt="o",
            color=color,
            capsize=4,
            linewidth=1.6
        )

    ax.axvline(
        0, color="#555555",
        linestyle="--"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(CASE_LABELS)
    ax.invert_yaxis()

    ax.set_xlabel(
        f"Restricted minus Expanded {metric} (pp)"
    )

    ax.set_title(
        "Paired mixture-cluster bootstrap\n"
        "5,000 resamples | 1,996 clusters"
    )

    if metric == "MAE":

        note = (
            "Green: Holm-adjusted p < 0.05\n"
            "Intervals: marginal 95% bootstrap CIs"
        )

    else:

        note = (
            "Marginal 95% bootstrap CIs\n"
            "No simultaneous RMSE inference"
        )

    ax.text(
        0.02, -0.15,
        note,
        transform=ax.transAxes,
        fontsize=9,
        va="top"
    )

    ax.grid(axis="x", alpha=0.2)

    save(
        fig, OUT8,
        f"0{1 if metric=='MAE' else 2}_{metric}_Paired_Intervals"
    )

# ==================================================
# R31.8 - Figure 3: pairwise Holm-adjusted tests
# ==================================================

from itertools import combinations

pairs = list(combinations(MODELS, 2))

matrix = np.full((6, 7), np.nan)

for i, (a, b) in enumerate(pairs):

    for j, (family, coefficient) in enumerate(CASES):

        sub = subset(
            paired, family, coefficient
        )

        row = sub.loc[
            (
                (sub["model_A"] == a)
                & (sub["model_B"] == b)
            )
            |
            (
                (sub["model_A"] == b)
                & (sub["model_B"] == a)
            )
        ]

        assert len(row) == 1

        matrix[i, j] = row["p_Holm"].iloc[0]

assert np.isfinite(matrix).all()

fig, ax = plt.subplots(
    figsize=(12, 6),
    layout="constrained"
)

from matplotlib.colors import ListedColormap

im = ax.imshow(
    (matrix < 0.05).astype(int),
    cmap=ListedColormap([
        "#e5e7eb", "#a8d5ba"
    ]),
    vmin=0, vmax=1,
    aspect="auto"
)

for i in range(6):
    for j in range(7):

        ax.text(
            j, i,
            f"{matrix[i,j]:.3f}",
            ha="center", va="center",
            fontsize=9
        )

ax.set_xticks(range(7))
ax.set_xticklabels(
    CASE_LABELS, rotation=30, ha="right"
)

ax.set_yticks(range(6))

ax.set_yticklabels([
    a.replace("_", " ")
    + " vs "
    + b.replace("_", " ")
    for a, b in pairs
])

ax.set_title(
    "Pairwise MAE tests: Holm-adjusted p-values\n"
    "Green cells: p < 0.05 | Correction across 66 tests"
)

save(fig, OUT8, "03_Holm_Adjusted_Comparisons")

print("R31.8 COMPLETED")

# ==================================================
# Final statistics and report
# ==================================================

overall.to_csv(
    OUT7 / "Nonlinear_Overall_Statistics.csv",
    index=False
)

linear.reset_index().to_csv(
    OUT6 / "Linear_Overall_Statistics.csv",
    index=False
)

comparison.to_csv(
    OUT8 / "Restricted_vs_Expanded_Statistics.csv",
    index=False
)

paired.to_csv(
    OUT8 / "All_Paired_Comparisons.csv",
    index=False
)

assert counts == {
    "R31.6": 9,
    "R31.7": 4,
    "R31.8": 3
}

report = {
    "status": "PASS",
    "evaluations": total_rows,
    "common_observations_per_case": 17824,
    "bootstrap_clusters": 1996,
    "bootstrap_resamples": 5000,
    "holm_tests": 66,
    "input_sha256": report30["input_sha256"],
    "figures_by_stage": counts,
    "total_figures": sum(counts.values()),
    "total_figure_files": 3*sum(counts.values()),
    "formats": ["PNG", "PDF", "SVG"],
    "dpi": 600,
    "model_rerun": False,
    "bootstrap_rerun": False,
    "limitations": [
        "Synthetic validation is not field validation.",
        "Nonlinear coefficients are sensitivity scenarios.",
        "Inference is conditional on fixed folds.",
        "RMSE confidence intervals are marginal.",
        "Subgroup comparisons are descriptive."
    ]
}

(BASE / "R31_6_8_Final_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

print("R31.6-8 ALL COMPLETED")
print("NO MODEL RERUN")
print("NO BOOTSTRAP RERUN")
