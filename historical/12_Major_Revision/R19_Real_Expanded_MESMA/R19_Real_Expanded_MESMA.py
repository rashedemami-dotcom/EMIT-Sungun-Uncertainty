from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls, minimize
import hashlib
import json
import time

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
OUT = ROOT / "12_Major_Revision" / "R19_Real_Expanded_MESMA"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite", "Chlorite",
    "Calcite", "Iron_Oxides", "Soil_Rock",
    "Vegetation"
]

MAX_SWEEPS = 4
N_STARTS = 2
BRIGHTNESS_THRESHOLD = 0.20
SAVE_EVERY = 500

start_time = time.time()

print("="*72)
print("R19 - REAL SCENE EXPANDED SHADE MESMA")
print("="*72)

# =================================================
# 1. Load existing products
# =================================================

cube_path = (
    ROOT / "04_Preprocessed" /
    "Sungun_EMIT_Final_60m.npz"
)

old_path = (
    ROOT / "05_Models" /
    "MESMA_Results.npz"
)

mapping_path = (
    ROOT / "05_Models" /
    "MESMA_Candidate_Models.csv"
)

cube = np.load(cube_path)
old = np.load(old_path, allow_pickle=True)

mapping = pd.read_csv(mapping_path).sort_values("model_id")

reflectance = np.asarray(cube["reflectance"])
valid = cube["valid_mask"].astype(bool)

old_E = np.asarray(
    old["candidate_endmembers"],
    dtype=np.float64
)

classes = old["classes"].astype(str).tolist()

assert classes == GROUPS
assert reflectance.shape == (167, 167, 248)
assert valid.shape == (167, 167)
assert old_E.shape == (21, 7, 248)
assert np.array_equal(valid, old["valid_mask"])
assert np.isfinite(reflectance[valid]).all()

H, W, B = reflectance.shape

# =================================================
# 2. Recover spectral options
# =================================================

options = [
    [old_E[0, j].copy()]
    for j in range(7)
]

option_names = [
    ["Fixed_family_balanced_mean"]
    for _ in range(7)
]

for _, row in mapping.iterrows():

    mid = int(row["model_id"])

    if mid == 0:
        continue

    g = str(row["changed_group"])
    family = str(row["family"])

    j = GROUPS.index(g)

    options[j].append(old_E[mid, j].copy())
    option_names[j].append(family)

options = [np.stack(o) for o in options]

counts = [len(o) for o in options]

assert counts == [4, 6, 4, 3, 4, 3, 3]

base = (0,) * 7

restricted_states = [base]

for j in range(7):
    for k in range(1, counts[j]):

        s = list(base)
        s[j] = k
        restricted_states.append(tuple(s))

assert len(restricted_states) == 21

# Confirm original candidate matrices
# are exactly represented by the new search space.

for mid, state in enumerate(restricted_states):

    # Mapping order must agree with original model IDs.
    E = np.stack([
        options[j][state[j]]
        for j in range(7)
    ])

    assert np.allclose(
        E, old_E[mid],
        atol=1e-10, rtol=1e-10
    ), f"Candidate mapping mismatch: {mid}"

print("OPTION COUNTS:", counts)
print("NOMINAL SEARCH SPACE:", np.prod(counts))
print("RESTRICTED MODELS:", len(restricted_states))

# =================================================
# 3. Deduplicate original EMIT observations
# =================================================

source_row = cube["source_row"][valid].astype(np.int64)
source_col = cube["source_col"][valid].astype(np.int64)

source_keys = np.column_stack([
    source_row, source_col
])

unique_keys, first, inverse = np.unique(
    source_keys,
    axis=0,
    return_index=True,
    return_inverse=True
)

Y_all = reflectance[valid].astype(np.float64)
Y = Y_all[first]

assert np.allclose(
    Y_all, Y[inverse],
    atol=1e-7, rtol=1e-7
)

N = len(Y)

print("VALID GRID PIXELS:", valid.sum())
print("UNIQUE SOURCE OBSERVATIONS:", N)

assert N == 18712

# =================================================
# 4. Save reproducibility protocol
# =================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(block)

    return h.hexdigest()

protocol = {
    "stage": "R19",
    "groups": GROUPS,
    "option_counts": counts,
    "option_names": option_names,
    "nominal_search_space": int(np.prod(counts)),
    "restricted_models": 21,
    "max_sweeps": MAX_SWEEPS,
    "search_starts": N_STARTS,
    "brightness_threshold": BRIGHTNESS_THRESHOLD,
    "search_method": "Multi-start coordinate search",
    "exhaustive_search": False,
    "unique_observations": N,
    "source_hashes": {
        str(p.name): sha256_file(p)
        for p in [
            cube_path, old_path, mapping_path
        ]
    }
}

protocol_text = json.dumps(
    protocol, indent=2, sort_keys=True
)

protocol_hash = hashlib.sha256(
    protocol_text.encode("utf-8")
).hexdigest()

protocol_path = OUT / "R19_Protocol.json"

if protocol_path.exists():

    previous = json.loads(
        protocol_path.read_text(encoding="utf-8")
    )

    assert previous == protocol, (
        "Existing protocol differs. "
        "Use a separate output directory."
    )

else:

    protocol_path.write_text(
        protocol_text, encoding="utf-8"
    )

# =================================================
# 5. Constrained least squares
# =================================================

def solve(y, E):

    a, _ = nnls(E.T, y, maxiter=1000)

    if a.sum() > 1.0:

        x0 = a / a.sum()

        def objective(x):

            r = x @ E - y

            return 0.5 * np.dot(r, r)

        def jac(x):

            return E @ (x @ E-y)

        result = minimize(
            objective,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=[(0.0, 1.0)]*7,
            constraints=[{
                "type": "eq",
                "fun": lambda x: x.sum()-1.0,
                "jac": lambda x: np.ones(7)
            }],
            options={
                "ftol": 1e-12,
                "maxiter": 300
            }
        )

        if not result.success:
            raise RuntimeError(result.message)

        a = result.x

    if a.min() < -1e-7 or a.sum() > 1+1e-6:
        raise RuntimeError("Constraint violation")

    a = np.maximum(a, 0.0)

    rmse = np.sqrt(
        np.mean((a @ E-y)**2)
    )

    return a, float(rmse)

# =================================================
# 6. Expanded MESMA search
# =================================================

def search(y):

    cache = {}

    def evaluate(state):

        state = tuple(state)

        if state not in cache:

            E = np.stack([
                options[j][state[j]]
                for j in range(7)
            ])

            cache[state] = solve(y, E)

        return cache[state]

    for state in restricted_states:
        evaluate(state)

    ranked = sorted(
        restricted_states,
        key=lambda s: cache[s][1]
    )

    restricted_best = ranked[0]
    best = restricted_best

    for start in ranked[:N_STARTS]:

        current = start

        for sweep in range(MAX_SWEEPS):

            previous = current

            order = (
                range(7) if sweep % 2 == 0
                else range(6, -1, -1)
            )

            for j in order:

                candidate_best = current

                for k in range(counts[j]):

                    state = list(current)
                    state[j] = k
                    state = tuple(state)

                    if evaluate(state)[1] < (
                        evaluate(candidate_best)[1]-1e-10
                    ):
                        candidate_best = state

                current = candidate_best

            if current == previous:
                break

        if evaluate(current)[1] < evaluate(best)[1]:
            best = current

    a, rmse = evaluate(best)

    restricted_rmse = evaluate(restricted_best)[1]

    assert rmse <= restricted_rmse + 1e-10

    return (
        a, rmse, best,
        restricted_rmse, len(cache)
    )

# =================================================
# 7. Checkpoint and resume
# =================================================

checkpoint = OUT / "R19_Checkpoint.npz"

raw = np.full((N, 7), np.nan, dtype=np.float64)
rmse = np.full(N, np.nan, dtype=np.float64)
restricted_rmse = np.full(N, np.nan, dtype=np.float64)

states = np.full((N, 7), -1, dtype=np.int16)
evaluated = np.zeros(N, dtype=np.int32)

completed = np.zeros(N, dtype=bool)

if checkpoint.exists():

    with np.load(checkpoint) as saved:

        assert saved["protocol_hash"].item() == protocol_hash
        assert np.array_equal(saved["unique_keys"], unique_keys)

        raw = saved["raw"]
        rmse = saved["rmse"]
        restricted_rmse = saved["restricted_rmse"]
        states = saved["states"]
        evaluated = saved["evaluated"]
        completed = saved["completed"]

    print("RESUMED OBSERVATIONS:", completed.sum())

def save_checkpoint():

    tmp = OUT / "R19_Checkpoint.tmp.npz"

    np.savez_compressed(
        tmp,
        protocol_hash=np.array(protocol_hash),
        unique_keys=unique_keys,
        raw=raw,
        rmse=rmse,
        restricted_rmse=restricted_rmse,
        states=states,
        evaluated=evaluated,
        completed=completed
    )

    tmp.replace(checkpoint)

# =================================================
# 8. Run real image
# =================================================

print("\nSTARTING EXPANDED MESMA")
print("CPU SOLVER: SciPy NNLS + SLSQP")

processed_now = 0

try:

    for i in np.flatnonzero(~completed):

        a, r, state, rr, ne = search(Y[i])

        raw[i] = a
        rmse[i] = r
        states[i] = state
        restricted_rmse[i] = rr
        evaluated[i] = ne

        completed[i] = True
        processed_now += 1

        if processed_now % SAVE_EVERY == 0:

            save_checkpoint()

            elapsed = (time.time()-start_time)/60

            remaining = N-int(completed.sum())

            eta = (
                elapsed / processed_now * remaining
            )

            print(
                f"Completed: {completed.sum()}/{N}",
                f"| Mean candidates: "
                f"{evaluated[completed].mean():.2f}",
                f"| Elapsed: {elapsed:.2f} min",
                f"| ETA: {eta:.2f} min",
                flush=True
            )

finally:

    save_checkpoint()

assert completed.all()

# =================================================
# 9. Restore geographic grid
# =================================================

brightness = raw.sum(axis=1)
shade = np.clip(1.0-brightness, 0.0, 1.0)

accepted = brightness >= BRIGHTNESS_THRESHOLD

normalized = np.full_like(raw, np.nan)

normalized[accepted] = (
    raw[accepted] /
    brightness[accepted, None]
)

changed_groups = (states != 0).sum(axis=1)

assert np.all(raw >= -1e-7)
assert np.all(brightness <= 1+1e-6)

assert np.allclose(
    normalized[accepted].sum(axis=1),
    1.0, atol=1e-6
)

def restore(values, fill=np.nan):

    values = np.asarray(values)

    shape = (H, W) + values.shape[1:]

    result = np.full(
        shape, fill, dtype=np.float32
    )

    result[valid] = values[inverse]

    return result

raw_grid = restore(raw)
normalized_grid = restore(normalized)
shade_grid = restore(shade)
brightness_grid = restore(brightness)
rmse_grid = restore(rmse)
restricted_rmse_grid = restore(restricted_rmse)
states_grid = restore(states)
changed_grid = restore(changed_groups)
evaluated_grid = restore(evaluated)

accepted_grid = np.zeros((H,W), dtype=bool)
accepted_grid[valid] = accepted[inverse]

# =================================================
# 10. Compare with previous saved model
# =================================================

old_normalized = np.asarray(
    old["normalized_abundance"],
    dtype=np.float64
)

old_rmse = np.asarray(
    old["rmse"],
    dtype=np.float64
)

old_shade = np.asarray(
    old["shade"],
    dtype=np.float64
)

old_accepted = (
    valid &
    np.isfinite(old_normalized).all(axis=2)
)

common = old_accepted & accepted_grid

difference = np.full(
    (H,W,7), np.nan, dtype=np.float32
)

difference[common] = (
    normalized_grid[common] -
    old_normalized[common]
)

rmse_improvement = np.full(
    (H,W), np.nan, dtype=np.float32
)

rmse_improvement[valid] = (
    old_rmse[valid]-rmse_grid[valid]
)

saved_rmse_violations = int(np.sum(
    rmse_grid[valid] > old_rmse[valid]+1e-5
))

# =================================================
# 11. Save complete result arrays
# =================================================

np.savez_compressed(
    OUT / "R19_Expanded_MESMA_Results.npz",
    raw_abundance=raw_grid,
    normalized_abundance=normalized_grid,
    shade=shade_grid,
    brightness=brightness_grid,
    rmse=rmse_grid,
    restricted_rmse=restricted_rmse_grid,
    selected_options=states_grid,
    changed_groups=changed_grid,
    evaluated_candidates=evaluated_grid,
    abundance_difference=difference,
    rmse_improvement=rmse_improvement,
    valid_mask=valid,
    accepted_mask=accepted_grid,
    common_mask=common,
    classes=np.array(GROUPS),
    wavelengths=cube["wavelengths"],
    transform=cube["transform"],
    crs=cube["crs"],
    unique_keys=unique_keys,
    source_inverse=inverse,
    unique_first=first
)

# =================================================
# 12. Statistical comparison
# =================================================

rows = []

for j,g in enumerate(GROUPS):

    a = old_normalized[:,:,j][common]
    b = normalized_grid[:,:,j][common]

    rows.append({
        "group": g,
        "restricted_mean_pct": 100*np.mean(a),
        "expanded_mean_pct": 100*np.mean(b),
        "mean_change_pp": 100*np.mean(b-a),
        "mean_absolute_change_pp":
            100*np.mean(np.abs(b-a)),
        "median_absolute_change_pp":
            100*np.median(np.abs(b-a)),
        "p95_absolute_change_pp":
            100*np.percentile(np.abs(b-a),95)
    })

group_summary = pd.DataFrame(rows)

group_summary.to_csv(
    OUT / "R19_Group_Comparison.csv",
    index=False
)

change_summary = pd.DataFrame({
    "changed_groups": changed_groups[inverse]
}).value_counts().reset_index(name="pixels")

change_summary["percent"] = (
    100*change_summary["pixels"]/valid.sum()
)

change_summary = change_summary.sort_values(
    "changed_groups"
)

change_summary.to_csv(
    OUT / "R19_Changed_Group_Counts.csv",
    index=False
)

summary = {
    "valid_pixels": int(valid.sum()),
    "unique_observations": N,
    "restricted_accepted": int(old_accepted.sum()),
    "expanded_accepted": int(accepted_grid.sum()),
    "common_accepted": int(common.sum()),
    "restricted_only_accepted":
        int((old_accepted & ~accepted_grid).sum()),
    "expanded_only_accepted":
        int((accepted_grid & ~old_accepted).sum()),
    "restricted_mean_rmse":
        float(np.mean(old_rmse[valid])),
    "expanded_mean_rmse":
        float(np.mean(rmse_grid[valid])),
    "relative_rmse_reduction_pct":
        float(100*(
            1-np.mean(rmse_grid[valid]) /
            np.mean(old_rmse[valid])
        )),
    "restricted_common_mean_rmse":
        float(np.mean(old_rmse[common])),
    "expanded_common_mean_rmse":
        float(np.mean(rmse_grid[common])),
    "restricted_mean_shade_pct":
        float(100*np.mean(old_shade[valid])),
    "expanded_mean_shade_pct":
        float(100*np.mean(shade_grid[valid])),
    "mean_evaluated_candidates":
        float(evaluated.mean()),
    "saved_rmse_violations":
        saved_rmse_violations,
    "elapsed_minutes":
        float((time.time()-start_time)/60)
}

(OUT / "R19_Summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

# =================================================
# 13. Export georeferenced GeoTIFFs
# =================================================

import rasterio
from affine import Affine

MAPS = OUT / "Maps"
MAPS.mkdir(exist_ok=True)

transform = Affine.from_gdal(
    *cube["transform"].tolist()
)

crs = str(cube["crs"].item())

def export_tif(name, array, descriptions=None):

    array = np.asarray(array, dtype=np.float32)

    if array.ndim == 2:
        array = array[:,:,None]

    data = np.moveaxis(array, -1, 0)

    path = MAPS / f"{name}.tif"

    with rasterio.open(
        path, "w",
        driver="GTiff",
        height=H,
        width=W,
        count=data.shape[0],
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        compress="deflate"
    ) as dst:

        dst.write(data)

        if descriptions:

            for i,desc in enumerate(descriptions,1):
                dst.set_band_description(i,desc)

    return path

export_tif(
    "Expanded_Abundance_Percent",
    normalized_grid*100,
    GROUPS
)

export_tif(
    "Expanded_Abundance_Change_pp",
    difference*100,
    GROUPS
)

export_tif("Expanded_Shade_Percent", shade_grid*100)
export_tif("Expanded_Brightness", brightness_grid)
export_tif("Expanded_Reconstruction_RMSE", rmse_grid)
export_tif("Expanded_RMSE_Improvement", rmse_improvement)
export_tif("Expanded_Changed_Groups", changed_grid)
export_tif("Expanded_Evaluated_Candidates", evaluated_grid)

export_tif(
    "Expanded_Acceptance",
    np.where(valid, accepted_grid.astype(float), np.nan)
)

for j,g in enumerate(GROUPS):

    export_tif(
        f"Expanded_{g}_Percent",
        normalized_grid[:,:,j]*100
    )

    export_tif(
        f"Change_{g}_pp",
        difference[:,:,j]*100
    )

# =================================================
# 14. Final output
# =================================================

print("\n=== FINAL REAL SCENE SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\n=== GROUP COMPARISON ===")
print(group_summary.round(5).to_string(index=False))

print("\n=== NUMBER OF CHANGED GROUPS ===")
print(change_summary.round(4).to_string(index=False))

print("\nGEOTIFF FILES:", len(list(MAPS.glob("*.tif"))))

if saved_rmse_violations > 0:
    print("WARNING: Saved restricted RMSE mismatch.")
    print("Review numerical consistency before publication.")

print("\nR19 FINISHED")
print("ORIGINAL DATA PRESERVED")
print("OUTPUT:", OUT)

