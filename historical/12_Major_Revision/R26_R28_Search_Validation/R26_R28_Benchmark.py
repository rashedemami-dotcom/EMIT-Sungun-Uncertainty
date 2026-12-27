from pathlib import Path
from itertools import product
from scipy.optimize import nnls, minimize
import numpy as np
import pandas as pd
import hashlib
import json
import time
import ast
import sys

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
R19 = ROOT / "12_Major_Revision/R19_Real_Expanded_MESMA"
OUT = ROOT / "12_Major_Revision/R26_R28_Search_Validation"
OUT.mkdir(exist_ok=True, parents=True)

SEED = 20261216
SAMPLE_SIZE = 300
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10

GROUPS = [
    "Kaolinite", "Muscovite_Illite", "Chlorite",
    "Calcite", "Iron_Oxides", "Soil_Rock",
    "Vegetation"
]

THRESHOLD = 0.20
TOL = 1e-8

print("=" * 72)
print("R26-R28 | EXHAUSTIVE MESMA BENCHMARK")
print("=" * 72)

# 1. Verify original inputs

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

paths = [
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    ROOT / "05_Models/MESMA_Results.npz",
    ROOT / "05_Models/MESMA_Candidate_Models.csv"
]

protocol = json.loads(
    (R19 / "R19_Protocol.json").read_text(encoding="utf-8")
)

for p in paths:
    assert p.exists(), p
    assert sha256_file(p) == protocol["source_hashes"][p.name], p
    print("HASH PASS:", p.name)

cube = np.load(paths[0], allow_pickle=False)
old = np.load(paths[1], allow_pickle=True)
mapping = pd.read_csv(paths[2]).sort_values("model_id")

cp_path = R19 / "R19_Checkpoint.npz"
cp = np.load(cp_path, allow_pickle=False)

expected_hash = hashlib.sha256(
    json.dumps(protocol, indent=2, sort_keys=True).encode("utf-8")
).hexdigest()

assert cp["protocol_hash"].item() == expected_hash
assert cp["completed"].all()
assert old["classes"].astype(str).tolist() == GROUPS

# 2. Recover original spectral options

old_E = np.asarray(old["candidate_endmembers"], dtype=np.float64)
assert old_E.shape == (21, 7, 248)

options = [[old_E[0, j].copy()] for j in range(7)]

for _, row in mapping.iterrows():
    mid = int(row["model_id"])
    if mid == 0:
        continue
    j = GROUPS.index(str(row["changed_group"]))
    options[j].append(old_E[mid, j].copy())

options = [np.stack(o) for o in options]
counts = [len(o) for o in options]

assert counts == [4, 6, 4, 3, 4, 3, 3]

base = (0,) * 7
restricted = [base]

for j in range(7):
    for k in range(1, counts[j]):
        s = list(base)
        s[j] = k
        restricted.append(tuple(s))

def matrix(state):
    return np.stack([
        options[j][state[j]] for j in range(7)
    ])

for mid, state in enumerate(restricted):
    assert np.allclose(
        matrix(state), old_E[mid],
        atol=1e-10, rtol=1e-10
    )

# 3. Recover unique observations

valid = cube["valid_mask"].astype(bool)
assert np.array_equal(valid, old["valid_mask"])

keys = np.column_stack([
    cube["source_row"][valid],
    cube["source_col"][valid]
]).astype(np.int64)

unique_keys, first, inverse = np.unique(
    keys, axis=0,
    return_index=True,
    return_inverse=True
)

assert np.array_equal(unique_keys, cp["unique_keys"])

Y_all = cube["reflectance"][valid].astype(np.float64)
Y = Y_all[first]

assert np.allclose(Y_all, Y[inverse], atol=1e-7, rtol=1e-7)
assert Y.shape == (18712, 248)
assert np.isfinite(Y).all()

raw = cp["raw"]
approx_rmse = cp["rmse"]
brightness = raw.sum(axis=1)
dominant = raw.argmax(axis=1)

# 4. Extract original R19 solver without running R19

source_path = R19 / "R19_Real_Expanded_MESMA.py"
source = source_path.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

solver = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "solve"
)

module = ast.Module(body=[solver], type_ignores=[])
exec(compile(module, str(source_path), "exec"), globals())

# 5. Enumerate the complete nominal search space

states = np.array(
    list(product(*[range(c) for c in counts])),
    dtype=np.int16
)

assert len(states) == 10368

state_index = {
    tuple(s): i for i, s in enumerate(states)
}

# Remove only exactly identical spectral matrices.
# Retain a mapping to every original nominal state.

matrices = []
matrix_lookup = {}
state_to_matrix = []

for state in states:
    E = np.ascontiguousarray(matrix(state))
    key = E.tobytes()

    if key not in matrix_lookup:
        matrix_lookup[key] = len(matrices)
        matrices.append(E)

    state_to_matrix.append(matrix_lookup[key])

matrices = np.stack(matrices)
state_to_matrix = np.asarray(state_to_matrix, dtype=np.int32)

print("Nominal states:", len(states))
print("Distinct matrices:", len(matrices))
print("Unique observations:", len(Y))

# 6. Fixed proportional stratified sample

rng = np.random.default_rng(SEED)

b_bin = np.digitize(
    brightness, [0.2, 0.4, 0.6, 0.8]
)

r_bin = np.digitize(
    approx_rmse,
    np.quantile(approx_rmse, [0.25, 0.50, 0.75])
)

strata = pd.DataFrame({
    "brightness_bin": b_bin,
    "rmse_bin": r_bin,
    "dominant": dominant
})

stratum_id = strata.groupby(
    list(strata.columns), sort=True
).ngroup().to_numpy()

ids, sizes = np.unique(
    stratum_id, return_counts=True
)

quota = SAMPLE_SIZE * sizes / len(Y)
allocation = np.floor(quota).astype(int)

remaining = SAMPLE_SIZE - allocation.sum()

order = np.argsort(
    -(quota - allocation), kind="stable"
)

allocation[order[:remaining]] += 1

selected = []

for sid, n in zip(ids, allocation):
    if n:
        pool = np.flatnonzero(stratum_id == sid)
        selected.extend(
            rng.choice(pool, size=n, replace=False)
        )

selected = rng.permutation(
    np.asarray(selected, dtype=np.int64)
)

assert len(selected) == SAMPLE_SIZE
assert len(np.unique(selected)) == SAMPLE_SIZE

manifest = pd.DataFrame({
    "sample_order": np.arange(SAMPLE_SIZE),
    "observation_id": selected,
    "source_row": unique_keys[selected, 0],
    "source_col": unique_keys[selected, 1],
    "brightness": brightness[selected],
    "r19_rmse": approx_rmse[selected],
    "dominant_group": [
        GROUPS[j] for j in dominant[selected]
    ],
    "stratum": stratum_id[selected]
})

manifest.to_csv(
    OUT / "01_Sample_Manifest.csv", index=False
)

run_protocol = {
    "seed": SEED,
    "sample_size": SAMPLE_SIZE,
    "selected": selected.tolist(),
    "nominal_states": len(states),
    "distinct_matrices": len(matrices),
    "solver_sha256": sha256_file(source_path),
    "checkpoint_sha256": sha256_file(cp_path),
    "input_hashes": protocol["source_hashes"],
    "brightness_threshold": THRESHOLD,
    "rmse_match_tolerance": TOL,
    "starts": [1, 2, 4, 8],
    "sweeps": [1, 2, 4, 8],
    "near_optimal_relative_pct": [0.1, 1.0, 5.0],
    "numpy_version": np.__version__
}

protocol_file = OUT / "02_Benchmark_Protocol.json"

if protocol_file.exists():
    assert json.loads(
        protocol_file.read_text(encoding="utf-8")
    ) == run_protocol, "Benchmark protocol mismatch"
else:
    protocol_file.write_text(
        json.dumps(run_protocol, indent=2),
        encoding="utf-8"
    )

# 7. Replay coordinate search using exhaustive cache

def replay(errors, n_starts, max_sweeps):

    visited = set()

    def evaluate(state):
        idx = state_index[tuple(state)]
        visited.add(idx)
        return errors[idx]

    for s in restricted:
        evaluate(s)

    ranked = sorted(restricted, key=evaluate)
    best = ranked[0]

    for start in ranked[:n_starts]:
        current = start

        for sweep in range(max_sweeps):
            previous = current

            order = (
                range(7) if sweep % 2 == 0
                else range(6, -1, -1)
            )

            for j in order:
                candidate_best = current

                for k in range(counts[j]):
                    s = list(current)
                    s[j] = k
                    s = tuple(s)

                    if evaluate(s) < evaluate(candidate_best) - 1e-10:
                        candidate_best = s

                current = candidate_best

            if current == previous:
                break

        if evaluate(current) < evaluate(best):
            best = current

    return state_index[best], len(visited)

def normalize(a):
    L = a.sum()
    if L < THRESHOLD:
        return np.full(7, np.nan)
    return a / L

# 8. Exhaustive search and checkpoint per observation

cache_dir = OUT / "Observation_Cache"
cache_dir.mkdir(exist_ok=True)

rows = []
sensitivity_rows = []
ambiguity_rows = []

start_time = time.perf_counter()

for position, obs in enumerate(selected[:LIMIT], 1):

    path = cache_dir / f"Obs_{obs:05d}.npz"

    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            all_a = d["abundance"]
            all_r = d["rmse"]
            elapsed = float(d["seconds"])
        status = "RECOVERED"

    else:
        t0 = time.perf_counter()

        all_a = np.empty((len(matrices), 7))
        all_r = np.empty(len(matrices))

        for k, E in enumerate(matrices):
            all_a[k], all_r[k] = solve(Y[obs], E)

        elapsed = time.perf_counter() - t0

        tmp = path.with_suffix(".tmp.npz")

        np.savez_compressed(
            tmp,
            abundance=all_a,
            rmse=all_r,
            seconds=elapsed
        )

        tmp.replace(path)
        status = "COMPUTED"

    assert np.isfinite(all_r).all()
    assert np.isfinite(all_a).all()
    assert all_a.min() >= -1e-7
    assert all_a.sum(axis=1).max() <= 1 + 1e-6

    errors = all_r[state_to_matrix]
    best_id = int(np.argmin(errors))
    best_r = float(errors[best_id])
    best_a = all_a[state_to_matrix[best_id]]

    # Check reproduction of the original R19 result.

    saved_id = state_index[tuple(cp["states"][obs])]
    saved_matrix_id = state_to_matrix[saved_id]

    assert abs(
        all_r[saved_matrix_id] - approx_rmse[obs]
    ) <= TOL, "Saved R19 RMSE mismatch"

    assert np.allclose(
        all_a[saved_matrix_id], raw[obs],
        atol=1e-6, rtol=1e-6
    ), "Saved R19 abundance mismatch"

    replay_id, replay_count = replay(errors, 2, 4)

    assert abs(
        errors[replay_id] - approx_rmse[obs]
    ) <= TOL, "R19 replay mismatch"

    gap = float(approx_rmse[obs] - best_r)

    assert gap >= -TOL

    fa = normalize(raw[obs])
    fb = normalize(best_a)

    common = np.isfinite(fa).all() and np.isfinite(fb).all()

    row = {
        "observation_id": int(obs),
        "approx_rmse": float(approx_rmse[obs]),
        "exhaustive_rmse": best_r,
        "absolute_gap": max(0.0, gap),
        "relative_gap_pct": (
            100 * max(0.0, gap) / best_r
            if best_r > 1e-12 else np.nan
        ),
        "optimum_match": abs(gap) <= TOL,
        "approx_brightness": float(brightness[obs]),
        "exhaustive_brightness": float(best_a.sum()),
        "common_accepted": common,
        "mean_abundance_difference_pp": (
            100 * np.mean(np.abs(fa - fb))
            if common else np.nan
        ),
        "exhaustive_seconds": elapsed,
        "approx_candidates": int(cp["evaluated"][obs]),
        "replay_candidates": replay_count
    }

    for j, g in enumerate(GROUPS):
        row[f"{g}_difference_pp"] = (
            100 * (fb[j] - fa[j])
            if common else np.nan
        )

    rows.append(row)

    # R27: Parameter sensitivity using the same cache.

    for starts in [1, 2, 4, 8]:
        for sweeps in [1, 2, 4, 8]:

            idx, evaluated = replay(
                errors, starts, sweeps
            )

            a = all_a[state_to_matrix[idx]]
            f = normalize(a)

            accepted = (
                np.isfinite(f).all()
                and np.isfinite(fb).all()
            )

            sensitivity_rows.append({
                "observation_id": int(obs),
                "starts": starts,
                "sweeps": sweeps,
                "evaluated_candidates": evaluated,
                "rmse": float(errors[idx]),
                "absolute_gap": max(
                    0.0, float(errors[idx] - best_r)
                ),
                "optimum_match": abs(
                    errors[idx] - best_r
                ) <= TOL,
                "abundance_difference_pp": (
                    100 * np.mean(np.abs(f - fb))
                    if accepted else np.nan
                )
            })

    # R28: Near-optimal candidate abundance ambiguity.

    L = all_a.sum(axis=1)
    accepted = L >= THRESHOLD

    for pct in [0.1, 1.0, 5.0]:

        near = (
            all_r <= best_r * (1 + pct / 100) + TOL
        )

        keep = near & accepted

        if keep.any():
            F = all_a[keep] / L[keep, None]
            spread = 100 * np.ptp(F, axis=0)
        else:
            spread = np.full(7, np.nan)

        for j, g in enumerate(GROUPS):
            ambiguity_rows.append({
                "observation_id": int(obs),
                "relative_tolerance_pct": pct,
                "group": g,
                "near_optimal_matrices": int(near.sum()),
                "accepted_matrices": int(keep.sum()),
                "abundance_range_pp": spread[j]
            })

    pd.DataFrame(rows).to_csv(
        OUT / "03_R26_Optimality.csv", index=False
    )

    pd.DataFrame(sensitivity_rows).to_csv(
        OUT / "04_R27_Search_Sensitivity.csv", index=False
    )

    pd.DataFrame(ambiguity_rows).to_csv(
        OUT / "05_R28_Abundance_Ambiguity.csv", index=False
    )

    print(
        f"[{position}/{min(LIMIT, SAMPLE_SIZE)}]",
        f"ID={obs}",
        status,
        f"RMSE={best_r:.8f}",
        f"Gap={gap:.8f}",
        f"Time={elapsed:.2f}s",
        flush=True
    )

# 9. Summary

df = pd.DataFrame(rows)

print("\n===== BENCHMARK SUMMARY =====")
print("Completed:", len(df))
print("Mean absolute RMSE gap:", df.absolute_gap.mean())
print("Median relative gap (%):", df.relative_gap_pct.median())
print("P95 relative gap (%):", df.relative_gap_pct.quantile(0.95))
print("Optimum match (%):", 100 * df.optimum_match.mean())
print("Mean abundance difference (pp):",
      df.mean_abundance_difference_pp.mean())
print("Mean seconds per observation:",
      df.exhaustive_seconds.mean())

print("Estimated 300-sample hours:",
      300 * df.exhaustive_seconds.mean() / 3600)

print("Elapsed current run (min):",
      (time.perf_counter() - start_time) / 60)

print("\nORIGINAL DATA PRESERVED")
print("OUTPUT:", OUT)
