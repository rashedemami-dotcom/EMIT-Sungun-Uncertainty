from pathlib import Path
import numpy as np
import pandas as pd
import cvxpy as cp
import hashlib
import json
import time
import sys

# ==========================================================
# 1. Configuration
# ==========================================================

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"

R19 = REV / "R19_Real_Expanded_MESMA"
R26 = REV / "R26_R28_Full_Scene"
OUT = REV / "R28B_Continuous_Identifiability"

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

SEED = 20261216
THRESHOLD = 0.20
TOLERANCES = [0.1, 1.0, 5.0]
RMSE_TOL = 1e-8
CHECK_TOL = 1e-7

print("=" * 72)
print("R28B | CONTINUOUS ABUNDANCE IDENTIFIABILITY")
print("=" * 72)

# ==========================================================
# 2. Verify and recover original inputs
# ==========================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


protocol = json.loads(
    (R19 / "R19_Protocol.json").read_text(
        encoding="utf-8"
    )
)

benchmark = json.loads(
    (R26 / "02_Benchmark_Protocol.json").read_text(
        encoding="utf-8"
    )
)

paths = [
    ROOT / "04_Preprocessed/Sungun_EMIT_Final_60m.npz",
    ROOT / "05_Models/MESMA_Results.npz",
    ROOT / "05_Models/MESMA_Candidate_Models.csv"
]

for p in paths:
    digest = sha256_file(p)

    assert digest == protocol["source_hashes"][p.name]
    assert digest == benchmark["input_hashes"][p.name]

    print("HASH PASS:", p.name)

cube = np.load(paths[0], allow_pickle=False)
old = np.load(paths[1], allow_pickle=True)

mapping = pd.read_csv(
    paths[2]
).sort_values("model_id")

checkpoint_path = R19 / "R19_Checkpoint.npz"

assert sha256_file(checkpoint_path) == (
    benchmark["checkpoint_sha256"]
)

with np.load(checkpoint_path, allow_pickle=False) as d:
    original_keys = d["unique_keys"].copy()
    assert d["completed"].all()

assert old["classes"].astype(str).tolist() == GROUPS

# ==========================================================
# 3. Recover spectral options
# ==========================================================

old_E = np.asarray(
    old["candidate_endmembers"],
    dtype=np.float64
)

assert old_E.shape == (21, 7, 248)

options = [
    [old_E[0, j].copy()]
    for j in range(7)
]

for _, row in mapping.iterrows():

    mid = int(row["model_id"])

    if mid == 0:
        continue

    j = GROUPS.index(str(row["changed_group"]))

    options[j].append(old_E[mid, j].copy())

options = [np.stack(o) for o in options]

assert [len(o) for o in options] == [
    4, 6, 4, 3, 4, 3, 3
]

def matrix(state):
    return np.stack([
        options[j][state[j]]
        for j in range(7)
    ])

restricted = [(0,) * 7]

for j in range(7):
    for k in range(1, len(options[j])):
        state = [0] * 7
        state[j] = k
        restricted.append(tuple(state))

for mid, state in enumerate(restricted):

    assert np.allclose(
        matrix(state),
        old_E[mid],
        atol=1e-10,
        rtol=1e-10
    )

print("SPECTRAL OPTIONS: PASS")

# ==========================================================
# 4. Recover unique observed spectra
# ==========================================================

valid = cube["valid_mask"].astype(bool)

assert np.array_equal(
    valid, old["valid_mask"]
)

keys = np.column_stack([
    cube["source_row"][valid],
    cube["source_col"][valid]
]).astype(np.int64)

unique_keys, first, inverse = np.unique(
    keys,
    axis=0,
    return_index=True,
    return_inverse=True
)

assert np.array_equal(
    unique_keys, original_keys
)

Y_all = cube["reflectance"][valid].astype(np.float64)
Y = Y_all[first]

assert Y.shape == (18712, 248)
assert np.isfinite(Y).all()

assert np.allclose(
    Y_all, Y[inverse],
    atol=1e-7,
    rtol=1e-7
)

# ==========================================================
# 5. Recover exhaustive optimum results
# ==========================================================

optimality_path = R26 / "03_R26_Optimality.csv"
ambiguity_path = R26 / "05_R28_Abundance_Ambiguity.csv"

a = pd.read_csv(optimality_path)
b = pd.read_csv(ambiguity_path)

assert len(a) == 18712
assert a.observation_id.is_unique

a = a.set_index("observation_id").sort_index()

assert np.array_equal(
    a.index.to_numpy(),
    np.arange(len(Y))
)

assert np.array_equal(
    a[["source_row", "source_col"]].to_numpy(),
    unique_keys
)

eligible = a.loc[a.exhaustive_accepted].copy()

assert len(eligible) == 16726

print("Unique observations:", len(a))
print("Eligible observations:", len(eligible))

# ==========================================================
# 6. Select a challenging pilot sample
# ==========================================================

rng = np.random.default_rng(SEED)

selected = []
categories = {}

def add_samples(candidates, category, n=5):

    added = 0

    for obs in candidates:

        obs = int(obs)

        if obs in categories:
            continue

        selected.append(obs)
        categories[obs] = category

        added += 1

        if added == n:
            break

    assert added == n, category


# Large search gaps

add_samples(
    eligible.loc[
        ~eligible.optimum_match
    ].sort_values(
        "absolute_gap",
        ascending=False
    ).index,
    "High_Optimality_Gap"
)

# Large candidate-wise ambiguity at 1% tolerance

high_ambiguity = (
    b.loc[
        b.relative_tolerance_pct == 1.0
    ]
    .groupby("observation_id")["abundance_range_pp"]
    .max()
    .reindex(eligible.index)
    .dropna()
    .sort_values(ascending=False)
)

add_samples(
    high_ambiguity.index,
    "High_R28_Ambiguity"
)

# Close to brightness threshold

add_samples(
    eligible.sort_values(
        "exhaustive_brightness"
    ).index,
    "Low_Brightness"
)

# Ordinary observations

ordinary = eligible.loc[
    eligible.optimum_match
    & (eligible.exhaustive_brightness >= 0.3)
]

add_samples(
    rng.permutation(ordinary.index.to_numpy()),
    "Random_Ordinary"
)

assert len(selected) == 20
assert len(set(selected)) == 20

manifest = pd.DataFrame({
    "observation_id": selected,
    "category": [categories[i] for i in selected]
})

manifest.to_csv(
    OUT / "01_Pilot_Manifest.csv",
    index=False
)

run_protocol = {
    "stage": "R28B_Pilot",
    "seed": SEED,
    "selected": selected,
    "groups": GROUPS,
    "tolerances_pct": TOLERANCES,
    "brightness_threshold": THRESHOLD,
    "rmse_absolute_tolerance": RMSE_TOL,
    "solution_check_tolerance": CHECK_TOL,
    "solver": "CLARABEL",
    "cvxpy_version": cp.__version__,
    "numpy_version": np.__version__,
    "matrix_scope": "Fixed exhaustive selected matrix",
    "optimality_sha256": sha256_file(optimality_path),
    "ambiguity_sha256": sha256_file(ambiguity_path),
    "benchmark_protocol_sha256": sha256_file(
        R26 / "02_Benchmark_Protocol.json"
    )
}

protocol_file = OUT / "02_Pilot_Protocol.json"

if protocol_file.exists():

    assert json.loads(
        protocol_file.read_text(encoding="utf-8")
    ) == run_protocol, "Pilot protocol mismatch"

else:

    protocol_file.write_text(
        json.dumps(run_protocol, indent=2),
        encoding="utf-8"
    )

# ==========================================================
# 7. Continuous normalized abundance bounds
# ==========================================================

def compute_bounds(y, E, a_star, r_star, pct):

    L_star = float(a_star.sum())
    f_star = a_star / L_star

    r_limit = (
        r_star * (1 + pct / 100)
        + RMSE_TOL
    )

    f = cp.Variable(7)
    t = cp.Variable()

    direction = cp.Parameter(7)

    constraints = [
        f >= 0,
        cp.sum(f) == 1,
        t >= 1,
        t <= 1 / THRESHOLD,
        cp.norm(E.T @ f - t * y, 2)
        <= np.sqrt(len(y)) * r_limit * t
    ]

    problem = cp.Problem(
        cp.Minimize(direction @ f),
        constraints
    )

    assert problem.is_dcp()
    assert problem.is_dpp()

    f.value = f_star
    t.value = 1 / L_star

    lower = np.zeros(7)
    upper = np.zeros(7)

    max_violation = 0.0

    for j in range(7):

        for sign in [1.0, -1.0]:

            d = np.zeros(7)
            d[j] = sign

            direction.value = d

            problem.solve(
                solver="CLARABEL",
                warm_start=True,
                tol_gap_abs=1e-9,
                tol_gap_rel=1e-9,
                tol_feas=1e-9,
                max_iter=300
            )

            if problem.status != cp.OPTIMAL:

                print(
                    "Numerical retry:",
                    problem.status,
                    "Tolerance:", pct,
                    "Group:", j,
                    "Direction:", sign,
                    flush=True
                )

                problem.solve(
                    solver="CLARABEL",
                    warm_start=False,
                    tol_gap_abs=1e-8,
                    tol_gap_rel=1e-8,
                    tol_feas=1e-8,
                    max_iter=500
                )

            if problem.status != cp.OPTIMAL:
                raise RuntimeError(
                    f"Unresolved solver status: {problem.status}"
                )

            fv = np.asarray(f.value).reshape(7)
            tv = float(t.value)

            assert np.isfinite(fv).all()
            assert np.isfinite(tv)
            assert tv > 0

            raw_candidate = fv / tv

            rmse = float(np.sqrt(np.mean(
                (raw_candidate @ E - y) ** 2
            )))

            violation = max(
                0.0,
                -float(fv.min()),
                abs(float(fv.sum()) - 1),
                1 - tv,
                tv - 1 / THRESHOLD,
                rmse - r_limit
            )

            max_violation = max(
                max_violation, violation
            )

            assert violation <= CHECK_TOL, (
                "Constraint violation", violation
            )

            if sign == 1:
                lower[j] = fv[j]
            else:
                upper[j] = fv[j]

    assert np.all(lower <= upper + CHECK_TOL)

    assert np.all(
        lower <= f_star + CHECK_TOL
    )

    assert np.all(
        upper >= f_star - CHECK_TOL
    )

    lower = np.clip(lower, 0, 1)
    upper = np.clip(upper, 0, 1)

    return lower, upper, max_violation

# ==========================================================
# 8. Execute pilot
# ==========================================================

rows = []
times = []
completed_ids = set()

saved_path = OUT / "03_Pilot_Bounds.csv"

if saved_path.exists():

    recovered = pd.read_csv(saved_path)

    for obs, part in recovered.groupby("observation_id"):

        if (
            len(part) == 21
            and int(obs) in selected
            and not part.duplicated([
                "group",
                "relative_tolerance_pct"
            ]).any()
            and set(part["group"]) == set(GROUPS)
            and set(part["relative_tolerance_pct"])
                == set(TOLERANCES)
            and part["max_constraint_violation"].max()
                <= CHECK_TOL
            and np.isfinite(
                part[[
                    "lower_bound_pct",
                    "upper_bound_pct",
                    "continuous_range_pp"
                ]].to_numpy()
            ).all()
        ):

            rows.extend(part.to_dict("records"))
            completed_ids.add(int(obs))

    print(
        "RECOVERED COMPLETE OBSERVATIONS:",
        len(completed_ids)
    )

start_time = time.perf_counter()

for position, obs in enumerate(selected, 1):

    if obs in completed_ids:

        print(
            f"[{position}/20]",
            f"ID={obs}",
            "RECOVERED",
            flush=True
        )

        continue

    t0 = time.perf_counter()

    row = a.loc[obs]

    state = [
        int(row[f"{g}_exhaustive_option"])
        for g in GROUPS
    ]

    E = matrix(state)

    a_star = np.array([
        row[f"{g}_exhaustive_raw"]
        for g in GROUPS
    ], dtype=np.float64)

    y = Y[obs]

    r_star = float(row.exhaustive_rmse)

    L_star = float(a_star.sum())

    assert a_star.min() >= -1e-7
    assert THRESHOLD <= L_star <= 1 + 1e-6

    assert abs(
        L_star - row.exhaustive_brightness
    ) <= 1e-8

    reproduced_rmse = np.sqrt(
        np.mean((a_star @ E - y) ** 2)
    )

    assert abs(
        reproduced_rmse - r_star
    ) <= RMSE_TOL

    previous_lower = None
    previous_upper = None

    for pct in TOLERANCES:

        lower, upper, violation = compute_bounds(
            y, E, a_star, r_star, pct
        )

        # Larger error tolerance must not shrink
        # the feasible abundance interval.

        if previous_lower is not None:

            assert np.all(
                lower <= previous_lower + CHECK_TOL
            )

            assert np.all(
                upper >= previous_upper - CHECK_TOL
            )

        previous_lower = lower.copy()
        previous_upper = upper.copy()

        for j, g in enumerate(GROUPS):

            rows.append({
                "observation_id": obs,
                "source_row": int(unique_keys[obs, 0]),
                "source_col": int(unique_keys[obs, 1]),
                "category": categories[obs],
                "group": g,
                "relative_tolerance_pct": pct,
                "selected_option": state[j],
                "reference_rmse": r_star,
                "reference_brightness": L_star,
                "reference_abundance_pct":
                    100 * a_star[j] / L_star,
                "lower_bound_pct": 100 * lower[j],
                "upper_bound_pct": 100 * upper[j],
                "continuous_range_pp":
                    100 * max(0, upper[j] - lower[j]),
                "max_constraint_violation": violation
            })

    elapsed = time.perf_counter() - t0
    times.append(elapsed)

    tmp = OUT / "03_Pilot_Bounds.tmp.csv"

    pd.DataFrame(rows).to_csv(
        tmp, index=False
    )

    tmp.replace(
        OUT / "03_Pilot_Bounds.csv"
    )

    print(
        f"[{position}/20]",
        f"ID={obs}",
        categories[obs],
        f"Time={elapsed:.3f}s",
        "PASS",
        flush=True
    )

# ==========================================================
# 9. Scientific summary
# ==========================================================

df = pd.DataFrame(rows)

assert len(df) == 420

assert not df.duplicated([
    "observation_id",
    "group",
    "relative_tolerance_pct"
]).any()

summary = df.groupby([
    "relative_tolerance_pct",
    "group"
]).agg(
    observations=("observation_id", "count"),
    mean_range_pp=("continuous_range_pp", "mean"),
    median_range_pp=("continuous_range_pp", "median"),
    max_range_pp=("continuous_range_pp", "max")
).reset_index()

summary.to_csv(
    OUT / "04_Pilot_Summary.csv",
    index=False
)

comparison = df.merge(
    b[[
        "observation_id",
        "relative_tolerance_pct",
        "group",
        "abundance_range_pp"
    ]],
    on=[
        "observation_id",
        "relative_tolerance_pct",
        "group"
    ],
    how="left",
    validate="one_to_one"
)

comparison.to_csv(
    OUT / "05_R28_R28B_Comparison.csv",
    index=False
)

elapsed_total = time.perf_counter() - start_time

report = {
    "observations": len(selected),
    "optimization_problems": len(selected) * 42,
    "bound_records": len(df),
    "mean_seconds_per_observation": (float(np.mean(times)) if times else None),
    "max_constraint_violation": float(
        df.max_constraint_violation.max()
    ),
    "estimated_eligible_scene_hours":
        (float(len(eligible) * np.mean(times) / 3600) if times else None),
    "elapsed_seconds": elapsed_total,
    "status": "PASS",
    "recovered_observations": len(completed_ids),
    "newly_computed_observations": len(times),
    "primary_solver_tolerance": 1e-9,
    "retry_solver_tolerance": 1e-8,
    "timing_scope": "Newly computed observations only"
}

(OUT / "06_Pilot_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== R28B PILOT SUMMARY ===")
print(summary.round(5).to_string(index=False))

print("\n=== PERFORMANCE ===")

for k, v in report.items():
    print(k, ":", v)

print("\nR28B PILOT COMPLETED")
print("ORIGINAL DATA PRESERVED")
print("NO EXHAUSTIVE SEARCH RERUN")
print("OUTPUT:", OUT)
