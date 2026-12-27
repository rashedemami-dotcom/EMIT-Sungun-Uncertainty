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
PILOT = REV / "R28B_Continuous_Identifiability"
OUT = REV / "R28B_Full_Scene"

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

import sqlite3
import clarabel


def compute_bounds(y, E, a_star, r_star, pct):

    L_star = float(a_star.sum())
    f_star = a_star / L_star

    r_limit = (
        r_star * (1 + pct / 100)
        + RMSE_TOL
    )

    # Equivalent reduced residual representation.

    A = np.column_stack([E.T, -y])

    Q, R = np.linalg.qr(
        A, mode="reduced"
    )

    assert np.allclose(
        Q @ R, A,
        atol=1e-12,
        rtol=1e-12
    )

    assert np.allclose(
        Q.T @ Q,
        np.eye(8),
        atol=1e-12,
        rtol=1e-12
    )

    z_ref = np.r_[f_star, 1 / L_star]

    assert np.isclose(
        np.linalg.norm(A @ z_ref),
        np.linalg.norm(R @ z_ref),
        atol=1e-12,
        rtol=1e-10
    )

    f = cp.Variable(7)
    t = cp.Variable()

    direction = cp.Parameter(7)

    z = cp.hstack([f, t])

    constraints = [
        f >= 0,
        cp.sum(f) == 1,
        t >= 1,
        t <= 1 / THRESHOLD,
        cp.norm(R @ z, 2)
        <= np.sqrt(len(y)) * r_limit * t
    ]

    problem = cp.Problem(
        cp.Minimize(direction @ f),
        constraints
    )

    assert problem.is_dcp()
    assert problem.is_dpp()

    lower = np.zeros(7)
    upper = np.zeros(7)

    max_violation = 0.0

    attempts = [
        ("CLARABEL", {
            "tol_gap_abs": 1e-9,
            "tol_gap_rel": 1e-9,
            "tol_feas": 1e-9,
            "max_iter": 500
        }),
        ("CLARABEL", {
            "tol_gap_abs": 1e-8,
            "tol_gap_rel": 1e-8,
            "tol_feas": 1e-8,
            "max_iter": 1000
        }),
        ("SCS", {
            "eps_abs": 1e-9,
            "eps_rel": 1e-9,
            "max_iters": 250000,
            "normalize": True
        })
    ]

    for j in range(7):

        for sign in [1.0, -1.0]:

            d = np.zeros(7)
            d[j] = sign

            direction.value = d

            solved = False
            errors = []

            for solver, settings in attempts:

                try:

                    problem.solve(
                        solver=solver,
                        warm_start=False,
                        **settings
                    )

                    if problem.status != cp.OPTIMAL:

                        errors.append(
                            str(problem.status)
                        )

                        continue

                    fv = np.asarray(
                        f.value
                    ).reshape(7)

                    tv = float(t.value)

                    if (
                        not np.isfinite(fv).all()
                        or not np.isfinite(tv)
                        or tv <= 0
                    ):
                        continue

                    raw_candidate = fv / tv

                    # Validate on all original 248 bands.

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

                    if violation > CHECK_TOL:

                        errors.append(
                            f"Violation={violation}"
                        )

                        continue

                    if (
                        sign == 1
                        and fv[j] > f_star[j] + CHECK_TOL
                    ):
                        continue

                    if (
                        sign == -1
                        and fv[j] < f_star[j] - CHECK_TOL
                    ):
                        continue

                    max_violation = max(
                        max_violation,
                        violation
                    )

                    if sign == 1:
                        lower[j] = fv[j]
                    else:
                        upper[j] = fv[j]

                    solved = True

                    if solver == "SCS":

                        print(
                            "SCS FALLBACK PASS",
                            "Tolerance:", pct,
                            "Group:", j,
                            "Direction:", sign,
                            flush=True
                        )

                    break

                except cp.error.SolverError as e:

                    errors.append(repr(e))

            if not solved:

                raise RuntimeError(
                    f"Unresolved bound: "
                    f"pct={pct}, group={j}, "
                    f"sign={sign}, errors={errors}"
                )

    assert np.all(
        lower <= upper + CHECK_TOL
    )

    assert np.all(
        lower <= f_star + CHECK_TOL
    )

    assert np.all(
        upper >= f_star - CHECK_TOL
    )

    return (
        np.clip(lower, 0, 1),
        np.clip(upper, 0, 1),
        max_violation
    )



# ==========================================================
# 6. Full-scene protocol
# ==========================================================

selected = eligible.index.to_numpy(dtype=np.int64)

assert len(selected) == 16726
assert len(np.unique(selected)) == len(selected)

pilot_protocol = json.loads(
    (PILOT / "02_Pilot_Protocol.json").read_text(
        encoding="utf-8"
    )
)

pilot_report = json.loads(
    (PILOT / "06_Pilot_Report.json").read_text(
        encoding="utf-8"
    )
)

assert pilot_report["status"] == "PASS"

assert pilot_protocol["optimality_sha256"] == (
    sha256_file(optimality_path)
)

assert pilot_protocol["ambiguity_sha256"] == (
    sha256_file(ambiguity_path)
)

assert pilot_protocol["groups"] == GROUPS
assert pilot_protocol["tolerances_pct"] == TOLERANCES
assert pilot_protocol["brightness_threshold"] == THRESHOLD
assert pilot_protocol["rmse_absolute_tolerance"] == RMSE_TOL
assert pilot_protocol["solution_check_tolerance"] == CHECK_TOL

run_protocol = {
    "stage": "R28B_Full_Scene",
    "observations": len(selected),
    "groups": GROUPS,
    "tolerances_pct": TOLERANCES,
    "brightness_threshold": THRESHOLD,
    "rmse_tolerance": RMSE_TOL,
    "constraint_check_tolerance": CHECK_TOL,
    "solver": "CLARABEL",
    "primary_solver_tolerance": 1e-9,
    "retry_solver_tolerance": 1e-8,
    "cvxpy_version": cp.__version__,
    "clarabel_version": clarabel.__version__,
    "numpy_version": np.__version__,
    "matrix_scope": "Fixed exhaustive selected matrix",
    "optimality_sha256": sha256_file(optimality_path),
    "ambiguity_sha256": sha256_file(ambiguity_path),
    "pilot_protocol_sha256": sha256_file(
        PILOT / "02_Pilot_Protocol.json"
    ),
    "pilot_bounds_sha256": sha256_file(
        PILOT / "03_Pilot_Bounds.csv"
    ),
    "script_sha256": sha256_file(
        OUT / "R28B_Full_Scene.py"
    )
}

protocol_path = OUT / "01_Full_Scene_Protocol.json"

if protocol_path.exists():

    assert json.loads(
        protocol_path.read_text(encoding="utf-8")
    ) == run_protocol, "Full-scene protocol mismatch"

else:

    protocol_path.write_text(
        json.dumps(run_protocol, indent=2),
        encoding="utf-8"
    )

# ==========================================================
# 7. Transactional checkpoint database
# ==========================================================

db = sqlite3.connect(
    OUT / "02_Observation_Checkpoint.sqlite"
)

db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA synchronous=FULL")

db.execute("""
CREATE TABLE IF NOT EXISTS completed (
    observation_id INTEGER PRIMARY KEY,
    payload TEXT NOT NULL,
    elapsed REAL,
    origin TEXT NOT NULL
)
""")

db.execute("""
CREATE TABLE IF NOT EXISTS failures (
    observation_id INTEGER PRIMARY KEY,
    message TEXT NOT NULL
)
""")

db.commit()

def save_observation(obs, records, elapsed, origin):

    assert len(records) == 21

    payload = json.dumps(
        records,
        allow_nan=False
    )

    with db:

        db.execute(
            "INSERT OR REPLACE INTO completed "
            "VALUES (?, ?, ?, ?)",
            (int(obs), payload, elapsed, origin)
        )

        db.execute(
            "DELETE FROM failures WHERE observation_id=?",
            (int(obs),)
        )


# ==========================================================
# 8. Validate and recover all 20 pilot observations
# ==========================================================

def validate_records(obs, part):

    assert len(part) == 21

    assert not part.duplicated([
        "group", "relative_tolerance_pct"
    ]).any()

    assert set(part.group) == set(GROUPS)

    assert set(part.relative_tolerance_pct) == (
        set(TOLERANCES)
    )

    cols = [
        "lower_bound_pct",
        "upper_bound_pct",
        "reference_abundance_pct",
        "continuous_range_pp",
        "max_constraint_violation"
    ]

    assert np.isfinite(part[cols].to_numpy()).all()

    lo = part.lower_bound_pct.to_numpy()
    hi = part.upper_bound_pct.to_numpy()
    ref = part.reference_abundance_pct.to_numpy()

    tol = 100 * CHECK_TOL

    assert np.all(lo >= -tol)
    assert np.all(hi <= 100 + tol)
    assert np.all(lo <= hi + tol)
    assert np.all(lo <= ref + tol)
    assert np.all(hi >= ref - tol)

    assert np.allclose(
        part.continuous_range_pp,
        np.maximum(0, hi - lo),
        atol=tol,
        rtol=0
    )

    assert part.max_constraint_violation.max() <= CHECK_TOL

    row = a.loc[obs]

    assert np.all(
        part.source_row == int(row.source_row)
    )

    assert np.all(
        part.source_col == int(row.source_col)
    )

    assert np.allclose(
        part.reference_rmse,
        row.exhaustive_rmse,
        atol=RMSE_TOL,
        rtol=0
    )

    assert np.allclose(
        part.reference_brightness,
        row.exhaustive_brightness,
        atol=RMSE_TOL,
        rtol=0
    )

    for g, group in part.groupby("group"):

        assert np.all(
            group.selected_option ==
            int(row[f"{g}_exhaustive_option"])
        )

        assert np.allclose(
            group.reference_abundance_pct,
            100 * row[f"{g}_exhaustive_normalized"],
            atol=tol,
            rtol=0
        )

        group = group.sort_values(
            "relative_tolerance_pct"
        )

        assert np.all(
            np.diff(group.lower_bound_pct) <= tol
        )

        assert np.all(
            np.diff(group.upper_bound_pct) >= -tol
        )


pilot = pd.read_csv(
    PILOT / "03_Pilot_Bounds.csv"
)

assert len(pilot) == 420

assert set(pilot.observation_id) == (
    set(pilot_protocol["selected"])
)

existing = {
    int(x[0]) for x in db.execute(
        "SELECT observation_id FROM completed"
    )
}

for obs, part in pilot.groupby("observation_id"):

    obs = int(obs)

    assert obs in eligible.index

    validate_records(obs, part)

    if obs not in existing:

        save_observation(
            obs,
            part.to_dict("records"),
            None,
            "Recovered_Pilot"
        )

completed = {
    int(x[0]) for x in db.execute(
        "SELECT observation_id FROM completed"
    )
}

assert completed.issubset(set(selected))

print("RECOVERED OBSERVATIONS:", len(completed))
print("REMAINING:", len(selected) - len(completed))

# ==========================================================
# 9. Execute remaining observations
# ==========================================================

start_time = time.perf_counter()

new_count = 0
failure_count = 0

for obs in selected:

    obs = int(obs)

    if obs in completed:
        continue

    t0 = time.perf_counter()

    try:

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
        ) <= RMSE_TOL

        reproduced_rmse = np.sqrt(
            np.mean((a_star @ E - y) ** 2)
        )

        assert abs(
            reproduced_rmse - r_star
        ) <= RMSE_TOL

        records = []

        for pct in TOLERANCES:

            lower, upper, violation = compute_bounds(
                y, E, a_star, r_star, pct
            )

            for j, g in enumerate(GROUPS):

                records.append({
                    "observation_id": obs,
                    "source_row": int(unique_keys[obs, 0]),
                    "source_col": int(unique_keys[obs, 1]),
                    "category": "Full_Scene",
                    "group": g,
                    "relative_tolerance_pct": pct,
                    "selected_option": state[j],
                    "reference_rmse": r_star,
                    "reference_brightness": L_star,
                    "reference_abundance_pct":
                        float(100 * a_star[j] / L_star),
                    "lower_bound_pct":
                        float(100 * lower[j]),
                    "upper_bound_pct":
                        float(100 * upper[j]),
                    "continuous_range_pp":
                        float(100 * max(
                            0, upper[j] - lower[j]
                        )),
                    "max_constraint_violation":
                        float(violation)
                })

        validate_records(
            obs,
            pd.DataFrame(records)
        )

        elapsed = time.perf_counter() - t0

        save_observation(
            obs,
            records,
            elapsed,
            "Recovered_QR"
        )

        completed.add(obs)
        new_count += 1

    except Exception as e:

        failure_count += 1

        with db:

            db.execute(
                "INSERT OR REPLACE INTO failures "
                "VALUES (?, ?)",
                (obs, repr(e))
            )

        print(
            "FAILED:", obs,
            repr(e),
            flush=True
        )

        # Stop early if a systematic problem occurs.

        if new_count == 0 and failure_count >= 5:
            break

    if new_count > 0 and new_count % 100 == 0:

        total_elapsed = (
            time.perf_counter() - start_time
        )

        remaining = len(selected) - len(completed)

        eta = (
            remaining * total_elapsed /
            new_count / 60
        )

        print(
            f"[{len(completed)}/{len(selected)}]",
            f"New={new_count}",
            f"Failed={failure_count}",
            f"Elapsed={total_elapsed/60:.2f} min",
            f"ETA={eta:.2f} min",
            flush=True
        )

# ==========================================================
# 10. Consolidate saved results
# ==========================================================

rows = []

for obs, payload, elapsed, origin in db.execute(
    "SELECT * FROM completed ORDER BY observation_id"
):

    records = json.loads(payload)

    for record in records:
        record["result_origin"] = origin

    rows.extend(records)

df = pd.DataFrame(rows)

assert len(df) == len(completed) * 21

assert not df.duplicated([
    "observation_id",
    "relative_tolerance_pct",
    "group"
]).any()

df.to_csv(
    OUT / "03_Full_Scene_Bounds.csv",
    index=False
)

summary = df.groupby([
    "relative_tolerance_pct",
    "group"
]).agg(
    observations=("observation_id", "count"),
    mean_range_pp=("continuous_range_pp", "mean"),
    median_range_pp=("continuous_range_pp", "median"),
    p95_range_pp=(
        "continuous_range_pp",
        lambda x: x.quantile(.95)
    ),
    max_range_pp=("continuous_range_pp", "max")
).reset_index()

summary.to_csv(
    OUT / "04_Full_Scene_Summary.csv",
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

assert comparison.abundance_range_pp.notna().all()

comparison.to_csv(
    OUT / "05_R28_R28B_Comparison.csv",
    index=False
)

comparison_summary = comparison.groupby([
    "relative_tolerance_pct",
    "group"
]).agg(
    observations=("observation_id", "count"),
    discrete_mean_pp=("abundance_range_pp", "mean"),
    continuous_mean_pp=("continuous_range_pp", "mean")
).reset_index()

comparison_summary.to_csv(
    OUT / "06_Common_Support_Comparison.csv",
    index=False
)

failures = pd.read_sql_query(
    "SELECT * FROM failures",
    db
)

failures.to_csv(
    OUT / "07_Failed_Observations.csv",
    index=False
)

mean_time = db.execute(
    "SELECT AVG(elapsed) FROM completed "
    "WHERE elapsed IS NOT NULL"
).fetchone()[0]

report = {
    "expected_observations": len(selected),
    "completed_observations": len(completed),
    "missing_observations":
        len(selected) - len(completed),
    "bound_records": len(df),
    "completed_bound_problems":
        len(completed) * 42,
    "unresolved_failures": len(failures),
    "mean_seconds_per_new_observation": mean_time,
    "max_constraint_violation":
        float(df.max_constraint_violation.max()),
    "elapsed_current_run_minutes":
        (time.perf_counter() - start_time) / 60,
    "status": (
        "PASS"
        if len(completed) == len(selected)
        and len(failures) == 0
        else "INCOMPLETE"
    )
}

(OUT / "08_Full_Scene_Report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

db.close()

print("\n=== R28B FULL SCENE SUMMARY ===")
print(summary.round(6).to_string(index=False))

print("\n=== R28 VS R28B COMMON SUPPORT ===")
print(comparison_summary.round(6).to_string(index=False))

print("\n=== FINAL PERFORMANCE ===")

for k, v in report.items():
    print(k, ":", v)

if report["status"] == "PASS":
    print("\nR28B FULL SCENE COMPLETED")
else:
    print("\nR28B FULL SCENE INCOMPLETE")

print("ORIGINAL DATA PRESERVED")
print("NO EXHAUSTIVE SEARCH RERUN")
print("OUTPUT:", OUT)
