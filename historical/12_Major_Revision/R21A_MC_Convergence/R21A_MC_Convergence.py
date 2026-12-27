from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls, minimize
import ast
import json
import hashlib
import time

ROOT = Path(r"D:\dade\Hyperspectral_NW_Iran")
REV = ROOT / "12_Major_Revision"
OUT = REV / "R21A_MC_Convergence"

OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "Kaolinite", "Muscovite_Illite", "Chlorite",
    "Calcite", "Iron_Oxides", "Soil_Rock",
    "Vegetation"
]

SEED = 42
N_SAMPLE = 1000
N_DRAWS = 500
CHECKS = [50, 100, 200, 500]
SAVE_EVERY = 10

MAX_SWEEPS = 4
N_STARTS = 2
THRESHOLD = 0.20
MIN_ACCEPTANCE = 0.80

SCENARIOS = [
    "Sensor_Only",
    "Endmember_Only",
    "Combined"
]

t0 = time.time()

print("="*72)
print("R21A - MONTE CARLO CONVERGENCE")
print("="*72)

# =================================================
# 1. Existing inputs
# =================================================

r19dir = REV / "R19_Real_Expanded_MESMA"

files = {
    "cube": ROOT / "04_Preprocessed" /
        "Sungun_EMIT_Final_60m.npz",

    "library": ROOT / "02_Spectral_Library" /
        "Sungun_Seven_Group_Candidates.npz",

    "old": ROOT / "05_Models" /
        "MESMA_Results.npz",

    "mapping": ROOT / "05_Models" /
        "MESMA_Candidate_Models.csv",

    "r19": r19dir /
        "R19_Expanded_MESMA_Results.npz",

    "solver": r19dir /
        "R19_Real_Expanded_MESMA.py"
}

for name,p in files.items():

    if not p.is_file():
        raise FileNotFoundError(p)

cube = np.load(files["cube"])
lib = np.load(files["library"], allow_pickle=True)
old = np.load(files["old"], allow_pickle=True)
r19 = np.load(files["r19"], allow_pickle=True)

mapping = pd.read_csv(
    files["mapping"]
).sort_values("model_id")

valid = cube["valid_mask"].astype(bool)

assert np.array_equal(valid, r19["valid_mask"])
assert np.array_equal(valid, old["valid_mask"])

assert r19["classes"].astype(str).tolist() == GROUPS

spectra = np.asarray(lib["spectra"], dtype=np.float64)
sample_keys = lib["sample_keys"].astype(str)
lib_groups = lib["groups"].astype(str)

old_E = np.asarray(
    old["candidate_endmembers"],
    dtype=np.float64
)

assert spectra.shape == (33,248)
assert old_E.shape == (21,7,248)

assert np.allclose(
    lib["wavelengths"],
    cube["wavelengths"],
    atol=1e-3, rtol=0
)

assert np.isfinite(spectra).all()

# =================================================
# 2. Recover family membership
# =================================================

families = [[] for _ in GROUPS]

for _,row in mapping.iterrows():

    mid = int(row["model_id"])

    if mid == 0:
        continue

    g = str(row["changed_group"])
    family = str(row["family"])

    j = GROUPS.index(g)

    ids = np.flatnonzero(
        (lib_groups == g) &
        np.array([
            s.startswith(family)
            for s in sample_keys
        ])
    )

    if len(ids) == 0:
        raise RuntimeError(
            f"Missing family: {family}"
        )

    reconstructed = spectra[ids].mean(axis=0)

    if not np.allclose(
        reconstructed,
        old_E[mid,j],
        atol=1e-6,
        rtol=1e-5
    ):
        raise RuntimeError(
            f"Family reconstruction mismatch: {family}"
        )

    families[j].append({
        "name": family,
        "indices": ids,
        "mean": old_E[mid,j].copy()
    })

family_counts = [len(f) for f in families]

assert family_counts == [3,5,3,2,3,2,2]

all_ids = np.concatenate([
    f["indices"]
    for group in families
    for f in group
])

assert np.array_equal(
    np.sort(all_ids),
    np.arange(33)
)

print("FAMILY RECONSTRUCTION: PASS")
print("FAMILY COUNTS:", family_counts)

# =================================================
# 3. Recover the exact R19 solver
# =================================================

source = files["solver"].read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ["solve","search"]
]

assert {n.name for n in nodes} == {
    "solve","search"
}

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, str(files["solver"]), "exec"),
    globals()
)

base_options = [
    np.stack(
        [old_E[0,j]] +
        [f["mean"] for f in families[j]]
    )
    for j in range(7)
]

options = base_options
counts = [len(o) for o in options]

assert counts == [4,6,4,3,4,3,3]

base = (0,)*7
restricted_states = [base]

for j in range(7):

    for k in range(1,counts[j]):

        s = list(base)
        s[j] = k

        restricted_states.append(tuple(s))

assert len(restricted_states) == 21

print("R19 SOLVER RECOVERED: PASS")

# =================================================
# 4. Unique source observations
# =================================================

keys = np.column_stack([
    cube["source_row"][valid],
    cube["source_col"][valid]
])

unique_keys, first, inverse = np.unique(
    keys,
    axis=0,
    return_index=True,
    return_inverse=True
)

assert len(unique_keys) == 18712

assert np.array_equal(
    unique_keys, r19["unique_keys"]
)

Y = cube["reflectance"][valid][first].astype(
    np.float64
)

U = cube["uncertainty"][valid][first].astype(
    np.float64
)

assert Y.shape == U.shape
assert np.isfinite(Y).all()
assert np.isfinite(U).all()
assert np.all(U >= 0)

brightness = r19["brightness"][valid][first]
residual = r19["rmse"][valid][first]

raw = r19["raw_abundance"][valid][first]

assert np.isfinite(raw).all()

# =================================================
# 5. Stratified sample selection
# =================================================

brightness_bins = np.digitize(
    brightness,
    [0.10,0.20,0.40,0.60,0.80]
)

rmse_bins = np.digitize(
    residual,
    np.quantile(residual,[0.25,0.50,0.75])
)

dominant = np.argmax(raw,axis=1)

strata = np.column_stack([
    brightness_bins,
    rmse_bins,
    dominant
])

_,stratum_id = np.unique(
    strata,axis=0,return_inverse=True
)

rng_sample = np.random.default_rng(SEED)

groups = [
    np.flatnonzero(stratum_id == s)
    for s in np.unique(stratum_id)
]

sizes = np.array([len(g) for g in groups])

target = N_SAMPLE*sizes/sizes.sum()

allocation = np.floor(target).astype(int)

remaining = N_SAMPLE-allocation.sum()

order = np.argsort(
    -(target-allocation),
    kind="stable"
)

allocation[order[:remaining]] += 1

selected = []

for ids,n in zip(groups,allocation):

    if n > 0:

        selected.extend(
            rng_sample.choice(
                ids,size=n,replace=False
            ).tolist()
        )

selected = np.array(
    sorted(selected),dtype=np.int64
)

assert len(selected) == N_SAMPLE
assert len(np.unique(selected)) == N_SAMPLE

ys = Y[selected]
us = U[selected]

sample_table = pd.DataFrame({
    "unique_id": selected,
    "source_row": unique_keys[selected,0],
    "source_col": unique_keys[selected,1],
    "brightness": brightness[selected],
    "rmse": residual[selected],
    "dominant_group": [
        GROUPS[i] for i in dominant[selected]
    ],
    "stratum": stratum_id[selected]
})

sample_table.to_csv(
    OUT / "R21A_Selected_Observations.csv",
    index=False
)

print("SELECTED UNIQUE OBSERVATIONS:", len(selected))
print("BASELINE ACCEPTED:", np.sum(
    brightness[selected] >= THRESHOLD
))

# =================================================
# 6. Reproducibility and checkpoint
# =================================================

def sha256_file(p):

    h = hashlib.sha256()

    with open(p,"rb") as f:

        for block in iter(
            lambda: f.read(1024*1024),b""
        ):
            h.update(block)

    return h.hexdigest()

protocol = {
    "seed": SEED,
    "sample_size": N_SAMPLE,
    "draws": N_DRAWS,
    "checkpoints": CHECKS,
    "threshold": THRESHOLD,
    "minimum_acceptance": MIN_ACCEPTANCE,
    "scenarios": SCENARIOS,
    "max_sweeps": MAX_SWEEPS,
    "search_starts": N_STARTS,
    "noise_model": "Independent Gaussian bands",
    "library_model": "Within-family spectrum sampling",
    "model_reselection": True,
    "source_hashes": {
        k:sha256_file(p)
        for k,p in files.items()
    }
}

protocol_path = OUT / "R21A_Protocol.json"

if protocol_path.exists():

    previous = json.loads(
        protocol_path.read_text(encoding="utf-8")
    )

    assert previous == protocol

else:

    protocol_path.write_text(
        json.dumps(protocol,indent=2),
        encoding="utf-8"
    )

checkpoint = OUT / "R21A_Checkpoint.npz"

results = np.full(
    (3,N_DRAWS,N_SAMPLE,7),
    np.nan,dtype=np.float32
)

accepted = np.zeros(
    (3,N_DRAWS,N_SAMPLE),dtype=bool
)

finished = np.zeros(N_DRAWS,dtype=bool)

if checkpoint.exists():

    with np.load(checkpoint) as z:

        assert np.array_equal(
            z["selected"],selected
        )

        results = z["results"]
        accepted = z["accepted"]
        finished = z["finished"]

    print("RESUMED DRAWS:",finished.sum())

def save_checkpoint():

    tmp = OUT / "R21A_Checkpoint.tmp.npz"

    np.savez_compressed(
        tmp,
        selected=selected,
        results=results,
        accepted=accepted,
        finished=finished
    )

    tmp.replace(checkpoint)

# =================================================
# 7. Monte Carlo spectral perturbation
# =================================================

def draw_library(rng):

    new_options = []

    for group in families:

        sampled = np.stack([
            spectra[rng.choice(f["indices"])]
            for f in group
        ])

        fixed = sampled.mean(axis=0)

        new_options.append(
            np.vstack([fixed,sampled])
        )

    return new_options

def run_scenario(observations, spectral_options):

    global options

    options = spectral_options

    output = np.full(
        (N_SAMPLE,7),
        np.nan,dtype=np.float32
    )

    ok = np.zeros(N_SAMPLE,dtype=bool)

    for i,y in enumerate(observations):

        a,rmse,state,rr,ne = search(y)

        b = a.sum()

        if b >= THRESHOLD:

            output[i] = a/b
            ok[i] = True

    if ok.any():

        assert np.allclose(
            output[ok].sum(axis=1),
            1.0,atol=1e-6
        )

    return output,ok

# =================================================
# 8. Convergence statistics
# =================================================

def summarize(n):

    import warnings

    rows = []

    for s,name in enumerate(SCENARIOS):

        x = results[s,:n]
        rate = accepted[s,:n].mean(axis=0)

        eligible = rate >= MIN_ACCEPTANCE

        if not eligible.any():
            continue

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",RuntimeWarning
            )

            sd = np.nanstd(
                x[:,eligible],
                axis=0,ddof=1
            )

            q = np.nanpercentile(
                x[:,eligible],
                [2.5,97.5],axis=0
            )

        width = q[1]-q[0]

        for j,g in enumerate(GROUPS):

            rows.append({
                "draws": n,
                "scenario": name,
                "group": g,
                "eligible_pixels": int(
                    eligible.sum()
                ),
                "mean_acceptance_pct":
                    100*rate.mean(),
                "mean_sd_pp":
                    100*np.mean(sd[:,j]),
                "median_sd_pp":
                    100*np.median(sd[:,j]),
                "mean_interval_width_pp":
                    100*np.mean(width[:,j]),
                "median_interval_width_pp":
                    100*np.median(width[:,j])
            })

    return pd.DataFrame(rows)

# =================================================
# 9. Execute all draws
# =================================================

print("\nSTARTING MONTE CARLO")
print("DRAWS PER SCENARIO:",N_DRAWS)

new_draws = 0

try:

    for d in np.flatnonzero(~finished):

        rng = np.random.default_rng(
            np.random.SeedSequence([SEED,int(d)])
        )

        noise = rng.normal(
            size=ys.shape
        )*us

        variable_options = draw_library(rng)

        scenarios = [
            (ys+noise,base_options),
            (ys,variable_options),
            (ys+noise,variable_options)
        ]

        for s,(obs,opt) in enumerate(scenarios):

            result,ok = run_scenario(obs,opt)

            results[s,d] = result
            accepted[s,d] = ok

        finished[d] = True
        new_draws += 1

        n = int(finished.sum())

        if n % SAVE_EVERY == 0:

            save_checkpoint()

            elapsed = (time.time()-t0)/60

            eta = (
                elapsed/max(new_draws,1) *
                (N_DRAWS-n)
            )

            print(
                f"Draws: {n}/{N_DRAWS}",
                f"| Elapsed: {elapsed:.2f} min",
                f"| ETA: {eta:.2f} min",
                flush=True
            )

        if n in CHECKS:

            assert finished[:n].all()

            table = summarize(n)

            table.to_csv(
                OUT / f"R21A_Convergence_{n}.csv",
                index=False
            )

            print(
                "\nCONVERGENCE CHECKPOINT:",n,
                flush=True
            )

            print(
                table.round(4).to_string(index=False),
                flush=True
            )

finally:

    save_checkpoint()

assert finished.all()

# =================================================
# 10. Fixed-support convergence comparison
# =================================================

all_tables = [
    summarize(n) for n in CHECKS
]

pd.concat(
    all_tables,ignore_index=True
).to_csv(
    OUT / "R21A_All_Convergence_Statistics.csv",
    index=False
)

fixed = np.ones(N_SAMPLE,dtype=bool)

for s in range(3):

    for n in CHECKS:

        fixed &= (
            accepted[s,:n].mean(axis=0)
            >= MIN_ACCEPTANCE
        )

if not fixed.any():
    raise RuntimeError("No common eligible support")

rows = []

for s,name in enumerate(SCENARIOS):

    ref = results[s,:,fixed,:]

    # Keep axes in draw, pixel, group order.
    ref = results[s][:,fixed,:]

    ref_sd = np.nanstd(
        ref,axis=0,ddof=1
    )

    ref_q = np.nanpercentile(
        ref,[2.5,97.5],axis=0
    )

    for n in CHECKS:

        x = results[s,:n][:,fixed,:]

        sd = np.nanstd(
            x,axis=0,ddof=1
        )

        q = np.nanpercentile(
            x,[2.5,97.5],axis=0
        )

        for j,g in enumerate(GROUPS):

            rows.append({
                "scenario":name,
                "group":g,
                "draws":n,
                "common_pixels":int(fixed.sum()),
                "mean_sd_pp":
                    100*np.mean(sd[:,j]),
                "mean_sd_abs_difference_pp":
                    100*np.mean(
                        np.abs(sd[:,j]-ref_sd[:,j])
                    ),
                "p95_sd_abs_difference_pp":
                    100*np.percentile(
                        np.abs(sd[:,j]-ref_sd[:,j]),95
                    ),
                "mean_lower_abs_difference_pp":
                    100*np.mean(
                        np.abs(q[0,:,j]-ref_q[0,:,j])
                    ),
                "mean_upper_abs_difference_pp":
                    100*np.mean(
                        np.abs(q[1,:,j]-ref_q[1,:,j])
                    )
            })

convergence = pd.DataFrame(rows)

convergence.to_csv(
    OUT / "R21A_Fixed_Support_Convergence.csv",
    index=False
)

print("\n=== FIXED SUPPORT CONVERGENCE ===")
print(convergence.round(4).to_string(index=False))

print("\nCOMMON ELIGIBLE PIXELS:",fixed.sum())

print("ELAPSED MIN:",round(
    (time.time()-t0)/60,2
))

print("R21A FINISHED")
print("ORIGINAL DATA PRESERVED")
print("OUTPUT:",OUT)

