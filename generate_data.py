"""
generate_data.py
Pharma Sales Force Effectiveness & Territory Optimization
Phase 1 - Step 1.2: Generate synthetic HCP/rep/visit/Rx data

Produces four CSVs into data/raw/:
    hcps.csv, reps.csv, territories.csv, visits.csv, rx_volume.csv

Design notes (see Step 1.1):
- HCP decile (1-10 prescribing potential) is Pareto-skewed: most HCPs are
  low-decile, only a few are decile 9-10.
- Visit frequency correlates with decile but with realistic noise - not
  every high-decile HCP gets visited enough. This is the "coverage" gap.
- Rx volume = baseline_rx + (visits_that_month * lift_factor) + noise, so
  a real, recoverable signal exists for later modeling.
- Two deliberate territory imbalances are built in:
    1. One territory has many high-decile HCPs but relatively few reps
       (under-resourced / overloaded reps).
    2. One territory has low HCP potential but relatively more reps
       (over-resourced).
"""

import numpy as np
import pandas as pd

try:
    from faker import Faker
    fake = Faker()
    Faker.seed(42)
    USE_FAKER = True
except ImportError:
    USE_FAKER = False
    print("NOTE: 'faker' not installed - falling back to simple generated names.")
    print("Run: pip install faker  (then re-run this script for nicer names)\n")

# ----------------------------------------------------------------------
# 0. CONFIG / REPRODUCIBILITY
# ----------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

OUT_DIR = "data/raw"
import os
os.makedirs(OUT_DIR, exist_ok=True)

N_TERRITORIES = 12
N_REPS = 12          # 1 rep per territory to start; we add imbalance below
N_HCPS = 220          # ~18 HCPs per territory on average
MONTHS = pd.date_range("2025-01-01", periods=6, freq="MS")  # 6 months of history

SPECIALTIES = [
    "Cardiology", "Endocrinology", "Oncology", "Neurology",
    "Primary Care", "Rheumatology", "Pulmonology", "Psychiatry",
]
REGIONS = [f"Region {i+1}" for i in range(N_TERRITORIES)]

# ----------------------------------------------------------------------
# helper: name generator (faker if available, else simple fallback)
# ----------------------------------------------------------------------
_first = ["James", "Mary", "Robert", "Patricia", "John", "Linda", "Michael",
          "Elizabeth", "David", "Susan", "Priya", "Amit", "Wei", "Fatima",
          "Carlos", "Elena", "Sophia", "Liam", "Noah", "Olivia"]
_last = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
         "Miller", "Davis", "Rodriguez", "Martinez", "Patel", "Chen",
         "Khan", "Nguyen", "Kim", "Lopez", "Clark", "Lewis"]

def gen_name(rng):
    if USE_FAKER:
        return fake.name()
    return f"{rng.choice(_first)} {rng.choice(_last)}"

rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------
# 1. TERRITORIES
# ----------------------------------------------------------------------
# num_hcps assigned intentionally unevenly (some territories much larger)
base_counts = rng.integers(12, 26, size=N_TERRITORIES)
# force one deliberately large, high-potential territory (index 0)
base_counts[0] = 30
# force one deliberately small territory (index 1)
base_counts[1] = 10
# rescale so total roughly matches N_HCPS
base_counts = (base_counts / base_counts.sum() * N_HCPS).round().astype(int)
diff = N_HCPS - base_counts.sum()
base_counts[-1] += diff  # absorb rounding remainder

territories = pd.DataFrame({
    "territory_id": range(1, N_TERRITORIES + 1),
    "region_name": REGIONS,
    "num_hcps": base_counts,
})

# ----------------------------------------------------------------------
# 2. REPS  (deliberate imbalance: territory 1 UNDER-staffed, territory 2 OVER-staffed)
# ----------------------------------------------------------------------
# Start 1 rep per territory, then adjust:
#  - Territory 1 (large, high-potential) keeps only 1 rep -> overloaded
#  - Territory 2 (small) gets 2 reps -> over-resourced
rep_rows = []
rep_id = 1
for t in territories["territory_id"]:
    n_reps_here = 1
    if t == 2:
        n_reps_here = 2  # over-resourced small territory
    for _ in range(n_reps_here):
        rep_rows.append({
            "rep_id": rep_id,
            "name": gen_name(rng),
            "territory_id": t,
            "tenure_months": int(rng.integers(3, 96)),
        })
        rep_id += 1

reps = pd.DataFrame(rep_rows)

# ----------------------------------------------------------------------
# 3. HCPS  (Pareto-skewed decile within each territory)
# ----------------------------------------------------------------------
hcp_rows = []
hcp_id = 1
for _, row in territories.iterrows():
    t_id = row["territory_id"]
    n = row["num_hcps"]

    # Pareto-like skew: draw from a power distribution, map to deciles 1-10
    # Territory 1 is deliberately shifted toward higher deciles (high-value territory)
    raw = rng.power(a=2.0, size=n)  # values in (0,1), skewed toward 1 with a=2
    if t_id == 1:
        raw = np.clip(raw + 0.25, 0, 1)  # shift up -> more high-decile HCPs
    decile = np.ceil(raw * 10).astype(int).clip(1, 10)

    for d in decile:
        baseline = int(rng.normal(loc=20 + d * 8, scale=5))
        baseline = max(baseline, 5)
        hcp_rows.append({
            "hcp_id": hcp_id,
            "name": gen_name(rng),
            "specialty": rng.choice(SPECIALTIES),
            "territory_id": t_id,
            "decile": d,
            "baseline_rx": baseline,
        })
        hcp_id += 1

hcps = pd.DataFrame(hcp_rows)

# ----------------------------------------------------------------------
# 4. VISITS  (6 months of logs; frequency correlates with decile + noise)
# ----------------------------------------------------------------------
# Expected visits/month scales with decile, but reps in overloaded
# territories (territory 1) simply can't keep up -> lower actual coverage.
visit_rows = []
visit_id = 1

hcp_to_territory = hcps.set_index("hcp_id")["territory_id"].to_dict()
territory_rep_count = reps.groupby("territory_id")["rep_id"].count().to_dict()
territory_reps = reps.groupby("territory_id")["rep_id"].apply(list).to_dict()

for _, hcp in hcps.iterrows():
    t_id = hcp["territory_id"]
    decile = hcp["decile"]
    n_reps_in_territory = territory_rep_count[t_id]

    # base expected visits/month rises with decile
    expected_visits = 0.3 + (decile / 10) * 2.2  # ~0.5 to ~2.5 visits/month

    # capacity penalty: if territory is understaffed relative to its HCP load,
    # actual visit rate is suppressed (this creates the "coverage gap")
    hcps_per_rep = territories.loc[territories.territory_id == t_id, "num_hcps"].values[0] / n_reps_in_territory
    capacity_factor = np.clip(14 / hcps_per_rep, 0.35, 1.15)
    expected_visits *= capacity_factor

    for month in MONTHS:
        n_visits = rng.poisson(lam=max(expected_visits, 0.05))
        available_reps = territory_reps[t_id]
        for _ in range(n_visits):
            visit_day = rng.integers(1, 28)
            visit_rows.append({
                "visit_id": visit_id,
                "rep_id": rng.choice(available_reps),
                "hcp_id": hcp["hcp_id"],
                "visit_date": (month + pd.Timedelta(days=int(visit_day) - 1)).date(),
                "call_type": rng.choice(["in-person", "virtual"], p=[0.75, 0.25]),
            })
            visit_id += 1

visits = pd.DataFrame(visit_rows)

# ----------------------------------------------------------------------
# 5. RX_VOLUME  (baseline + visit lift + noise, monthly)
# ----------------------------------------------------------------------
LIFT_FACTOR = 6.5  # each visit that month adds ~6.5 Rx units, on average

visits_per_hcp_month = (
    visits.assign(month=pd.to_datetime(visits["visit_date"]).values.astype("datetime64[M]"))
          .groupby(["hcp_id", "month"])
          .size()
          .rename("visit_count")
          .reset_index()
)

rx_rows = []
for _, hcp in hcps.iterrows():
    hcp_id_ = hcp["hcp_id"]
    baseline = hcp["baseline_rx"]
    for month in MONTHS:
        vcount_row = visits_per_hcp_month[
            (visits_per_hcp_month["hcp_id"] == hcp_id_) &
            (visits_per_hcp_month["month"] == month)
        ]
        v = int(vcount_row["visit_count"].values[0]) if len(vcount_row) else 0
        noise = rng.normal(0, 4)
        rx_units = baseline + v * LIFT_FACTOR + noise
        rx_rows.append({
            "hcp_id": hcp_id_,
            "month": month.date(),
            "rx_units": max(int(round(rx_units)), 0),
        })

rx_volume = pd.DataFrame(rx_rows)

# ----------------------------------------------------------------------
# 6. SANITY CHECKS
# ----------------------------------------------------------------------
print("=" * 60)
print("SANITY CHECKS")
print("=" * 60)

print("\n--- hcps.describe() ---")
print(hcps[["decile", "baseline_rx"]].describe())

print("\n--- reps per territory ---")
print(reps.groupby("territory_id")["rep_id"].count())

print("\n--- visits.describe() (row count) ---")
print(f"total visits: {len(visits)}")
print(visits.groupby("call_type").size())

print("\n--- rx_volume.describe() ---")
print(rx_volume["rx_units"].describe())

assert (rx_volume["rx_units"] >= 0).all(), "Negative Rx volume found!"
assert hcps["territory_id"].isin(territories["territory_id"]).all(), "Orphaned HCP territory_id!"
assert reps["territory_id"].isin(territories["territory_id"]).all(), "Orphaned rep territory_id!"
assert visits["hcp_id"].isin(hcps["hcp_id"]).all(), "Orphaned visit hcp_id!"
assert visits["rep_id"].isin(reps["rep_id"]).all(), "Orphaned visit rep_id!"
assert rx_volume["hcp_id"].isin(hcps["hcp_id"]).all(), "Orphaned rx_volume hcp_id!"

print("\nAll foreign key checks passed. No negative Rx volumes.")

# quick look at the deliberate imbalance
print("\n--- Deliberate imbalance check: potential per rep ---")
potential = hcps.groupby("territory_id")["decile"].sum().rename("total_decile_potential")
check = territories.set_index("territory_id").join(potential).join(
    reps.groupby("territory_id")["rep_id"].count().rename("n_reps")
)
check["potential_per_rep"] = check["total_decile_potential"] / check["n_reps"]
print(check.sort_values("potential_per_rep", ascending=False)[
    ["num_hcps", "n_reps", "total_decile_potential", "potential_per_rep"]
])

# ----------------------------------------------------------------------
# 7. SAVE CSVs (no index column!)
# ----------------------------------------------------------------------
territories.to_csv(f"{OUT_DIR}/territories.csv", index=False)
reps.to_csv(f"{OUT_DIR}/reps.csv", index=False)
hcps.to_csv(f"{OUT_DIR}/hcps.csv", index=False)
visits.to_csv(f"{OUT_DIR}/visits.csv", index=False)
rx_volume.to_csv(f"{OUT_DIR}/rx_volume.csv", index=False)

print(f"\nSaved 5 CSVs to {OUT_DIR}/")
print(f"Random seed used: {SEED} (reproducible)")
