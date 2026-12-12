import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# 1. Segregated 3-Stream Warehouse & Chemical Catalog
streams = {
    "STREAM_1_RESIN": {
        "warehouse_id": "WH_BULK_RESIN",
        "warehouse_cap_kg": 15000,
        "base_share": 0.65,
        "skus": [
            {"part_id": "EPX_BASE_101", "part_name": "Bisphenol-A Epoxy Base Resin"},
            {"part_id": "EPX_NOV_102",  "part_name": "Epoxy Novolac Resin"},
        ],
    },
    "STREAM_2_HARDENER": {
        "warehouse_id": "WH_HAZMAT_HARD",
        "warehouse_cap_kg": 9000,
        "base_share": 0.25,
        "skus": [
            {"part_id": "HRD_AMN_201",  "part_name": "Polyamide Curing Hardener"},
            {"part_id": "HRD_CYC_202",  "part_name": "Cycloaliphatic Amine Hardener"},
        ],
    },
    "STREAM_3_DILUENT": {
        "warehouse_id": "WH_SOLVENT_DIL",
        "warehouse_cap_kg": 6000,
        "base_share": 0.10,
        "skus": [
            {"part_id": "DIL_RCT_301",  "part_name": "Reactive Epoxy Diluent"},
            {"part_id": "DIL_SLV_302",  "part_name": "Low-Viscosity Glycidyl Ether"},
        ],
    },
}

# Realistic Epoxy Formulation Recipes (Resin : Hardener : Diluent sum to 1.00)
# Weighted so overall plant average stays ~ 65% Resin : 25% Hardener : 10% Diluent
recipes = [
    {
        "name": "STD_POLYAMIDE_COAT",
        "prob": 0.55,
        "ratios": {"STREAM_1_RESIN": 0.65, "STREAM_2_HARDENER": 0.25, "STREAM_3_DILUENT": 0.10},
        "sku_split": {
            "STREAM_1_RESIN":    (0.80, 0.20),  # 80% EPX_BASE_101, 20% EPX_NOV_102
            "STREAM_2_HARDENER": (0.75, 0.25),  # 75% HRD_AMN_201, 25% HRD_CYC_202
            "STREAM_3_DILUENT":  (0.70, 0.30),  # 70% DIL_RCT_301, 30% DIL_SLV_302
        },
    },
    {
        "name": "LOW_VISC_INJECTION",
        "prob": 0.25,
        "ratios": {"STREAM_1_RESIN": 0.60, "STREAM_2_HARDENER": 0.26, "STREAM_3_DILUENT": 0.14},
        "sku_split": {
            "STREAM_1_RESIN":    (0.85, 0.15),
            "STREAM_2_HARDENER": (0.35, 0.65),  # Cycloaliphatic amine favored for fast/low-visc cure
            "STREAM_3_DILUENT":  (0.30, 0.70),  # Low-viscosity glycidyl ether favored
        },
    },
    {
        "name": "HIGH_TEMP_NOVOLAC",
        "prob": 0.20,
        "ratios": {"STREAM_1_RESIN": 0.70, "STREAM_2_HARDENER": 0.24, "STREAM_3_DILUENT": 0.06},
        "sku_split": {
            "STREAM_1_RESIN":    (0.30, 0.70),  # Epoxy Novolac Resin favored
            "STREAM_2_HARDENER": (0.40, 0.60),
            "STREAM_3_DILUENT":  (0.75, 0.25),
        },
    },
]

# 2. Calendar & Seasonality (2025-01-01 to 2026-12-31)
dates = pd.date_range("2025-01-01", "2026-12-31", freq="D")
n_days = len(dates)

# Base factory mixing output: ~1,800 kg/day on regular weekdays
base_factory_output_kg = 1800.0

month_mult = np.array([
    {
        1: 0.85, 2: 0.98, 3: 1.30, 4: 1.08,
        5: 1.22, 6: 1.20, 7: 0.78, 8: 0.80,
        9: 1.05, 10: 1.35, 11: 1.30, 12: 0.85,
    }[d.month]
    for d in dates
])

# Weekend plant slowdown (Sat = 0.60x, Sun = 0.20x maintenance-only)
dow = dates.dayofweek.to_numpy()
dow_mult = np.where(dow == 6, 0.20, np.where(dow == 5, 0.60, 1.0))

# 3. Inject Rush-Batch Demand Spikes (1 to 3 day bursts, ~6.5% trigger rate on weekdays)
spike_mult = np.ones(n_days, dtype=float)
spike_reason = np.array(["NORMAL"] * n_days, dtype=object)

i = 0
while i < n_days:
    if dow[i] < 5 and rng.random() < 0.065:
        burst_len = int(rng.integers(1, 4))  # 1 to 3 consecutive days
        burst_factor = float(rng.uniform(1.60, 2.40))
        end_idx = min(n_days, i + burst_len)
        spike_mult[i:end_idx] = burst_factor
        spike_reason[i:end_idx] = "RUSH_BATCH_SURGE"
        i = end_idx + int(rng.integers(4, 9))  # Cooldown gap
    else:
        i += 1

# 4. Generate Coupled Daily Chemical Consumption
rows = []
recipe_probs = [r["prob"] for r in recipes]

for idx, dt in enumerate(dates):
    expected_batch_kg = base_factory_output_kg * month_mult[idx] * dow_mult[idx]
    batch_noise = rng.normal(0.0, expected_batch_kg * 0.08)
    actual_batch_kg = max(0.0, expected_batch_kg * spike_mult[idx] + batch_noise)

    # Pick dominant formulation recipe for the day's production run
    rec = recipes[int(rng.choice(len(recipes), p=recipe_probs))]

    for stream_id, s_cfg in streams.items():
        stream_ratio = rec["ratios"][stream_id]
        sku_weights = rec["sku_split"][stream_id]

        # Expected baseline vs actual coupled consumption for this stream
        stream_expected_kg = expected_batch_kg * s_cfg["base_share"]
        # Small +/- 3% batching/scrap variance per chemical line
        line_variance = float(rng.uniform(0.97, 1.03))
        stream_actual_kg = actual_batch_kg * stream_ratio * line_variance

        for sku_idx, sku in enumerate(s_cfg["skus"]):
            # Baseline share per SKU
            avg_sku_share = sum(r["prob"] * r["sku_split"][stream_id][sku_idx] for r in recipes)
            sku_expected_kg = round(stream_expected_kg * avg_sku_share, 1)
            sku_demand_kg = round(max(0.0, stream_actual_kg * sku_weights[sku_idx]), 1)

            ratio_vs_base = round(sku_demand_kg / max(sku_expected_kg, 1.0), 2)
            is_spike = int((spike_mult[idx] > 1.3) or (ratio_vs_base >= 1.45 and sku_demand_kg > 50))

            rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "month": dt.month,
                "day_of_week": int(dow[idx]),
                "active_recipe": rec["name"],
                "stream_id": stream_id,
                "warehouse_id": s_cfg["warehouse_id"],
                "warehouse_cap_kg": s_cfg["warehouse_cap_kg"],
                "part_id": sku["part_id"],
                "part_name": sku["part_name"],
                "formulation_ratio": stream_ratio,
                "expected_baseline_kg": sku_expected_kg,
                "demand_kg": sku_demand_kg,
                "spike_multiplier": round(float(spike_mult[idx]), 2),
                "demand_ratio_to_baseline": ratio_vs_base,
                "is_spike": is_spike,
                "spike_event_type": spike_reason[idx] if is_spike else "NORMAL",
            })

daily_df = pd.DataFrame(rows)
daily_df.to_csv("daily_chemical_demand_spikes.csv", index=False)

# 5. Roll Up to Weekly Chemical Demand & Spike Dataset (Weeks starting Monday)
daily_df["week_start"] = pd.to_datetime(daily_df["date"]).dt.to_period("W-SUN").dt.start_time
weekly_df = (
    daily_df.groupby(
        ["week_start", "stream_id", "warehouse_id", "warehouse_cap_kg", "part_id", "part_name"],
        as_index=False,
    )
    .agg(
        weekly_baseline_kg=("expected_baseline_kg", "sum"),
        weekly_demand_kg=("demand_kg", "sum"),
        spike_days_in_week=("is_spike", "sum"),
        max_daily_spike_mult=("spike_multiplier", "max"),
    )
)
weekly_df["weekly_ratio_to_baseline"] = (
    weekly_df["weekly_demand_kg"] / weekly_df["weekly_baseline_kg"].replace(0, np.nan)
).round(2)
weekly_df["is_weekly_spike"] = (weekly_df["weekly_ratio_to_baseline"] >= 1.25).astype(int)
weekly_df["week_start"] = weekly_df["week_start"].dt.strftime("%Y-%m-%d")
weekly_df.to_csv("weekly_chemical_demand_spikes.csv", index=False)

# 6. Verification Summary
print("=== Stream Consumption Mass Share Check (Target ~ 65% : 25% : 10%) ===")
stream_totals = daily_df.groupby("stream_id")["demand_kg"].sum()
print((stream_totals / stream_totals.sum() * 100).round(1).astype(str) + "%")

print(f"\nSaved {len(daily_df)} daily rows -> daily_chemical_demand_spikes.csv (Daily spike rate: {daily_df['is_spike'].mean():.1%})")
print(f"Saved {len(weekly_df)} weekly rows -> weekly_chemical_demand_spikes.csv (Weekly spike rate: {weekly_df['is_weekly_spike'].mean():.1%})")