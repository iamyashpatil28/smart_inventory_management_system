import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# 1. Domain Configuration: 3-Stream Epoxy Formulation
streams = [
    {
        "part_id": "EPX-101",
        "part_name": "Bisphenol-A Epoxy Base Resin",
        "pkg_type": "1000kg_IBC",
        "unit_weight_kg": 1000,
        "pkg_range": (2, 7),
        "shelf_life_days": 365,
        "warehouse_cap_kg": 15000,
        "primary_sup": "Hexion Specialty Chemicals",
        "backup_sup": "Olin Specialty Resins",
    },
    {
        "part_id": "HRD-204",
        "part_name": "Polyamide Curing Hardener",
        "pkg_type": "200kg_Drum",
        "unit_weight_kg": 200,
        "pkg_range": (5, 16),
        "shelf_life_days": 270,
        "warehouse_cap_kg": 9000,
        "primary_sup": "Evonik Curing Agents",
        "backup_sup": "Cardolite Bio-Hardeners",
    },
    {
        "part_id": "DIL-309",
        "part_name": "Reactive Epoxy Diluent",
        "pkg_type": "200kg_Drum",
        "unit_weight_kg": 200,
        "pkg_range": (4, 13),
        "shelf_life_days": 180,
        "warehouse_cap_kg": 6000,
        "primary_sup": "Aditya Birla Epoxy",
        "backup_sup": "Kukdo Chemical Co.",
    },
]

# Supplier profiles: Primary (~65-70% On-Time/Early) vs Backup (longer lead + higher delay risk)
supplier_profiles = {
    "Hexion Specialty Chemicals": {"tier": "Primary", "base_lead": 4.0, "p_early": 0.25, "p_ontime": 0.43, "late_scale": 1.2},
    "Olin Specialty Resins":      {"tier": "Backup",  "base_lead": 9.0, "p_early": 0.08, "p_ontime": 0.27, "late_scale": 2.4},
    "Evonik Curing Agents":       {"tier": "Primary", "base_lead": 5.0, "p_early": 0.22, "p_ontime": 0.45, "late_scale": 1.3},
    "Cardolite Bio-Hardeners":    {"tier": "Backup",  "base_lead": 10.0,"p_early": 0.05, "p_ontime": 0.25, "late_scale": 2.8},
    "Aditya Birla Epoxy":         {"tier": "Primary", "base_lead": 3.5, "p_early": 0.28, "p_ontime": 0.42, "late_scale": 1.1},
    "Kukdo Chemical Co.":         {"tier": "Backup",  "base_lead": 8.5, "p_early": 0.07, "p_ontime": 0.28, "late_scale": 2.5},
}

warehouses = ["WH-NORTH", "WH-WEST", "WH-SOUTH"]

# 2. Generate 2025 B2B Order Dates (Shift Sat/Sun triggers to Monday)
raw_dates = pd.date_range(start="2025-01-01", end="2025-12-31", freq="D")
rows = []
shp_counter = 1

for dt in raw_dates:
    dow = dt.dayofweek  # 0=Mon .. 6=Sun
    # Simulate ~2 B2B purchase orders per business day (~730 total/year)
    if dow >= 5:
        continue  # Skip Saturday/Sunday order placement; weekend demand rolls into Monday

    # Monday absorbs slightly more orders from weekend MRP triggers
    n_orders = int(rng.choice([2, 3, 4], p=[0.25, 0.50, 0.25])) if dow == 0 else int(rng.choice([1, 2, 3], p=[0.30, 0.50, 0.20]))

    month = dt.month
    is_peak_month = month in [3, 5, 10, 11]
    is_late_week = int(dow >= 3)  # Thursday (3) or Friday (4) B2B cutoff risk

    for _ in range(n_orders):
        stream = streams[int(rng.integers(0, len(streams)))]
        wh_id = str(rng.choice(warehouses))

        # 80% Primary supplier, 20% Backup supplier
        use_backup = rng.random() < 0.20
        sup_name = stream["backup_sup"] if use_backup else stream["primary_sup"]
        sup_cfg = supplier_profiles[sup_name]

        # Expected lead time (rounded to 0.5 days)
        expected_lead = sup_cfg["base_lead"] + (0.5 if is_peak_month else 0.0)

        # Shift delay probabilities slightly during Thu/Fri or peak months
        late_bump = (0.08 if is_late_week else 0.0) + (0.07 if is_peak_month else 0.0)
        p_early = max(0.05, sup_cfg["p_early"] - late_bump * 0.5)
        p_ontime = max(0.15, sup_cfg["p_ontime"] - late_bump * 0.5)

        roll = rng.random()
        if roll < p_early:
            # Early by 0.5 to 1.5 days
            delay_days = -float(rng.choice([0.5, 1.0, 1.5], p=[0.5, 0.35, 0.15]))
        elif roll < p_early + p_ontime:
            # Exactly on time
            delay_days = 0.0
        else:
            # Delayed: exponential tail rounded to 0.5-day increments
            raw_late = max(0.5, rng.exponential(scale=sup_cfg["late_scale"]))
            delay_days = float(np.round(raw_late * 2) / 2)

        actual_lead = max(1.0, expected_lead + delay_days)
        delay_days = round(actual_lead - expected_lead, 1)

        if delay_days < 0:
            status = "Early"
        elif delay_days == 0:
            status = "On-Time"
        else:
            status = "Delayed"

        # Quantities & Packaging Math
        pkg_count = int(rng.integers(stream["pkg_range"][0], stream["pkg_range"][1] + 1))
        order_qty_kg = pkg_count * stream["unit_weight_kg"]

        # Dates
        mfg_offset = int(rng.integers(5, 31))
        mfg_date = dt - pd.Timedelta(days=mfg_offset)
        expiry_date = mfg_date + pd.Timedelta(days=stream["shelf_life_days"])
        exp_arrival = dt + pd.to_timedelta(expected_lead, unit="D")
        act_arrival = dt + pd.to_timedelta(actual_lead, unit="D")

        rows.append({
            "shipment_id": f"SHP-{shp_counter:05d}",
            "order_date": dt.strftime("%Y-%m-%d"),
            "order_day_of_week": dow,
            "is_late_week_order": is_late_week,
            "warehouse_id": wh_id,
            "part_id": stream["part_id"],
            "part_name": stream["part_name"],
            "supplier_name": sup_name,
            "supplier_tier": sup_cfg["tier"],
            "package_type": stream["pkg_type"],
            "package_count": pkg_count,
            "unit_weight_kg": stream["unit_weight_kg"],
            "order_qty_kg": order_qty_kg,
            "warehouse_cap_kg": stream["warehouse_cap_kg"],
            "manufacturing_date": mfg_date.strftime("%Y-%m-%d"),
            "shelf_life_days": stream["shelf_life_days"],
            "expiry_date": expiry_date.strftime("%Y-%m-%d"),
            "expected_lead_days": expected_lead,
            "actual_lead_days": actual_lead,
            "delay_days": delay_days,
            "arrival_status": status,
            "expected_arrival_date": exp_arrival.strftime("%Y-%m-%d"),
            "actual_arrival_date": act_arrival.strftime("%Y-%m-%d"),
        })
        shp_counter += 1

df = pd.DataFrame(rows)
df.to_csv("epoxy_supply_chain_2025.csv", index=False)

print("=== Arrival Status Breakdown by Supplier Tier ===")
print(pd.crosstab(df["supplier_tier"], df["arrival_status"], normalize="index").round(3))
print("\n=== Order Day Distribution (0=Mon .. 4=Fri) ===")
print(df["order_day_of_week"].value_counts().sort_index())