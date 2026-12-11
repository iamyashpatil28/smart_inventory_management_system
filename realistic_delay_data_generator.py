import numpy as np
import pandas as pd

# 1. Reproducible seed & dataset size
rng = np.random.default_rng(42)
n_rows = 2000

# 2. Strict 1-to-1 mapping: Each chemical stream has its own dedicated warehouse
#    (segregated by fire-code & chemical-compatibility rules) + primary/backup suppliers
streams = [
    {
        "stream_id": "STREAM_1_RESIN",
        "warehouse_id": "WH_BULK_RESIN",      # Bulk tanks / temperature-controlled resin storage
        "warehouse_cap_kg": 15000,
        "suppliers": {
            "SUP_RESIN_PRI": {"base_lead": 4, "delay_prob": 0.18, "late_scale": 1.6, "early_prob": 0.22, "weight": 0.70},
            "SUP_RESIN_BCK": {"base_lead": 6, "delay_prob": 0.34, "late_scale": 2.7, "early_prob": 0.10, "weight": 0.30},
        },
        "materials": [
            {"part_id": "EPX_BASE_101", "part_name": "Bisphenol-A Epoxy Base Resin", "shelf_life_days": 365, "qty_range": (300, 1200)},
            {"part_id": "EPX_NOV_102",  "part_name": "Epoxy Novolac Resin",          "shelf_life_days": 270, "qty_range": (200, 900)},
        ],
    },
    {
        "stream_id": "STREAM_2_HARDENER",
        "warehouse_id": "WH_HAZMAT_HARD",     # Dedicated ventilated hazmat room for amine hardeners
        "warehouse_cap_kg": 9000,
        "suppliers": {
            "SUP_HARD_PRI":  {"base_lead": 5, "delay_prob": 0.22, "late_scale": 2.0, "early_prob": 0.18, "weight": 0.70},
            "SUP_HARD_BCK":  {"base_lead": 7, "delay_prob": 0.38, "late_scale": 3.1, "early_prob": 0.08, "weight": 0.30},
        },
        "materials": [
            {"part_id": "HRD_AMN_201",  "part_name": "Polyamide Curing Hardener",    "shelf_life_days": 180, "qty_range": (150, 650)},
            {"part_id": "HRD_CYC_202",  "part_name": "Cycloaliphatic Amine Hardener", "shelf_life_days": 240, "qty_range": (150, 550)},
        ],
    },
    {
        "stream_id": "STREAM_3_DILUENT",
        "warehouse_id": "WH_SOLVENT_DIL",     # Flame-proof drum storage for reactive diluents/solvents
        "warehouse_cap_kg": 6000,
        "suppliers": {
            "SUP_DIL_PRI":   {"base_lead": 3, "delay_prob": 0.14, "late_scale": 1.3, "early_prob": 0.26, "weight": 0.75},
            "SUP_DIL_BCK":   {"base_lead": 5, "delay_prob": 0.26, "late_scale": 2.2, "early_prob": 0.14, "weight": 0.25},
        },
        "materials": [
            {"part_id": "DIL_RCT_301",  "part_name": "Reactive Epoxy Diluent",       "shelf_life_days": 300, "qty_range": (80, 350)},
            {"part_id": "DIL_SLV_302",  "part_name": "Low-Viscosity Glycidyl Ether", "shelf_life_days": 270, "qty_range": (60, 300)},
        ],
    },
]

# 3. Seasonal & weekday order-date distribution (2025-01-01 to 2026-12-31)
all_dates = pd.date_range(start="2025-01-01", end="2026-12-31", freq="D")

month_weights = {
    1: 0.85, 2: 1.00, 3: 1.35, 4: 1.10,
    5: 1.25, 6: 1.25, 7: 0.75, 8: 0.75,
    9: 1.05, 10: 1.40, 11: 1.35, 12: 0.85,
}
date_weights = np.array([
    month_weights[d.month] * (0.25 if d.day_of_week == 6 else (0.65 if d.day_of_week == 5 else 1.0))
    for d in all_dates
])
date_weights /= date_weights.sum()

order_dates = pd.DatetimeIndex(rng.choice(all_dates, size=n_rows, p=date_weights)).sort_values()

# 4. Simulate shipments strictly within each stream's dedicated warehouse
rows = []
for i, od in enumerate(order_dates):
    stream = streams[int(rng.integers(0, len(streams)))]
    wh_id = stream["warehouse_id"]

    # Pick primary (70-75%) or backup (25-30%) supplier for that specific warehouse
    sup_ids = list(stream["suppliers"].keys())
    sup_probs = [stream["suppliers"][s]["weight"] for s in sup_ids]
    sup_id = str(rng.choice(sup_ids, p=sup_probs))
    sup = stream["suppliers"][sup_id]

    mat = stream["materials"][int(rng.integers(0, len(stream["materials"])))]

    month = od.month
    dow = od.day_of_week

    order_qty = int(rng.integers(mat["qty_range"][0], mat["qty_range"][1] + 1))
    bulk_extra = 1 if order_qty > 0.8 * mat["qty_range"][1] else 0
    expected_lead_days = sup["base_lead"] + bulk_extra
    expected_arrival_date = od + pd.Timedelta(days=expected_lead_days)

    # Seasonal & weekday arrival dynamics
    is_fri_wknd = dow >= 4
    is_peak_rush = month in [3, 5, 6, 10, 11]
    is_monsoon_transit = month in [7, 8]
    is_quiet_period = month in [1, 12]

    p_late = sup["delay_prob"]
    p_early = sup["early_prob"]

    if is_fri_wknd:
        p_late += 0.12
        p_early = max(0.02, p_early - 0.08)
    if is_peak_rush:
        p_late += 0.10
        p_early = max(0.02, p_early - 0.05)
    if is_monsoon_transit:
        p_late += 0.06
    if is_quiet_period and not is_fri_wknd:
        p_early += 0.08

    p_late = min(0.80, p_late)
    p_early = min(0.95 - p_late, p_early)

    roll = float(rng.random())
    if roll < p_early:
        max_early = min(3, expected_lead_days - 1)
        delay_days = -int(rng.integers(1, max(2, max_early + 1)))
    elif roll < p_early + p_late:
        extra_scale = sup["late_scale"] * (1.25 if (is_peak_rush or is_monsoon_transit) else 1.0)
        delay_days = max(1, int(np.ceil(rng.exponential(scale=extra_scale))))
    else:
        delay_days = 0

    actual_lead_days = max(1, expected_lead_days + delay_days)
    delay_days = actual_lead_days - expected_lead_days
    actual_arrival_date = od + pd.Timedelta(days=actual_lead_days)

    mfg_date = od - pd.Timedelta(days=int(rng.integers(5, 41)))
    expiry_date = mfg_date + pd.Timedelta(days=mat["shelf_life_days"])

    arrival_status = (
        "Early" if delay_days < 0 else ("Delayed" if delay_days > 0 else "On-Time")
    )

    rows.append({
        "shipment_id": f"SHP-{i+1:05d}",
        "stream_id": stream["stream_id"],
        "warehouse_id": wh_id,
        "warehouse_cap_kg": stream["warehouse_cap_kg"],
        "supplier_id": sup_id,
        "part_id": mat["part_id"],
        "part_name": mat["part_name"],
        "order_qty_kg": order_qty,
        "order_date": od.strftime("%Y-%m-%d"),
        "expected_arrival_date": expected_arrival_date.strftime("%Y-%m-%d"),
        "actual_arrival_date": actual_arrival_date.strftime("%Y-%m-%d"),
        "expected_lead_days": expected_lead_days,
        "actual_lead_days": actual_lead_days,
        "delay_days": delay_days,
        "arrival_status": arrival_status,
        "order_month": month,
        "order_day_of_week": dow,
        "is_late_week_order": int(is_fri_wknd),
        "manufacturing_date": mfg_date.strftime("%Y-%m-%d"),
        "expiry_date": expiry_date.strftime("%Y-%m-%d"),
        "shelf_life_days": mat["shelf_life_days"],
    })

df = pd.DataFrame(rows)
df.to_csv("epoxy_resin_orders.csv", index=False)

print("Warehouse -> Stream -> Supplier Mapping Check:")
print(df.groupby(["warehouse_id", "stream_id", "supplier_id"])["delay_days"].agg(["count", "mean"]).round(2))