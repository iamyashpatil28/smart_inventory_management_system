"""Builds the warehouses / products lists from the X/Y limits table + supply profiles."""


def make_warehouses(limits):
    caps = limits.groupby("warehouse_id")["warehouse_cap_kg"].first()
    return [{"warehouse_id": w, "warehouse_cap_kg": float(c)} for w, c in caps.items()]


def make_products(limits, supply_profiles):
    """moq_kg, pack_kg and shelf_life_days now come from the delay data (supply_profile.py).
    Parts marked borrowed=True use their material family's values until real data exists."""
    products = []
    for _, row in limits.iterrows():
        prof = supply_profiles[row["part_id"]]
        products.append({
            "part_id": row["part_id"],
            "part_name": row["part_name"],
            "warehouse_id": row["warehouse_id"],
            "warehouse_cap_kg": float(row["warehouse_cap_kg"]),
            "X_kg": float(row["X_kg"]),
            "Y_kg": float(row["Y_kg"]),
            "total_limit_kg": float(row["total_limit_kg"]),
            "daily_demand_kg": float(row["X_kg"]) / 7,
            "moq_kg": prof["moq_kg"],
            "pack_kg": prof["pack_kg"],
            "shelf_life_days": prof["shelf_life_days"],
            "borrowed_supply_data": prof["borrowed"],
            "batches": [],
            "arrivals": [],
        })
    return products
