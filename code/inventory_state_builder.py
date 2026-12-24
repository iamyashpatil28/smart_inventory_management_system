"""
INVENTORY STATE BUILDER

Purpose:
    Convert the X/Y demand-allocation table and supplier profiles into the
    Python dictionaries used by the daily inventory simulation.

Outputs:
    A list of warehouses and a list of products. Each product is assigned to
    exactly one warehouse and starts with empty batch and arrival lists.
"""


def make_warehouses(limits):
    # One warehouse record is created for each unique warehouse ID and capacity.
    capacities = limits.groupby("warehouse_id")["warehouse_cap_kg"].first()
    return [
        {"warehouse_id": warehouse_id, "warehouse_cap_kg": float(capacity)}
        for warehouse_id, capacity in capacities.items()
    ]


def make_products(limits, supply_profiles):
    """Create one product dictionary for every row in the demand-limit table."""
    products = []
    for _, row in limits.iterrows():
        profile = supply_profiles[row["part_id"]]

        # Copy product identity, warehouse assignment and X/Y planning quantities.
        products.append({
            "part_id": row["part_id"],
            "part_name": row["part_name"],
            "warehouse_id": row["warehouse_id"],
            "warehouse_cap_kg": float(row["warehouse_cap_kg"]),
            "X_kg": float(row["X_kg"]),
            "Y_kg": float(row["Y_kg"]),
            "total_limit_kg": float(row["total_limit_kg"]),
            "daily_demand_kg": float(row["X_kg"]) / 7,

            # MOQ, pack size and shelf life come from the supplier profile.
            "moq_kg": profile["moq_kg"],
            "pack_kg": profile["pack_kg"],
            "shelf_life_days": profile["shelf_life_days"],
            "borrowed_supply_data": profile["borrowed"],

            # These lists are filled later by physical inventory and purchase orders.
            "batches": [],
            "arrivals": [],
        })
    return products
