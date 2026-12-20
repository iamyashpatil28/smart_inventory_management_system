"""
Shared helpers + the NAMES used everywhere in the project.

warehouse = {"warehouse_id": str, "warehouse_cap_kg": float}
product   = {"part_id", "part_name", "warehouse_id",
             "X_kg", "Y_kg", "total_limit_kg",
             "daily_demand_kg", "moq_kg", "pack_kg", "shelf_life_days",
             "batches":  [{"batch_id", "qty_kg", "expiry"}],
             "arrivals": [{"qty_kg", "arrival_date"}]}     # arrival_date = PREDICTED date
forecast  = {"daily_demand_kg", "demand_std_kg", "lead_time_days",
             "lead_time_std_days", "spike_expected"}       # one per part_id
A product lives in exactly ONE warehouse (warehouse_id).
"""


def on_hand_kg(product):
    return sum(b["qty_kg"] for b in product["batches"])


def incoming_kg(product):
    return sum(a["qty_kg"] for a in product["arrivals"])


def products_in(warehouse, products):
    return [p for p in products if p["warehouse_id"] == warehouse["warehouse_id"]]


def free_space_kg(warehouse, products):
    """Capacity is SHARED by all products stored in that warehouse."""
    used = sum(on_hand_kg(p) + incoming_kg(p) for p in products_in(warehouse, products))
    return warehouse["warehouse_cap_kg"] - used


def days_to_expiry(product, today):
    live = [b["expiry"] for b in product["batches"] if b["qty_kg"] > 0 and b["expiry"] >= today]
    return (min(live) - today).days if live else 999


def headroom_kg(warehouse, products):
    """Warehouse space NOT promised to any product's X + Y allocation.
    A product already above its allocation counts at its real stock level."""
    promised_kg = sum(max(p["total_limit_kg"], on_hand_kg(p) + incoming_kg(p))
                      for p in products_in(warehouse, products))
    return max(warehouse["warehouse_cap_kg"] - promised_kg, 0)
    
