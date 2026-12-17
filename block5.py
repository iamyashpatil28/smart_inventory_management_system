from datetime import timedelta
from helpers import products_in, on_hand


def space_check(warehouse, products, today, horizon=14):
    """Walk forward day by day for ONE warehouse, counting ALL its products.
    Arrivals use the PREDICTED date (can be early).
    Returns [(date, units over capacity)]."""
    items = products_in(warehouse, products)
    stock = sum(on_hand(p) for p in items)
    daily_pull = sum(p["daily_demand"] for p in items)
    warnings = []
    for i in range(horizon + 1):
        day = today + timedelta(days=i)
        stock += sum(a["qty"] for p in items for a in p["arrivals"] if a["day"] == day)
        if stock > warehouse["capacity"]:
            warnings.append((day, stock - warehouse["capacity"]))
        stock = max(stock - daily_pull, 0)
    return warnings