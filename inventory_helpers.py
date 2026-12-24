"""
SHARED INVENTORY HELPERS

Purpose:
    Keep common quantity and warehouse-space calculations in one place.
    Other modules import these functions instead of rewriting the same logic.

Data shape:
    A product has one warehouse_id, a list of on-hand batches and a list
    of open inbound arrivals. Warehouse capacity is shared by all products
    assigned to that warehouse.
"""


def on_hand_kg(product):
    # Physical usable stock is the sum of quantities in the product's batches.
    return sum(batch["qty_kg"] for batch in product["batches"])


def incoming_kg(product):
    # In-transit purchase orders are counted separately from physical stock.
    return sum(arrival["qty_kg"] for arrival in product["arrivals"])


def products_in(warehouse, products):
    # Return only products assigned to this specific warehouse.
    return [
        product for product in products
        if product["warehouse_id"] == warehouse["warehouse_id"]
    ]


def free_space_kg(warehouse, products):
    # Capacity is shared: count both physical stock and all open inbound stock.
    used_kg = sum(
        on_hand_kg(product) + incoming_kg(product)
        for product in products_in(warehouse, products)
    )
    return warehouse["warehouse_cap_kg"] - used_kg


def days_to_expiry(product, today):
    # Ignore empty and already-expired batches when finding the next live expiry.
    live_expiries = [
        batch["expiry"]
        for batch in product["batches"]
        if batch["qty_kg"] > 0 and batch["expiry"] >= today
    ]
    return (min(live_expiries) - today).days if live_expiries else 999


def headroom_kg(warehouse, products):
    # Reserve planned X + Y allocation for each product. If current stock is
    # already above that product's allocation, reserve its actual stock instead.
    promised_kg = sum(
        max(
            product["total_limit_kg"],
            on_hand_kg(product) + incoming_kg(product),
        )
        for product in products_in(warehouse, products)
    )

    # Unallocated headroom cannot be negative.
    return max(warehouse["warehouse_cap_kg"] - promised_kg, 0)
