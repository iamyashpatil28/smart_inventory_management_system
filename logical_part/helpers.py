"""Shared helpers. A product lives in exactly ONE warehouse (product["warehouse"])."""
from datetime import timedelta


def on_hand(p):
    return sum(b["qty"] for b in p["batches"])


def incoming(p):
    return sum(a["qty"] for a in p["arrivals"])


def products_in(warehouse, products):
    return [p for p in products if p["warehouse"] == warehouse["name"]]


def free_space(warehouse, products):
    """Capacity is SHARED by all products stored in that warehouse."""
    used = sum(on_hand(p) + incoming(p) for p in products_in(warehouse, products))
    return warehouse["capacity"] - used


def days_to_expiry(p, today):
    live = [b["expiry"] for b in p["batches"] if b["qty"] > 0 and b["expiry"] >= today]
    return (min(live) - today).days if live else 999
