"""
BLOCK 3 — FACTORY ISSUE

Purpose:
    The factory requests material from the ONE warehouse assigned to that
    product. Warehouses do not combine their stock to fulfil one product's
    request.

This block checks available on-hand quantity. FEFO batch selection happens
in expiry_management.py (Block 4).
"""
from .inventory_helpers import on_hand_kg


def factory_request(need_kg, product):
    # The product's batches belong to its assigned warehouse only.
    available_kg = on_hand_kg(product)

    # Never issue more material than the warehouse physically has.
    given_kg = min(available_kg, need_kg)

    # Return both the amount issued and the quantity the factory still needs.
    return given_kg, need_kg - given_kg
