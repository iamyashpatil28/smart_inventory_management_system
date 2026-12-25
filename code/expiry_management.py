"""
BLOCK 4 — EXPIRY MANAGEMENT AND FEFO

Purpose:
    Write off already-expired batches and issue usable stock in FEFO order.

FEFO means First Expired, First Out. The batch with the nearest expiry date
is used before batches that expire later.
"""
from datetime import timedelta


def write_off_expired(batches, today):
    # Find expired batches and set their usable quantity to zero.
    written_off = []
    for batch in batches:
        if batch["expiry"] < today and batch["qty_kg"] > 0:
            written_off.append((batch["batch_id"], batch["qty_kg"]))
            batch["qty_kg"] = 0
    return written_off


def fefo_issue(batches, qty_kg, today):
    # Expired material must not be issued to production.
    write_off_expired(batches, today)

    picks = []
    remaining_kg = qty_kg

    # Sorting by expiry date implements First Expired, First Out.
    for batch in sorted(batches, key=lambda item: item["expiry"]):
        if remaining_kg <= 0:
            break

        # Take only what this batch can provide, then reduce its balance.
        take_kg = min(batch["qty_kg"], remaining_kg)
        if take_kg > 0:
            batch["qty_kg"] -= take_kg
            remaining_kg -= take_kg
            picks.append((batch["batch_id"], take_kg))

    # The second value reports any factory quantity that could not be fulfilled.
    return picks, remaining_kg


def at_risk(batches, today, within_days=5):
    # Report non-empty batches that expire soon.
    return [
        batch["batch_id"]
        for batch in batches
        if batch["qty_kg"] > 0
        and today <= batch["expiry"] <= today + timedelta(days=within_days)
    ]
