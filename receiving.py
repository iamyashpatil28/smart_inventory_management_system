"""
RECEIVING — RECORDING PHYSICAL ARRIVALS

Purpose:
    Move an inbound purchase order into on-hand FEFO batches only after the
    physical delivery has actually been recorded.

Important:
    A forecast date (expected, P10 or P90) is not proof that the goods arrived.
    New-style orders stay in transit until actual_arrival_date is supplied.
"""
from datetime import date, datetime


def _as_date(value, field_name):
    # Accept Python dates, datetimes and ISO date strings.
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a date or ISO YYYY-MM-DD string."
        ) from exc


def receive_due_arrivals(product, today):
    """Validate due actual receipts, then move them from arrivals into batches."""
    today = _as_date(today, "today")
    pending = []
    prepared_batches = []
    received = []
    existing_ids = {batch["batch_id"] for batch in product["batches"]}

    # Validate every arrival first. Do not partially change inventory if one
    # due shipment has invalid quantity, missing expiry or a duplicate batch ID.
    for index, arrival in enumerate(product["arrivals"], start=1):
        if "actual_arrival_date" in arrival:
            actual_value = arrival["actual_arrival_date"]

            # New-style orders cannot be received using predicted dates.
            if actual_value is None:
                pending.append(arrival)
                continue
            receipt_date = _as_date(actual_value, "actual_arrival_date")
        else:
            # Backwards-compatible path for older demo/test records.
            receipt_date = _as_date(arrival["arrival_date"], "arrival_date")

        if receipt_date > today:
            pending.append(arrival)
            continue

        qty_kg = float(arrival["qty_kg"])
        if qty_kg <= 0:
            raise ValueError(
                f"{product['part_id']} has a non-positive inbound quantity: {qty_kg}."
            )
        if arrival.get("expiry") is None:
            raise ValueError(
                f"{product['part_id']} arrival on {receipt_date} has no batch expiry. "
                "Add the supplier-confirmed expiry before receiving it."
            )

        batch_id = arrival.get("batch_id") or (
            f"{product['part_id']}-ARR-{receipt_date:%Y%m%d}-{index:03d}"
        )
        if batch_id in existing_ids:
            raise ValueError(
                f"Duplicate batch_id {batch_id!r} while receiving {product['part_id']}."
            )

        expiry = _as_date(arrival["expiry"], "expiry")
        expiry_estimated = bool(arrival.get("expiry_estimated", False))
        prepared_batches.append({
            "batch_id": batch_id,
            "qty_kg": qty_kg,
            "expiry": expiry,
            "expiry_estimated": expiry_estimated,
        })
        existing_ids.add(batch_id)
        received.append({
            "batch_id": batch_id,
            "qty_kg": qty_kg,
            "expiry_estimated": expiry_estimated,
            "actual_arrival_date": receipt_date,
        })

    # Commit the receipt only after every due arrival passed validation.
    product["batches"].extend(prepared_batches)
    product["arrivals"] = pending
    return received


def record_actual_arrival(product, batch_id, actual_arrival_date):
    """Record the real arrival event for one open purchase order."""
    actual_date = _as_date(actual_arrival_date, "actual_arrival_date")
    matches = [
        arrival for arrival in product["arrivals"]
        if arrival.get("batch_id") == batch_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one open arrival with batch_id {batch_id!r}; "
            f"found {len(matches)}."
        )

    arrival = matches[0]
    if arrival.get("actual_arrival_date") is not None:
        raise ValueError(
            f"Actual arrival date is already recorded for {batch_id!r}."
        )

    # Recording the physical event changes status, but receiving still happens
    # in receive_due_arrivals after the batch expiry has been validated.
    arrival["actual_arrival_date"] = actual_date
    arrival["receipt_status"] = "physically_arrived"
    return arrival
