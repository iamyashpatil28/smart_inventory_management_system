"""Stage 5 — Daily Loop.

Implements:
  - confirm_arrival(...): record a physical arrival event (and confirmed batch expiry)
    for one open purchase order.
  - run_day(...): execute the daily sequence in order:
      receive -> expire -> reuse / issue via FEFO -> reorder_point -> order_quantity -> space_check

Keeps all state in memory, prevents duplicate batch IDs, and NEVER treats predicted
ETA dates as proof of physical receipt. Zero import-time I/O.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR / "code"
_REPO_CODE_PKG = "_sim_repo_code"


def _load_repo_code_module(module_name: str):
    if _REPO_CODE_PKG not in sys.modules:
        pkg = types.ModuleType(_REPO_CODE_PKG)
        pkg.__path__ = [str(CODE_DIR)]
        pkg.__package__ = _REPO_CODE_PKG
        sys.modules[_REPO_CODE_PKG] = pkg

    full_name = f"{_REPO_CODE_PKG}.{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]

    mod_path = CODE_DIR / f"{module_name}.py"
    if not mod_path.exists():
        raise ImportError(f"Expected repo module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(full_name, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _as_date(value: date | datetime | str, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a date or ISO YYYY-MM-DD string, got {value!r}."
        ) from exc


def _find_product(state: dict[str, Any], part_id: str) -> dict[str, Any]:
    for product in state["products"]:
        if product["part_id"] == part_id:
            return product
    raise KeyError(f"Unknown part_id in state: {part_id!r}")


def _find_warehouse(state: dict[str, Any], warehouse_id: str) -> dict[str, Any]:
    for wh in state["warehouses"]:
        if wh["warehouse_id"] == warehouse_id:
            return wh
    raise KeyError(f"Unknown warehouse_id in state: {warehouse_id!r}")


def _collect_all_known_batch_ids(state: dict[str, Any]) -> set[str]:
    ids = set(state.setdefault("seen_batch_ids", set()))
    for product in state["products"]:
        for batch in product["batches"]:
            ids.add(batch["batch_id"])
        for arrival in product["arrivals"]:
            bid = arrival.get("batch_id")
            if bid:
                ids.add(bid)
    return ids


def _allocate_batch_id(state: dict[str, Any], part_id: str, today: date) -> str:
    used = _collect_all_known_batch_ids(state)
    seq = int(state.get("po_counter", 0))
    while True:
        seq += 1
        candidate = f"{part_id}-PO-{today:%Y%m%d}-{seq:04d}"
        if candidate not in used:
            state["po_counter"] = seq
            state["seen_batch_ids"].add(candidate)
            return candidate


def confirm_arrival(
    state: dict[str, Any],
    part_id: str,
    batch_id: str,
    actual_arrival_date: date | datetime | str,
    *,
    expiry: date | datetime | str | None = None,
    expiry_estimated: bool = False,
) -> dict[str, Any]:
    """Record a physical delivery event for an open PO (never auto-receives predicted ETAs)."""
    receiving_mod = _load_repo_code_module("receiving")
    product = _find_product(state, part_id)

    if any(b["batch_id"] == batch_id for b in product["batches"]):
        raise ValueError(
            f"batch_id {batch_id!r} has already been received into stock for {part_id!r}."
        )

    expiry_date = _as_date(expiry, "expiry") if expiry is not None else None
    arrival = receiving_mod.record_actual_arrival(product, batch_id, actual_arrival_date)

    if expiry_date is not None:
        arrival["expiry"] = expiry_date
        arrival["expiry_estimated"] = bool(expiry_estimated)

    state.setdefault("audit_log", []).append({
        "event": "confirm_arrival",
        "part_id": part_id,
        "batch_id": batch_id,
        "actual_arrival_date": arrival["actual_arrival_date"].isoformat(),
        "expiry": arrival["expiry"].isoformat() if arrival.get("expiry") else None,
        "expiry_estimated": bool(arrival.get("expiry_estimated", False)),
    })
    return arrival


def load_run_ledger(ledger_path: Path | str) -> dict[str, Any]:
    """Load the JSON duplicate-day / run-key ledger (empty structure if absent)."""
    path = Path(ledger_path)
    if not path.exists():
        return {"completed_dates": [], "completed_run_keys": [], "runs": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid run ledger format: {path}")
    return {
        "completed_dates": list(payload.get("completed_dates", [])),
        "completed_run_keys": list(payload.get("completed_run_keys", [])),
        "runs": list(payload.get("runs", [])),
    }


def check_run_ledger(
    ledger_path: Path | str,
    run_date: date | datetime | str,
    *,
    run_key: str | None = None,
    allow_duplicate_day: bool = False,
) -> dict[str, Any]:
    """Validate that run_date / run_key has not already executed in the JSON ledger."""
    date_str = _as_date(run_date, "run_date").isoformat()
    ledger = load_run_ledger(ledger_path)
    if not allow_duplicate_day and date_str in ledger["completed_dates"]:
        raise ValueError(
            f"Duplicate day run blocked by ledger {ledger_path}: "
            f"{date_str} was already executed."
        )
    if run_key is not None and run_key in ledger["completed_run_keys"]:
        raise ValueError(
            f"Duplicate run_key blocked by ledger {ledger_path}: "
            f"{run_key!r} was already executed."
        )
    return ledger


def record_run_in_ledger(
    ledger_path: Path | str,
    run_date: date | datetime | str,
    *,
    run_key: str | None = None,
    allow_duplicate_day: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a completed run atomically in the JSON ledger (rejecting duplicates)."""
    date_str = _as_date(run_date, "run_date").isoformat()
    ledger = check_run_ledger(
        ledger_path,
        date_str,
        run_key=run_key,
        allow_duplicate_day=allow_duplicate_day,
    )
    if date_str not in ledger["completed_dates"]:
        ledger["completed_dates"].append(date_str)
    if run_key is not None and run_key not in ledger["completed_run_keys"]:
        ledger["completed_run_keys"].append(run_key)
    entry: dict[str, Any] = {"date": date_str, "run_key": run_key}
    if metadata:
        entry.update(metadata)
    ledger["runs"].append(entry)

    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(ledger, indent=2, default=str), encoding="utf-8")
    tmp_path.replace(path)
    return ledger


def run_day(
    state: dict[str, Any],
    today: date | datetime | str,
    forecasts: dict[str, dict[str, Any]],
    *,
    demand_by_part: dict[str, float] | None = None,
    leftovers_by_part: dict[str, list[tuple[float, int]]] | None = None,
    z: float = 1.65,
    review_days: int = 1,
    at_risk_days: int = 5,
    auto_place_orders: bool = True,
    enable_reuse: bool = True,
    order_qty_overrides: dict[str, float] | None = None,
    run_key: str | None = None,
    allow_duplicate_day: bool = False,
) -> dict[str, Any]:
    """Execute one daily simulation step in memory.

    Sequence per product:
      1. receive       (receiving.receive_due_arrivals — only actual_arrival_date <= today)
      2. expire        (expiry_management.write_off_expired + at_risk check)
      3. reuse / issue (reusable_material.use_reuse -> factory_issue.factory_request -> fefo_issue)
      4. reorder_point (reorder_point.reorder_point)
      5. order_quantity + shared warehouse space_check (order_quantity.order_quantity)
    """
    today_d = _as_date(today, "today")
    date_str = today_d.isoformat()

    # Duplicate-day / run-key guard checked BEFORE mutating any state.
    completed_dates = state.setdefault("completed_dates", set())
    completed_run_keys = state.setdefault("completed_run_keys", set())
    if not allow_duplicate_day and date_str in completed_dates:
        raise ValueError(
            f"Duplicate day run blocked: {date_str} has already been executed in state."
        )
    if run_key is not None and run_key in completed_run_keys:
        raise ValueError(
            f"Duplicate run_key blocked: {run_key!r} has already been executed in state."
        )
    if order_qty_overrides is not None:
        for ov_pid, ov_qty in order_qty_overrides.items():
            fqty = float(ov_qty)
            if not math.isfinite(fqty) or fqty < 0.0:
                raise ValueError(
                    f"order_qty_overrides[{ov_pid!r}] must be finite and >= 0, got {ov_qty!r}."
                )

    receiving_mod = _load_repo_code_module("receiving")
    expiry_mod = _load_repo_code_module("expiry_management")
    reuse_mod = _load_repo_code_module("reusable_material")
    helpers_mod = _load_repo_code_module("inventory_helpers")
    issue_mod = _load_repo_code_module("factory_issue")
    rop_mod = _load_repo_code_module("reorder_point")
    oq_mod = _load_repo_code_module("order_quantity")

    products = state["products"]
    warehouses = state["warehouses"]
    bins_map = state.setdefault("bins", {})
    seen_ids = state.setdefault("seen_batch_ids", set())

    product_reports: list[dict[str, Any]] = []
    for product in products:
        pid = product["part_id"]
        if pid not in forecasts:
            raise KeyError(f"Forecast missing for part_id {pid!r}.")
        fc = forecasts[pid]
        wh = _find_warehouse(state, product["warehouse_id"])
        bins = bins_map.setdefault(pid, reuse_mod.new_bins())

        # 1. RECEIVE — strictly actual_arrival_date <= today (never predicted ETA!)
        received = receiving_mod.receive_due_arrivals(product, today_d)
        for rec in received:
            seen_ids.add(rec["batch_id"])

        # 2. EXPIRE — write off already-expired batches before issuing
        expired = expiry_mod.write_off_expired(product["batches"], today_d)
        at_risk_ids = expiry_mod.at_risk(product["batches"], today_d, within_days=at_risk_days)

        # 3. REUSE / ISSUE via FEFO
        need_kg = 0.0
        if demand_by_part is not None:
            need_kg = float(demand_by_part.get(pid, 0.0))
            if need_kg < 0.0:
                raise ValueError(f"Factory demand for {pid!r} must be >= 0, got {need_kg}.")

        if enable_reuse:
            reused_by_grade, remaining_after_reuse = reuse_mod.use_reuse(need_kg, bins)
        else:
            # Reuse consumption disabled; leftover bin logging below remains active.
            reused_by_grade, remaining_after_reuse = {}, need_kg
        given_kg, _ = issue_mod.factory_request(remaining_after_reuse, product)
        fefo_picks, unfulfilled_from_stock = expiry_mod.fefo_issue(
            product["batches"], given_kg, today_d
        )
        short_kg = max(remaining_after_reuse - given_kg, 0.0) + max(unfulfilled_from_stock, 0.0)

        # Record any production leftovers returned into grade 1/2/3 bins
        leftovers_added: list[tuple[float, int]] = []
        if leftovers_by_part and pid in leftovers_by_part:
            for qty, grade in leftovers_by_part[pid]:
                qty_f = float(qty)
                if qty_f > 0.0:
                    reuse_mod.add_leftover(bins, qty_f, int(grade))
                    leftovers_added.append((qty_f, int(grade)))

        # 4. REORDER POINT
        rop_kg, safety_stock_kg = rop_mod.reorder_point(
            fc["daily_demand_kg"],
            fc["demand_std_kg"],
            fc["lead_time_days"],
            fc["lead_time_std_days"],
            z=z,
        )
        on_hand = float(helpers_mod.on_hand_kg(product))
        incoming = float(helpers_mod.incoming_kg(product))
        position_kg = on_hand + incoming

        # 5. ORDER QUANTITY + SHARED WAREHOUSE SPACE CHECK
        wh_free_before = float(helpers_mod.free_space_kg(wh, products))
        wh_headroom_before = float(helpers_mod.headroom_kg(wh, products))

        order_kg, order_note = oq_mod.order_quantity(
            position_kg=position_kg,
            daily_demand_kg=fc["daily_demand_kg"],
            lead_time_days=fc["lead_time_days"],
            safety_stock_kg=safety_stock_kg,
            reorder_point_kg=rop_kg,
            review_days=review_days,
            moq_kg=product["moq_kg"],
            pack_kg=product["pack_kg"],
            free_space_kg=wh_free_before,
            shelf_life_days=product["shelf_life_days"],
            total_limit_kg=product["total_limit_kg"],
            headroom_kg=wh_headroom_before,
        )

        recommended_order_kg = float(order_kg)
        order_overridden = False
        if order_qty_overrides and pid in order_qty_overrides:
            order_overridden = True
            rec_note = order_note
            order_kg = float(order_qty_overrides[pid])
            order_note = (
                f"override: {order_kg:.1f} kg "
                f"(recommended {recommended_order_kg:.1f} kg; {rec_note})"
            )
            if order_kg > wh_free_before:
                over_by = order_kg - wh_free_before
                order_note += f"; WARNING: exceeds free space by {over_by:.1f} kg"

        placed_batch_id: str | None = None
        predicted_eta_date: date | None = None
        if order_kg > 0 and auto_place_orders:
            placed_batch_id = _allocate_batch_id(state, pid, today_d)
            predicted_eta_date = today_d + timedelta(days=round(fc["arrival_lead_days"]))
            eta_p10_date = today_d + timedelta(days=round(fc["arrival_lead_p10_days"]))
            eta_p90_date = today_d + timedelta(days=round(fc["arrival_lead_p90_days"]))

            # New-style arrival: actual_arrival_date MUST stay None until confirm_arrival().
            product["arrivals"].append({
                "batch_id": placed_batch_id,
                "qty_kg": float(order_kg),
                "order_date": today_d,
                "supplier_tier": fc["supplier_tier"],
                "supplier_name": fc.get("supplier_name"),
                "expected_lead_days": fc["expected_lead_days"],
                "predicted_eta_date": predicted_eta_date,
                "eta_p10_date": eta_p10_date,
                "eta_p90_date": eta_p90_date,
                "actual_arrival_date": None,
                "expiry": None,
                "expiry_estimated": True,
                "receipt_status": "in_transit",
            })

        wh_free_after = float(helpers_mod.free_space_kg(wh, products))
        wh_headroom_after = float(helpers_mod.headroom_kg(wh, products))
        next_expiry_days = helpers_mod.days_to_expiry(product, today_d)

        report_row = {
            "part_id": pid,
            "warehouse_id": product["warehouse_id"],
            "received": received,
            "expired": expired,
            "at_risk_batches": at_risk_ids,
            "demand_need_kg": round(need_kg, 2),
            "reuse_enabled": bool(enable_reuse),
            "reused_by_grade": dict(reused_by_grade),
            "fefo_picks": fefo_picks,
            "short_kg": round(short_kg, 2),
            "leftovers_added": leftovers_added,
            "on_hand_kg": round(on_hand, 2),
            "incoming_before_order_kg": round(incoming, 2),
            "position_kg": round(position_kg, 2),
            "reorder_point_kg": rop_kg,
            "safety_stock_kg": safety_stock_kg,
            "lead_time_days": fc["lead_time_days"],
            "lead_time_std_days": fc["lead_time_std_days"],
            "lead_sigma_source": fc["lead_sigma_source"],
            "supplier_tier": fc["supplier_tier"],
            "tier_overridden": bool(fc.get("tier_overridden", False)),
            "recommended_order_kg": recommended_order_kg,
            "order_overridden": order_overridden,
            "order_kg": float(order_kg),
            "order_note": order_note,
            "placed_batch_id": placed_batch_id,
            "predicted_eta_date": (
                predicted_eta_date.isoformat() if predicted_eta_date else None
            ),
            "open_arrivals_count": len(product["arrivals"]),
            "free_space_before_kg": round(wh_free_before, 2),
            "free_space_after_kg": round(wh_free_after, 2),
            "headroom_after_kg": round(wh_headroom_after, 2),
            "days_to_expiry": next_expiry_days,
            "bins_snapshot": dict(bins),
        }
        product_reports.append(report_row)

    warehouse_summary = [
        {
            "warehouse_id": wh["warehouse_id"],
            "warehouse_cap_kg": wh["warehouse_cap_kg"],
            "free_space_kg": round(float(helpers_mod.free_space_kg(wh, products)), 2),
            "headroom_kg": round(float(helpers_mod.headroom_kg(wh, products)), 2),
        }
        for wh in warehouses
    ]

    completed_dates.add(date_str)
    if run_key is not None:
        completed_run_keys.add(run_key)

    day_result = {
        "date": date_str,
        "run_key": run_key,
        "reuse_enabled": bool(enable_reuse),
        "products": product_reports,
        "warehouses": warehouse_summary,
    }
    state.setdefault("audit_log", []).append({
        "event": "run_day",
        "date": date_str,
        "run_key": run_key,
        "reuse_enabled": bool(enable_reuse),
        "orders_placed": sum(1 for r in product_reports if r["placed_batch_id"]),
        "orders_overridden": sum(1 for r in product_reports if r["order_overridden"]),
        "total_received": sum(len(r["received"]) for r in product_reports),
        "total_expired": sum(len(r["expired"]) for r in product_reports),
    })
    return day_result
