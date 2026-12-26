"""Main Orchestrator — 5-Stage Smart Inventory Management Pipeline.

Wires:
  Stage 1 (csv_input.py)       -> Load & validate weekly demand CSV + data_v2.csv
  Stage 2 (context_builder.py) -> Build X/Y limits, supplier profiles, initial state
  Stage 3 (ml_interface.py)    -> Lazy-load models & run aligned inference
  Stage 4 (fusion.py)          -> Fuse demand, point delay, quantiles, limits
  Stage 5 (loop_stage.py)      -> Run daily loop & confirm_arrival in memory

Features:
  - CLI flags: --date, --tier, --lead-sigma, --limits, --smoke-test
  - Safe stdlib `code` shadowing avoidance (without renaming repo ./code/)
  - Zero side effects on import
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import sysconfig
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence


def ensure_stdlib_code_unshadowed() -> None:
    """Prevent repo ./code/ directory from shadowing Python's stdlib `code` module.

    Only called explicitly inside run_pipeline()/main(), never at module import time.
    """
    existing = sys.modules.get("code")
    if existing is not None and getattr(existing, "__file__", None) is not None:
        return

    stdlib_dir = sysconfig.get_path("stdlib")
    if not stdlib_dir:
        return
    stdlib_code_path = Path(stdlib_dir) / "code.py"
    if not stdlib_code_path.exists():
        return

    spec = importlib.util.spec_from_file_location("code", stdlib_code_path)
    if spec is None or spec.loader is None:
        return
    stdlib_mod = importlib.util.module_from_spec(spec)
    sys.modules["code"] = stdlib_mod
    spec.loader.exec_module(stdlib_mod)


def load_overrides(overrides_path: Path | str) -> dict[str, dict[str, Any]]:
    """Load and validate per-SKU PO review override JSON."""
    path = Path(overrides_path)
    if not path.exists():
        raise FileNotFoundError(f"Overrides file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Overrides JSON must be an object: {path}")

    allowed_keys = {"order_qty_kg", "deadband_days", "supplier_tier"}
    unknown = sorted(set(payload.keys()).difference(allowed_keys))
    if unknown:
        raise ValueError(f"Unknown override section(s) {unknown}; allowed: {sorted(allowed_keys)}")

    order_ov = dict(payload.get("order_qty_kg") or {})
    for pid, val in order_ov.items():
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"order_qty_kg override for {pid!r} must be finite and >= 0.")
        order_ov[pid] = fval

    db_ov = dict(payload.get("deadband_days") or {})
    for pid, val in db_ov.items():
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"deadband_days override for {pid!r} must be finite and >= 0.")
        db_ov[pid] = fval

    tier_ov = dict(payload.get("supplier_tier") or {})
    for pid, tier in tier_ov.items():
        if tier not in ("Primary", "Backup"):
            raise ValueError(
                f"supplier_tier override for {pid!r} must be 'Primary' or 'Backup', got {tier!r}."
            )

    return {
        "order_qty_kg": order_ov,
        "deadband_days": db_ov,
        "supplier_tier": tier_ov,
    }


def _run_smoke_test(
    state: dict[str, Any],
    forecasts: dict[str, dict[str, Any]],
    run_date: date,
    *,
    enable_reuse: bool = True,
    order_qty_overrides: dict[str, float] | None = None,
    run_key: str | None = None,
    allow_duplicate_day: bool = False,
) -> dict[str, Any]:
    """Verify full Stage 5 contract in memory, including ETA != receipt guard."""
    import loop_stage

    # Seed realistic test batches (one already expired, one live) and leftover bins
    first_product = state["products"][0]
    first_pid = first_product["part_id"]
    first_product["batches"] = [
        {
            "batch_id": f"{first_pid}-SEED-EXP",
            "qty_kg": 100.0,
            "expiry": run_date - timedelta(days=1),
            "expiry_estimated": False,
        },
        {
            "batch_id": f"{first_pid}-SEED-LIVE",
            "qty_kg": 500.0,
            "expiry": run_date + timedelta(days=3),
            "expiry_estimated": False,
        },
    ]
    state["seen_batch_ids"].update({f"{first_pid}-SEED-EXP", f"{first_pid}-SEED-LIVE"})
    state["bins"][first_pid] = {1: 50.0, 2: 25.0, 3: 40.0}

    demand_day0 = {
        p["part_id"]: round(float(forecasts[p["part_id"]]["daily_demand_kg"]), 2)
        for p in state["products"]
    }
    day0 = loop_stage.run_day(
        state,
        run_date,
        forecasts,
        demand_by_part=demand_day0,
        leftovers_by_part={first_pid: [(10.0, 1), (5.0, 3)]},
        enable_reuse=enable_reuse,
        order_qty_overrides=order_qty_overrides,
        run_key=run_key,
        allow_duplicate_day=allow_duplicate_day,
    )

    first_row = next(r for r in day0["products"] if r["part_id"] == first_pid)
    assert any(bid == f"{first_pid}-SEED-EXP" for bid, _ in first_row["expired"]), (
        "Smoke test failed: expired seed batch was not written off."
    )
    if enable_reuse:
        assert first_row["reused_by_grade"].get(1) == 50.0, (
            "Smoke test failed: Grade 1 leftover was not consumed first."
        )
    else:
        assert first_row["reused_by_grade"] == {}, (
            "Smoke test failed: reuse bins were consumed while enable_reuse=False."
        )
        assert first_row["bins_snapshot"][1] == 60.0, (
            "Smoke test failed: leftover logging did not persist Grade 1 while reuse disabled."
        )
    assert first_row["bins_snapshot"][3] == 45.0, (
        "Smoke test failed: Grade 3 leftover must not be consumed."
    )

    # Verify predicted ETA alone NEVER receives stock
    placed_rows = [r for r in day0["products"] if r["placed_batch_id"] is not None]
    assert placed_rows, "Smoke test expected at least one PO to be placed on Day 0."

    probe_row = placed_rows[0]
    probe_pid = probe_row["part_id"]
    probe_batch_id = probe_row["placed_batch_id"]
    eta_date = date.fromisoformat(probe_row["predicted_eta_date"])
    probe_product = next(p for p in state["products"] if p["part_id"] == probe_pid)

    day_eta_unconfirmed = loop_stage.run_day(
        state,
        eta_date,
        forecasts,
        demand_by_part={},
        auto_place_orders=False,
    )
    assert not any(b["batch_id"] == probe_batch_id for b in probe_product["batches"]), (
        "Smoke test failed: predicted ETA was wrongly treated as a physical receipt!"
    )

    # Now confirm physical arrival + supplier-confirmed expiry, and receive on next run_day
    confirm_date = eta_date + timedelta(days=1)
    confirmed_expiry = confirm_date + timedelta(days=int(probe_product["shelf_life_days"]))
    loop_stage.confirm_arrival(
        state,
        probe_pid,
        probe_batch_id,
        confirm_date,
        expiry=confirmed_expiry,
        expiry_estimated=False,
    )
    day_received = loop_stage.run_day(
        state,
        confirm_date,
        forecasts,
        demand_by_part={},
        auto_place_orders=False,
    )
    assert any(b["batch_id"] == probe_batch_id for b in probe_product["batches"]), (
        "Smoke test failed: confirmed arrival was not received on confirm_date."
    )

    # Verify duplicate confirmation is rejected
    dup_rejected = False
    try:
        loop_stage.confirm_arrival(
            state,
            probe_pid,
            probe_batch_id,
            confirm_date,
            expiry=confirmed_expiry,
        )
    except ValueError:
        dup_rejected = True
    assert dup_rejected, "Smoke test failed: duplicate confirm_arrival was not rejected."

    # Verify no duplicate batch_ids anywhere in state
    all_batch_ids = [
        b["batch_id"] for p in state["products"] for b in p["batches"]
    ] + [
        a["batch_id"] for p in state["products"] for a in p["arrivals"] if a.get("batch_id")
    ]
    assert len(all_batch_ids) == len(set(all_batch_ids)), (
        "Smoke test failed: duplicate batch_id detected in state."
    )

    return {
        "status": "PASS",
        "day0_date": day0["date"],
        "day0_orders_placed": len(placed_rows),
        "probe_part_id": probe_pid,
        "probe_batch_id": probe_batch_id,
        "eta_unconfirmed_date": day_eta_unconfirmed["date"],
        "eta_auto_received": False,
        "confirmed_receipt_date": day_received["date"],
        "duplicate_confirm_rejected": dup_rejected,
        "total_unique_batch_ids": len(all_batch_ids),
        "day0_result": day0,
    }


def export_run_artifacts(
    result: dict[str, Any],
    output_dir: Path | str,
) -> dict[str, str]:
    """Write inputs.json, predictions.csv, decisions.csv, and summary.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    inputs_path = out / "inputs.json"
    predictions_path = out / "predictions.csv"
    decisions_path = out / "decisions.csv"
    summary_path = out / "summary.json"

    partial_records = (
        result["partial_weeks"].to_dict(orient="records")
        if hasattr(result.get("partial_weeks"), "to_dict")
        else []
    )
    inputs_payload = {
        "run_date": result["run_date"],
        "run_key": result.get("run_key"),
        "supplier_tier": result["supplier_tier"],
        "lead_sigma": result["lead_sigma"],
        "limits_window": result["limits_window"],
        "enable_reuse": result["enable_reuse"],
        "supply_profiles_source": result["supply_profiles_source"],
        "overrides": result.get("overrides"),
        "inputs_summary": result["inputs_summary"],
        "context_warnings": result["context_warnings"],
        "partial_weeks": partial_records,
    }
    inputs_path.write_text(json.dumps(inputs_payload, indent=2, default=str), encoding="utf-8")

    # predictions.csv
    pred_rows = [
        {"part_id": pid, **fc}
        for pid, fc in sorted(result["forecasts"].items())
    ]
    if pred_rows:
        with predictions_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)

    # decisions.csv + aggregate totals
    decision_rows: list[dict[str, Any]] = []
    total_demand = 0.0
    total_reused = 0.0
    total_issued = 0.0
    total_short = 0.0
    total_expired_kg = 0.0
    total_expired_batches = 0
    total_at_risk_batches = 0
    total_orders = 0
    total_order_kg = 0.0
    total_received = 0

    for row in result["day_result"]["products"]:
        reused_kg = round(sum(float(v) for v in row["reused_by_grade"].values()), 2)
        fefo_issued_kg = round(sum(float(q) for _, q in row["fefo_picks"]), 2)
        expired_kg = round(sum(float(q) for _, q in row["expired"]), 2)
        expired_count = len(row["expired"])
        at_risk_count = len(row["at_risk_batches"])
        received_count = len(row["received"])

        total_demand += float(row["demand_need_kg"])
        total_reused += reused_kg
        total_issued += fefo_issued_kg
        total_short += float(row["short_kg"])
        total_expired_kg += expired_kg
        total_expired_batches += expired_count
        total_at_risk_batches += at_risk_count
        total_received += received_count
        if row["placed_batch_id"] is not None:
            total_orders += 1
        total_order_kg += float(row["order_kg"])

        decision_rows.append({
            "date": result["day_result"]["date"],
            "part_id": row["part_id"],
            "warehouse_id": row["warehouse_id"],
            "demand_need_kg": row["demand_need_kg"],
            "reuse_enabled": row["reuse_enabled"],
            "reused_kg": reused_kg,
            "fefo_issued_kg": fefo_issued_kg,
            "short_kg": row["short_kg"],
            "expired_kg": expired_kg,
            "expired_batch_count": expired_count,
            "at_risk_batch_count": at_risk_count,
            "received_batch_count": received_count,
            "on_hand_kg": row["on_hand_kg"],
            "incoming_before_order_kg": row["incoming_before_order_kg"],
            "position_kg": row["position_kg"],
            "reorder_point_kg": row["reorder_point_kg"],
            "safety_stock_kg": row["safety_stock_kg"],
            "lead_time_days": row["lead_time_days"],
            "lead_time_std_days": row["lead_time_std_days"],
            "lead_sigma_source": row["lead_sigma_source"],
            "supplier_tier": row.get("supplier_tier", result["supplier_tier"]),
            "tier_overridden": row.get("tier_overridden", False),
            "recommended_order_kg": row.get("recommended_order_kg", row["order_kg"]),
            "order_overridden": row.get("order_overridden", False),
            "order_kg": row["order_kg"],
            "placed_batch_id": row["placed_batch_id"] or "",
            "predicted_eta_date": row["predicted_eta_date"] or "",
            "order_note": row["order_note"],
            "free_space_before_kg": row["free_space_before_kg"],
            "free_space_after_kg": row["free_space_after_kg"],
            "headroom_after_kg": row["headroom_after_kg"],
            "days_to_expiry": row["days_to_expiry"],
        })

    if decision_rows:
        with decisions_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(decision_rows[0].keys()))
            writer.writeheader()
            writer.writerows(decision_rows)

    smoke_summary = None
    if result.get("smoke_test") is not None:
        smoke_summary = {
            k: v for k, v in result["smoke_test"].items() if k != "day0_result"
        }

    summary_payload = {
        "run_date": result["run_date"],
        "run_key": result.get("run_key"),
        "supplier_tier": result["supplier_tier"],
        "lead_sigma": result["lead_sigma"],
        "limits_window": result["limits_window"],
        "enable_reuse": result["enable_reuse"],
        "supply_profiles_source": result["supply_profiles_source"],
        "totals": {
            "total_demand_need_kg": round(total_demand, 2),
            "total_reused_kg": round(total_reused, 2),
            "total_fefo_issued_kg": round(total_issued, 2),
            "total_short_kg": round(total_short, 2),
            "total_expired_kg": round(total_expired_kg, 2),
            "total_expired_batches": total_expired_batches,
            "total_at_risk_batches": total_at_risk_batches,
            "total_received_batches": total_received,
            "total_orders_placed": total_orders,
            "total_orders_overridden": sum(
                1 for r in result["day_result"]["products"] if r.get("order_overridden")
            ),
            "total_tiers_overridden": sum(
                1 for r in result["day_result"]["products"] if r.get("tier_overridden")
            ),
            "total_order_kg": round(total_order_kg, 2),
        },
        "warehouses": result["day_result"]["warehouses"],
        "smoke_test": smoke_summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    return {
        "inputs_json": str(inputs_path),
        "predictions_csv": str(predictions_path),
        "decisions_csv": str(decisions_path),
        "summary_json": str(summary_path),
    }


def run_pipeline(
    *,
    as_of_date: str | date | None = None,
    supplier_tier: str = "Primary",
    lead_sigma: str = "historical",
    limits_window: str = "12w",
    smoke_test: bool = False,
    enable_reuse: bool = True,
    supply_profiles_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    weekly_csv: Path | str | None = None,
    delay_csv: Path | str | None = None,
    parts_csv: Path | str | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
    overrides_path: Path | str | None = None,
    run_state_path: Path | str | None = None,
    run_key: str | None = None,
    allow_duplicate_day: bool = False,
    z: float = 1.65,
    review_days: int = 1,
) -> dict[str, Any]:
    """Execute Stages 1 -> 2 -> 3 -> 4 -> 5 in memory and return all artifacts."""
    ensure_stdlib_code_unshadowed()

    import csv_input
    import context_builder
    import fusion
    import loop_stage
    import ml_interface

    run_date = (
        csv_input.parse_iso_date(as_of_date, "date")
        if as_of_date is not None
        else date.today()
    )

    if run_state_path is not None:
        loop_stage.check_run_ledger(
            run_state_path,
            run_date,
            run_key=run_key,
            allow_duplicate_day=allow_duplicate_day,
        )

    effective_overrides: dict[str, dict[str, Any]] = {
        "order_qty_kg": {},
        "deadband_days": {},
        "supplier_tier": {},
    }
    if overrides_path is not None:
        effective_overrides = load_overrides(overrides_path)
    elif overrides is not None:
        for section in ("order_qty_kg", "deadband_days", "supplier_tier"):
            if section in overrides and overrides[section] is not None:
                effective_overrides[section] = dict(overrides[section])

    # Stage 1 — CSV Inputs (including optional parts-list validation)
    inputs = csv_input.load_inputs(
        weekly_csv=weekly_csv,
        delay_csv=delay_csv,
        parts_csv=parts_csv,
        as_of_date=run_date,
    )

    # Use persisted training-only supply profiles when explicitly given, or by default
    # when the artifact exists and respects as_of_date (otherwise compute live).
    effective_profiles_path: Path | str | None = supply_profiles_path
    profile_fallback_note: str | None = None
    if effective_profiles_path is None:
        default_art = context_builder.DEFAULT_SUPPLY_PROFILES_ARTIFACT
        if default_art.exists():
            try:
                context_builder.load_supply_profiles(default_art, as_of_date=run_date)
                effective_profiles_path = default_art
            except ValueError as exc:
                profile_fallback_note = (
                    f"Skipped default supply profiles artifact ({exc}); computing live."
                )

    # Stage 2 — Context Builders
    ctx = context_builder.build_context(
        inputs,
        limits_window=limits_window,
        exclude_partial_weeks=True,
        as_of_date=run_date,
        supply_profiles_path=effective_profiles_path,
    )
    if profile_fallback_note:
        ctx.warnings.append(profile_fallback_note)

    # Stage 3 — ML Inference (lazy-loaded models, strict index & _part_id alignment)
    demand_in = fusion.build_demand_input_rows(run_date, ctx.limits, ctx.state["products"])
    delay_in = fusion.build_delay_input_rows(
        run_date,
        ctx.state["products"],
        ctx.supply_profiles,
        supplier_tier=supplier_tier,
        tier_by_part=effective_overrides["supplier_tier"] or None,
    )

    demand_preds = ml_interface.predict_demand(demand_in)
    delay_point_preds = ml_interface.predict_delay_point(
        delay_in,
        deadband_by_part=effective_overrides["deadband_days"] or None,
    )
    delay_quantile_preds = ml_interface.predict_delay_quantiles(delay_in)

    # Stage 4 — Fusion
    forecasts = fusion.fuse_forecasts(
        run_date,
        ctx.state["products"],
        ctx.limits,
        demand_preds,
        delay_point_preds,
        delay_quantile_preds,
        ctx.supply_profiles,
        supplier_tier=supplier_tier,
        tier_by_part=effective_overrides["supplier_tier"] or None,
        lead_sigma=lead_sigma,
    )
    for pid, fc in forecasts.items():
        for k, v in fc.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if not math.isfinite(float(v)):
                    raise ValueError(f"Non-finite forecast field {pid}.{k}={v!r}")

    # Stage 5 — Daily Loop (or smoke test)
    smoke_report: dict[str, Any] | None = None
    if smoke_test:
        smoke_report = _run_smoke_test(
            ctx.state,
            forecasts,
            run_date,
            enable_reuse=enable_reuse,
            order_qty_overrides=effective_overrides["order_qty_kg"] or None,
            run_key=run_key,
            allow_duplicate_day=allow_duplicate_day,
        )
        day_result = smoke_report["day0_result"]
    else:
        demand_today = {
            pid: round(float(fc["daily_demand_kg"]), 2) for pid, fc in forecasts.items()
        }
        day_result = loop_stage.run_day(
            ctx.state,
            run_date,
            forecasts,
            demand_by_part=demand_today,
            z=z,
            review_days=review_days,
            enable_reuse=enable_reuse,
            order_qty_overrides=effective_overrides["order_qty_kg"] or None,
            run_key=run_key,
            allow_duplicate_day=allow_duplicate_day,
        )

    result = {
        "run_date": run_date.isoformat(),
        "run_key": run_key,
        "supplier_tier": supplier_tier,
        "lead_sigma": lead_sigma,
        "limits_window": ctx.limits_window,
        "enable_reuse": bool(enable_reuse),
        "supply_profiles_source": ctx.supply_profiles_source,
        "overrides": effective_overrides,
        "inputs_summary": inputs.summary,
        "context_warnings": ctx.warnings,
        "partial_weeks": inputs.partial_weeks,
        "limits": ctx.limits,
        "supply_profiles": ctx.supply_profiles,
        "forecasts": forecasts,
        "day_result": day_result,
        "smoke_test": smoke_report,
        "state": ctx.state,
        "exported_files": None,
    }
    if output_dir is not None:
        result["exported_files"] = export_run_artifacts(result, output_dir)
    if run_state_path is not None:
        loop_stage.record_run_in_ledger(
            run_state_path,
            run_date,
            run_key=run_key,
            allow_duplicate_day=allow_duplicate_day,
            metadata={
                "supplier_tier": supplier_tier,
                "lead_sigma": lead_sigma,
                "limits_window": ctx.limits_window,
                "orders_placed": sum(
                    1 for r in day_result["products"] if r["placed_batch_id"]
                ),
            },
        )
    return result


def _print_summary(result: dict[str, Any]) -> None:
    print(
        f"=== Pipeline Run | date={result['run_date']} | tier={result['supplier_tier']} "
        f"| lead_sigma={result['lead_sigma']} | limits={result['limits_window']} "
        f"| reuse={'on' if result['enable_reuse'] else 'off'} ==="
    )
    s = result["inputs_summary"]
    print(
        f"Stage 1: weekly={s['weekly_rows']} rows ({s['weekly_date_range'][0]}..{s['weekly_date_range'][1]}), "
        f"partial_weeks={s['partial_week_dates']}, delay={s['delay_rows']} rows"
    )
    print(f"Stage 2: supply_profiles={result['supply_profiles_source']}")
    for w in result["context_warnings"]:
        print(f"  [note] {w}")

    print("\nStage 4 & 5 Summary (per part):")
    header = (
        f"{'part_id':<14} {'daily_dem':>9} {'lt_days':>8} {'lt_std':>7} "
        f"{'rop_kg':>7} {'order_kg':>9} {'batch_id':<26} {'note'}"
    )
    print(header)
    print("-" * len(header))
    for row in result["day_result"]["products"]:
        fc = result["forecasts"][row["part_id"]]
        print(
            f"{row['part_id']:<14} {fc['daily_demand_kg']:>9.1f} {row['lead_time_days']:>8.2f} "
            f"{row['lead_time_std_days']:>7.3f} {row['reorder_point_kg']:>7d} "
            f"{row['order_kg']:>9.1f} {str(row['placed_batch_id'] or '-'):<26} {row['order_note']}"
        )

    print("\nWarehouse Space:")
    for wh in result["day_result"]["warehouses"]:
        print(
            f"  {wh['warehouse_id']:<16} cap={wh['warehouse_cap_kg']:>7.0f} "
            f"free={wh['free_space_kg']:>7.1f} headroom={wh['headroom_kg']:>7.1f}"
        )

    if result["smoke_test"] is not None:
        st = result["smoke_test"]
        print(
            f"\nSmoke Test: {st['status']} | probe={st['probe_batch_id']} "
            f"| eta_auto_received={st['eta_auto_received']} "
            f"| confirmed_on={st['confirmed_receipt_date']} "
            f"| dup_confirm_rejected={st['duplicate_confirm_rejected']} "
            f"| unique_batch_ids={st['total_unique_batch_ids']}"
        )
    if result.get("exported_files"):
        print("\nExported Artifacts:")
        for key, path in result["exported_files"].items():
            print(f"  {key}: {path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 5-stage smart inventory management pipeline."
    )
    parser.add_argument(
        "--date",
        dest="as_of_date",
        default=date.today().isoformat(),
        help="Run date as ISO YYYY-MM-DD (default: today).",
    )
    parser.add_argument(
        "--tier",
        dest="supplier_tier",
        choices=("Primary", "Backup"),
        default="Primary",
        help="Supplier tier from data_v2.csv (default: Primary).",
    )
    parser.add_argument(
        "--lead-sigma",
        dest="lead_sigma",
        choices=("historical", "model"),
        default="historical",
        help="Lead-time std source for ROP: historical delay_std_days or model sigma_l_approx_days.",
    )
    parser.add_argument(
        "--limits",
        dest="limits_window",
        choices=("12w", "52w"),
        default="12w",
        help="Rolling complete-week window for X/Y limits (default: 12w).",
    )
    parser.add_argument(
        "--no-reuse",
        dest="no_reuse",
        action="store_true",
        help="Disable Grade 1/2 reuse-bin consumption (leftover logging remains active).",
    )
    parser.add_argument(
        "--supply-profiles",
        dest="supply_profiles_path",
        default=None,
        help="Path to persisted versioned supply profiles JSON artifact.",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Directory to write inputs.json, predictions.csv, decisions.csv, and summary.json.",
    )
    parser.add_argument(
        "--parts-csv",
        dest="parts_csv",
        default=None,
        help="Optional uploaded parts-list CSV to validate against weekly/delay inputs.",
    )
    parser.add_argument(
        "--overrides",
        dest="overrides_path",
        default=None,
        help="Optional JSON file with per-SKU order_qty_kg, deadband_days, and supplier_tier overrides.",
    )
    parser.add_argument(
        "--run-state",
        dest="run_state_path",
        default=None,
        help="Optional JSON ledger file to block duplicate-day / duplicate-run-key executions.",
    )
    parser.add_argument(
        "--run-key",
        dest="run_key",
        default=None,
        help="Optional idempotency key recorded in state and JSON run ledger.",
    )
    parser.add_argument(
        "--allow-duplicate-day",
        dest="allow_duplicate_day",
        action="store_true",
        help="Explicitly allow re-running a date already recorded in state/ledger.",
    )
    parser.add_argument(
        "--smoke-test",
        dest="smoke_test",
        action="store_true",
        help="Run end-to-end in-memory verification (expiry, FEFO, reuse, ETA!=receipt).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    ensure_stdlib_code_unshadowed()
    result = run_pipeline(
        as_of_date=args.as_of_date,
        supplier_tier=args.supplier_tier,
        lead_sigma=args.lead_sigma,
        limits_window=args.limits_window,
        smoke_test=args.smoke_test,
        enable_reuse=not args.no_reuse,
        supply_profiles_path=args.supply_profiles_path,
        output_dir=args.output_dir,
        parts_csv=args.parts_csv,
        overrides_path=args.overrides_path,
        run_state_path=args.run_state_path,
        run_key=args.run_key,
        allow_duplicate_day=args.allow_duplicate_day,
    )
    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
