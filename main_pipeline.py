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
import importlib.util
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


def _run_smoke_test(
    state: dict[str, Any],
    forecasts: dict[str, dict[str, Any]],
    run_date: date,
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
    )

    first_row = next(r for r in day0["products"] if r["part_id"] == first_pid)
    assert any(bid == f"{first_pid}-SEED-EXP" for bid, _ in first_row["expired"]), (
        "Smoke test failed: expired seed batch was not written off."
    )
    assert first_row["reused_by_grade"].get(1) == 50.0, (
        "Smoke test failed: Grade 1 leftover was not consumed first."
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


def run_pipeline(
    *,
    as_of_date: str | date | None = None,
    supplier_tier: str = "Primary",
    lead_sigma: str = "historical",
    limits_window: str = "12w",
    smoke_test: bool = False,
    weekly_csv: Path | str | None = None,
    delay_csv: Path | str | None = None,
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

    # Stage 1 — CSV Inputs
    inputs = csv_input.load_inputs(
        weekly_csv=weekly_csv,
        delay_csv=delay_csv,
        as_of_date=run_date,
    )

    # Stage 2 — Context Builders
    ctx = context_builder.build_context(
        inputs,
        limits_window=limits_window,
        exclude_partial_weeks=True,
        as_of_date=run_date,
    )

    # Stage 3 — ML Inference (lazy-loaded models, strict index & _part_id alignment)
    demand_in = fusion.build_demand_input_rows(run_date, ctx.limits, ctx.state["products"])
    delay_in = fusion.build_delay_input_rows(
        run_date,
        ctx.state["products"],
        ctx.supply_profiles,
        supplier_tier=supplier_tier,
    )

    demand_preds = ml_interface.predict_demand(demand_in)
    delay_point_preds = ml_interface.predict_delay_point(delay_in)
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
        smoke_report = _run_smoke_test(ctx.state, forecasts, run_date)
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
        )

    return {
        "run_date": run_date.isoformat(),
        "supplier_tier": supplier_tier,
        "lead_sigma": lead_sigma,
        "limits_window": ctx.limits_window,
        "inputs_summary": inputs.summary,
        "context_warnings": ctx.warnings,
        "partial_weeks": inputs.partial_weeks,
        "limits": ctx.limits,
        "supply_profiles": ctx.supply_profiles,
        "forecasts": forecasts,
        "day_result": day_result,
        "smoke_test": smoke_report,
        "state": ctx.state,
    }


def _print_summary(result: dict[str, Any]) -> None:
    print(
        f"=== Pipeline Run | date={result['run_date']} | tier={result['supplier_tier']} "
        f"| lead_sigma={result['lead_sigma']} | limits={result['limits_window']} ==="
    )
    s = result["inputs_summary"]
    print(
        f"Stage 1: weekly={s['weekly_rows']} rows ({s['weekly_date_range'][0]}..{s['weekly_date_range'][1]}), "
        f"partial_weeks={s['partial_week_dates']}, delay={s['delay_rows']} rows"
    )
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
    )
    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
