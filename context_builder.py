"""Stage 2 — Context Builders.

Builds:
  - X/Y allocation limits (12-week or 52-week rolling window) + weekly_demand_std_kg
  - Supplier profiles from data_v2.csv (tiers, delay_std_days, MOQ proxy, pack size,
    shelf life, and borrowed-part mappings from code/product_id_mapping.py)
  - Initial in-memory warehouse, product, and reusable leftover bin state

Loads repo modules under code/ via a private package namespace so Python's stdlib
`code` module is never shadowed. Zero import-time I/O.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import types
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR / "code"
DEFAULT_SUPPLY_PROFILES_ARTIFACT = (
    BASE_DIR / "delay_prediction" / "artifacts" / "supply_profiles_v1_2025.json"
)
_REPO_CODE_PKG = "_sim_repo_code"

SUPPORTED_LIMIT_WINDOWS = {"12w": 12, "52w": 52}


def _load_repo_code_module(module_name: str):
    """Load a module from repo ./code/ without importing top-level `code`."""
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


@dataclass
class PipelineContext:
    """Container returned by Stage 2 for Stages 3, 4, and 5."""

    limits: pd.DataFrame
    limits_window: str
    window_weeks: int
    supply_profiles: dict[str, dict[str, Any]]
    state: dict[str, Any]
    as_of_date: date | None
    warnings: list[str]
    supply_profiles_source: str = "computed_from_delay_csv"


def normalize_limits_window(limits_window: str | int) -> tuple[str, int]:
    """Normalize '12w'/'52w' (or 12/52) into (label, int_weeks)."""
    if isinstance(limits_window, int) and limits_window > 0:
        return f"{limits_window}w", limits_window
    raw = str(limits_window).strip().lower()
    if raw in SUPPORTED_LIMIT_WINDOWS:
        return raw, SUPPORTED_LIMIT_WINDOWS[raw]
    if raw in ("12", "52"):
        return f"{raw}w", int(raw)
    raise ValueError(
        f"Unsupported limits window {limits_window!r}; expected one of '12w', '52w'."
    )


def _apply_warehouse_cap_scaling(limits_df: pd.DataFrame) -> pd.DataFrame:
    """Scale Y_kg (or X+Y if X alone exceeds cap) when a warehouse overflows capacity."""
    out = limits_df.copy()
    out["raw_total_limit_kg"] = out["X_kg"] + out["Y_kg"]
    out["cap_scaled_flag"] = False
    out["cap_scale_factor"] = 1.0

    for wh_id, idx in out.groupby("warehouse_id").groups.items():
        cap = float(out.loc[idx, "warehouse_cap_kg"].iloc[0])
        sum_x = float(out.loc[idx, "X_kg"].sum())
        sum_y = float(out.loc[idx, "Y_kg"].sum())
        raw_sum = sum_x + sum_y

        if raw_sum <= cap + 1e-9:
            continue

        out.loc[idx, "cap_scaled_flag"] = True
        if sum_x < cap and sum_y > 0.0:
            scale = (cap - sum_x) / sum_y
            out.loc[idx, "Y_kg"] = out.loc[idx, "Y_kg"] * scale
            out.loc[idx, "cap_scale_factor"] = round(scale, 6)
        elif raw_sum > 0.0:
            scale = cap / raw_sum
            out.loc[idx, "X_kg"] = out.loc[idx, "X_kg"] * scale
            out.loc[idx, "Y_kg"] = out.loc[idx, "Y_kg"] * scale
            out.loc[idx, "cap_scale_factor"] = round(scale, 6)

    out["X_kg"] = out["X_kg"].round(2)
    out["Y_kg"] = out["Y_kg"].round(2)
    out["raw_total_limit_kg"] = out["raw_total_limit_kg"].round(2)
    out["total_limit_kg"] = (out["X_kg"] + out["Y_kg"]).round(2)
    return out


def build_limits(
    weekly_df: pd.DataFrame,
    *,
    limits_window: str | int = "12w",
    exclude_partial_weeks: bool = True,
    as_of_date: date | None = None,
    enforce_warehouse_cap: bool = True,
    spike_quantile: float = 1.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Build X/Y planning limits and weekly_demand_std_kg per part.

    Output matches code/inventory_state_builder.py and code/forecast_builder.py:
      part_id, part_name, stream_id, warehouse_id, warehouse_cap_kg,
      X_kg, Y_kg, total_limit_kg, weekly_demand_std_kg, plus window metadata.
    """
    _, window_weeks = normalize_limits_window(limits_window)
    if not (0.0 < spike_quantile <= 1.0):
        raise ValueError("spike_quantile must be in (0, 1].")

    warnings: list[str] = []
    work = weekly_df.copy()

    if exclude_partial_weeks and "is_partial_week" in work.columns:
        non_partial = work[~work["is_partial_week"].astype(bool)].copy()
        if non_partial.empty:
            warnings.append(
                "All weekly rows were flagged partial; falling back to unfiltered rows."
            )
        else:
            dropped = len(work) - len(non_partial)
            if dropped:
                warnings.append(f"Excluded {dropped} partial-week row(s) from limits window.")
            work = non_partial

    if as_of_date is not None:
        ws_dt = pd.to_datetime(work["week_start"], errors="raise").dt.date
        # Strictly exclude weeks not yet completed on or before as_of_date (zero lookahead).
        completed_mask = ws_dt.map(lambda d: (d + timedelta(days=6)) <= as_of_date)
        completed = work[completed_mask].copy()
        if completed.empty:
            raise ValueError(
                f"No completed weeks end on or before as_of_date={as_of_date.isoformat()}."
            )
        work = completed

    work = work.sort_values(["part_id", "week_start"]).reset_index(drop=True)
    tail = work.groupby("part_id", sort=True).tail(window_weeks).copy()

    rows: list[dict[str, Any]] = []
    for part_id, grp in tail.groupby("part_id", sort=True):
        last_row = grp.iloc[-1]
        x_kg = float(grp["weekly_baseline_kg"].mean())
        peak_kg = float(grp["weekly_demand_kg"].quantile(spike_quantile))
        y_kg = max(peak_kg - x_kg, 0.0)
        std_raw = grp["weekly_demand_kg"].std(ddof=1) if len(grp) >= 2 else 0.0
        weekly_std = 0.0 if pd.isna(std_raw) else float(std_raw)

        n_used = int(len(grp))
        if n_used < window_weeks:
            warnings.append(
                f"{part_id}: requested {window_weeks}w window but only {n_used} complete week(s) available."
            )

        rows.append({
            "part_id": str(part_id),
            "part_name": str(last_row["part_name"]),
            "stream_id": str(last_row["stream_id"]),
            "warehouse_id": str(last_row["warehouse_id"]),
            "warehouse_cap_kg": float(last_row["warehouse_cap_kg"]),
            "X_kg": round(x_kg, 2),
            "Y_kg": round(y_kg, 2),
            "total_limit_kg": round(x_kg + y_kg, 2),
            "weekly_demand_std_kg": round(weekly_std, 4),
            "weekly_demand_mean_kg": round(float(grp["weekly_demand_kg"].mean()), 2),
            "latest_week_start": str(last_row["week_start"]),
            "latest_weekly_baseline_kg": round(float(last_row["weekly_baseline_kg"]), 2),
            "window_weeks": window_weeks,
            "n_weeks_used": n_used,
            "window_start": str(grp["week_start"].iloc[0]),
            "window_end": str(grp["week_start"].iloc[-1]),
        })

    limits_df = pd.DataFrame(rows)
    if enforce_warehouse_cap:
        limits_df = _apply_warehouse_cap_scaling(limits_df)
    else:
        limits_df["raw_total_limit_kg"] = limits_df["total_limit_kg"]
        limits_df["cap_scaled_flag"] = False
        limits_df["cap_scale_factor"] = 1.0

    return limits_df, warnings


def _mode_value(series: pd.Series) -> Any:
    modes = series.mode()
    return modes.iloc[0] if not modes.empty else series.iloc[0]


def build_supply_profiles(
    delay_df: pd.DataFrame,
    weekly_df: pd.DataFrame | None = None,
    *,
    part_id_map: dict[str, str] | None = None,
    borrowed_parts: set[str] | frozenset[str] | None = None,
    as_of_date: date | None = None,
) -> dict[str, dict[str, Any]]:
    """Build supplier profiles keyed by master demand part_id.

    Includes per-tier empirical stats (supplier_name, expected_lead_days,
    delay_std_days, empirical delay percentiles) plus MOQ proxy, pack_kg,
    typical_order_kg, shelf_life_days, and borrowed-part mappings.
    When as_of_date is given, strictly filters to shipments ordered AND
    physically arrived on or before as_of_date to prevent lookahead leakage.
    """
    mapping_mod = _load_repo_code_module("product_id_mapping")
    active_map = dict(part_id_map if part_id_map is not None else mapping_mod.PART_ID_MAP)
    active_borrowed = set(
        borrowed_parts if borrowed_parts is not None else mapping_mod.BORROWED_PARTS
    )

    if as_of_date is not None:
        ord_dates = pd.to_datetime(delay_df["order_date"], errors="raise").dt.date
        arr_dates = pd.to_datetime(delay_df["actual_arrival_date"], errors="raise").dt.date
        hist = delay_df[(ord_dates <= as_of_date) & (arr_dates <= as_of_date)].copy()
        if hist.empty:
            raise ValueError(
                f"No completed supplier shipments exist on or before as_of_date={as_of_date.isoformat()}."
            )
    else:
        hist = delay_df

    if weekly_df is not None:
        unmapped = sorted(set(weekly_df["part_id"].unique()).difference(active_map.keys()))
        if unmapped:
            raise ValueError(f"Master part_id(s) missing from PART_ID_MAP: {unmapped}")

    available_delay_parts = set(hist["part_id"].unique())
    missing_delay_parts = sorted(set(active_map.values()).difference(available_delay_parts))
    if missing_delay_parts:
        cutoff_msg = (
            f" on or before as_of_date={as_of_date.isoformat()}" if as_of_date is not None else ""
        )
        raise ValueError(
            f"Delay history CSV is missing mapped delay_part_id(s){cutoff_msg}: "
            f"{missing_delay_parts}"
        )

    profiles: dict[str, dict[str, Any]] = {}
    for master_part_id, delay_part_id in active_map.items():
        part_hist = hist[hist["part_id"] == delay_part_id]
        pack_kg = float(_mode_value(part_hist["unit_weight_kg"]))
        package_type = str(_mode_value(part_hist["package_type"]))
        shelf_life_days = int(round(float(_mode_value(part_hist["shelf_life_days"]))))

        # MOQ is NOT stored explicitly in data_v2.csv; infer proxy from observed min order_qty_kg.
        min_obs_qty = float(part_hist["order_qty_kg"].min())
        moq_kg = float(math.ceil(min_obs_qty / pack_kg) * pack_kg)

        med_obs_qty = float(part_hist["order_qty_kg"].median())
        typical_order_kg = float(max(moq_kg, round(med_obs_qty / pack_kg) * pack_kg))

        tiers: dict[str, dict[str, Any]] = {}
        for tier_name, tier_df in part_hist.groupby("supplier_tier", sort=True):
            delays = tier_df["delay_days"].astype(float)
            std_raw = delays.std(ddof=1) if len(delays) >= 2 else 0.0
            delay_std_days = 0.0 if pd.isna(std_raw) else float(std_raw)
            p10, p50, p90 = [float(v) for v in delays.quantile([0.10, 0.50, 0.90])]
            spread_80 = p90 - p10
            sigma_l_approx = spread_80 / 2.56

            tiers[str(tier_name)] = {
                "supplier_name": str(_mode_value(tier_df["supplier_name"])),
                "expected_lead_days": float(tier_df["expected_lead_days"].median()),
                "delay_mean_days": round(float(delays.mean()), 4),
                "delay_std_days": round(delay_std_days, 4),
                "delay_p10": round(p10, 4),
                "delay_p50": round(p50, 4),
                "delay_p90": round(p90, 4),
                "delay_spread_80_days": round(spread_80, 4),
                "sigma_l_approx_days": round(sigma_l_approx, 4),
                "n_shipments": int(len(tier_df)),
            }

        is_borrowed = master_part_id in active_borrowed
        profiles[master_part_id] = {
            "part_id": master_part_id,
            "delay_part_id": delay_part_id,
            "borrowed": is_borrowed,
            "borrowed_from": delay_part_id if is_borrowed else None,
            "package_type": package_type,
            "pack_kg": pack_kg,
            "moq_kg": moq_kg,
            "moq_source": "inferred_min_order_qty_proxy",
            "typical_order_kg": typical_order_kg,
            "shelf_life_days": shelf_life_days,
            "tiers": tiers,
        }

    return profiles


def save_supply_profiles(
    profiles: dict[str, dict[str, Any]],
    out_path: Path | str = DEFAULT_SUPPLY_PROFILES_ARTIFACT,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist training-only supplier lookup profiles as a versioned JSON artifact."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": dict(metadata or {}),
        "profiles": profiles,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_supply_profiles(
    artifact_path: Path | str = DEFAULT_SUPPLY_PROFILES_ARTIFACT,
    *,
    as_of_date: date | None = None,
    required_parts: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load and validate a persisted supplier lookup artifact (with cutoff check)."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Supply profiles artifact not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "profiles" not in payload:
        raise ValueError(f"Invalid supply profiles artifact format: {path}")

    metadata = dict(payload.get("metadata") or {})
    profiles = payload["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Supply profiles artifact contains no profiles: {path}")

    if as_of_date is not None:
        cutoff_key = metadata.get("data_max_actual_arrival_date") or metadata.get(
            "data_max_order_date"
        )
        if cutoff_key:
            max_dt = date.fromisoformat(str(cutoff_key))
            if max_dt > as_of_date:
                raise ValueError(
                    f"Supply profiles artifact {path.name} contains data up to "
                    f"{max_dt.isoformat()}, after as_of_date={as_of_date.isoformat()}."
                )

    if required_parts is not None:
        missing = sorted(set(required_parts).difference(profiles.keys()))
        if missing:
            raise ValueError(
                f"Supply profiles artifact {path.name} is missing part_id(s): {missing}"
            )

    return profiles, metadata


def build_initial_state(
    limits: pd.DataFrame,
    supply_profiles: dict[str, dict[str, Any]],
    *,
    initial_batches: dict[str, list[dict[str, Any]]] | None = None,
    initial_arrivals: dict[str, list[dict[str, Any]]] | None = None,
    initial_bins: dict[str, dict[int, float]] | None = None,
) -> dict[str, Any]:
    """Build initial in-memory warehouse, product, and reusable leftover bin state."""
    state_mod = _load_repo_code_module("inventory_state_builder")
    reuse_mod = _load_repo_code_module("reusable_material")

    warehouses = state_mod.make_warehouses(limits)
    products = state_mod.make_products(limits, supply_profiles)

    bins: dict[str, dict[int, float]] = {}
    seen_batch_ids: set[str] = set()

    for product in products:
        pid = product["part_id"]
        if initial_batches and pid in initial_batches:
            copied_batches = copy.deepcopy(initial_batches[pid])
            for batch in copied_batches:
                bid = batch["batch_id"]
                if bid in seen_batch_ids:
                    raise ValueError(f"Duplicate initial batch_id: {bid!r}")
                seen_batch_ids.add(bid)
            product["batches"] = copied_batches

        if initial_arrivals and pid in initial_arrivals:
            copied_arrivals = copy.deepcopy(initial_arrivals[pid])
            for arr in copied_arrivals:
                bid = arr.get("batch_id")
                if bid:
                    if bid in seen_batch_ids:
                        raise ValueError(f"Duplicate initial arrival batch_id: {bid!r}")
                    seen_batch_ids.add(bid)
            product["arrivals"] = copied_arrivals

        if initial_bins and pid in initial_bins:
            product_bins = reuse_mod.new_bins()
            for grade, qty in initial_bins[pid].items():
                if qty:
                    reuse_mod.add_leftover(product_bins, float(qty), int(grade))
            bins[pid] = product_bins
        else:
            bins[pid] = reuse_mod.new_bins()

    return {
        "warehouses": warehouses,
        "products": products,
        "bins": bins,
        "po_counter": 0,
        "seen_batch_ids": seen_batch_ids,
        "audit_log": [],
    }


def build_context(
    csv_inputs: Any,
    *,
    limits_window: str | int = "12w",
    exclude_partial_weeks: bool = True,
    as_of_date: date | None = None,
    enforce_warehouse_cap: bool = True,
    supply_profiles_path: Path | str | None = None,
    initial_batches: dict[str, list[dict[str, Any]]] | None = None,
    initial_arrivals: dict[str, list[dict[str, Any]]] | None = None,
    initial_bins: dict[str, dict[int, float]] | None = None,
) -> PipelineContext:
    """Run all Stage 2 builders from a Stage 1 CsvInputs container."""
    label, window_weeks = normalize_limits_window(limits_window)
    effective_as_of = as_of_date if as_of_date is not None else getattr(csv_inputs, "as_of_date", None)

    limits, warnings = build_limits(
        csv_inputs.weekly_df,
        limits_window=label,
        exclude_partial_weeks=exclude_partial_weeks,
        as_of_date=effective_as_of,
        enforce_warehouse_cap=enforce_warehouse_cap,
    )

    if supply_profiles_path is not None:
        supply_profiles, prof_meta = load_supply_profiles(
            supply_profiles_path,
            as_of_date=effective_as_of,
            required_parts=set(csv_inputs.weekly_df["part_id"].unique()),
        )
        source_label = (
            f"artifact:{Path(supply_profiles_path).name}"
            f"({prof_meta.get('version', 'unversioned')})"
        )
    else:
        supply_profiles = build_supply_profiles(
            csv_inputs.delay_df,
            weekly_df=csv_inputs.weekly_df,
            as_of_date=effective_as_of,
        )
        source_label = "computed_from_delay_csv"

    state = build_initial_state(
        limits,
        supply_profiles,
        initial_batches=initial_batches,
        initial_arrivals=initial_arrivals,
        initial_bins=initial_bins,
    )

    return PipelineContext(
        limits=limits,
        limits_window=label,
        window_weeks=window_weeks,
        supply_profiles=supply_profiles,
        state=state,
        as_of_date=effective_as_of,
        warnings=warnings,
        supply_profiles_source=source_label,
    )
