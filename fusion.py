"""Stage 4 — Fusion.

Fuses:
  - Stage 3 demand predictions
  - Stage 3 point delay predictions
  - Stage 3 quantile delay predictions (p10/p50/p90)
  - Stage 2 X/Y limits (weekly_demand_std_kg) and supplier profiles

Into forecasts[part_id] dicts with:
  - Explicit lead_sigma selection ("historical" vs "model")
  - Weekly-to-daily demand conversion (/ 7 and std / sqrt(7))
  - Signed delay quantile bounds clamped only on total arrival lead
  - Strict finite-value checks across every numeric field

Zero import-time I/O.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import types
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR / "code"
_REPO_CODE_PKG = "_sim_repo_code"

VALID_LEAD_SIGMA_MODES = ("historical", "model")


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


def _as_date(value: date | datetime | str, field_name: str = "today") -> date:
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


def build_demand_input_rows(
    today: date | datetime | str,
    limits: pd.DataFrame,
    products: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build Stage 3 demand inference rows anchored to today's ISO week start (Monday)."""
    today_d = _as_date(today, "today")
    week_start = (today_d - timedelta(days=today_d.weekday())).isoformat()
    limits_by_part = limits.set_index("part_id", drop=False)

    rows: list[dict[str, Any]] = []
    for product in products:
        pid = product["part_id"]
        if pid not in limits_by_part.index:
            raise KeyError(f"Product {pid!r} missing from limits DataFrame.")
        lim = limits_by_part.loc[pid]
        baseline_kg = float(
            lim["latest_weekly_baseline_kg"]
            if "latest_weekly_baseline_kg" in lim.index
            else lim["X_kg"]
        )
        rows.append({
            "week_start": week_start,
            "stream_id": str(lim["stream_id"]),
            "warehouse_id": str(lim["warehouse_id"]),
            "warehouse_cap_kg": float(lim["warehouse_cap_kg"]),
            "part_id": str(pid),
            "part_name": str(lim["part_name"]),
            "weekly_baseline_kg": baseline_kg,
            "_part_id": str(pid),
        })
    return pd.DataFrame(rows)


def build_delay_input_rows(
    today: date | datetime | str,
    products: list[dict[str, Any]],
    supply_profiles: dict[str, dict[str, Any]],
    *,
    supplier_tier: str = "Primary",
    tier_by_part: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build Stage 3 delay inference rows matching code/forecast_builder.py schema."""
    today_d = _as_date(today, "today")
    mapping_mod = _load_repo_code_module("product_id_mapping")
    unknown_wh = mapping_mod.UNKNOWN_WAREHOUSE

    rows: list[dict[str, Any]] = []
    for product in products:
        pid = product["part_id"]
        if pid not in supply_profiles:
            raise KeyError(f"Product {pid!r} missing from supply_profiles.")
        profile = supply_profiles[pid]
        effective_tier = (
            tier_by_part[pid] if tier_by_part and pid in tier_by_part else supplier_tier
        )
        if effective_tier not in profile["tiers"]:
            raise ValueError(
                f"Supplier tier {effective_tier!r} not available for {pid!r}; "
                f"available: {sorted(profile['tiers'].keys())}"
            )
        tier_profile = profile["tiers"][effective_tier]
        typical_order_kg = float(profile["typical_order_kg"])
        pack_kg = float(profile["pack_kg"])

        rows.append({
            "part_id": profile["delay_part_id"],
            "warehouse_id": unknown_wh,
            "supplier_name": tier_profile["supplier_name"],
            "supplier_tier": effective_tier,
            "package_type": profile["package_type"],
            "package_count": typical_order_kg / pack_kg,
            "unit_weight_kg": pack_kg,
            "order_qty_kg": typical_order_kg,
            "warehouse_cap_kg": float(product["warehouse_cap_kg"]),
            "shelf_life_days": int(profile["shelf_life_days"]),
            "expected_lead_days": float(tier_profile["expected_lead_days"]),
            "order_date": today_d.isoformat(),
            "is_late_week_order": int(today_d.weekday() >= 3),
            "_part_id": pid,
        })
    return pd.DataFrame(rows)


def _index_unique(df: pd.DataFrame, key_col: str, label: str) -> pd.DataFrame:
    if key_col not in df.columns:
        raise ValueError(f"{label} is missing required join column {key_col!r}.")
    dupes = df[key_col].duplicated(keep=False)
    if dupes.any():
        bad = df.loc[dupes, key_col].unique().tolist()
        raise ValueError(f"{label} contains duplicate {key_col!r} values: {bad}")
    return df.set_index(key_col, drop=False)


def _require_finite(value: float, name: str, part_id: str, *, non_negative: bool = False) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for {part_id}.{name}: {value!r}")
    if non_negative and fval < 0.0:
        raise ValueError(f"Negative value for {part_id}.{name}: {fval}")
    return fval


def fuse_forecasts(
    today: date | datetime | str,
    products: list[dict[str, Any]],
    limits: pd.DataFrame,
    demand_predictions_df: pd.DataFrame,
    delay_point_df: pd.DataFrame,
    delay_quantiles_df: pd.DataFrame,
    supply_profiles: dict[str, dict[str, Any]],
    *,
    supplier_tier: str = "Primary",
    tier_by_part: dict[str, str] | None = None,
    lead_sigma: str = "historical",
) -> dict[str, dict[str, Any]]:
    """Fuse predictions, quantiles, limits, and supplier profiles into forecasts[part_id]."""
    _ = _as_date(today, "today")
    if lead_sigma not in VALID_LEAD_SIGMA_MODES:
        raise ValueError(
            f"lead_sigma must be one of {VALID_LEAD_SIGMA_MODES}, got {lead_sigma!r}."
        )

    demand_idx = _index_unique(demand_predictions_df, "part_id", "demand_predictions_df")
    limits_idx = _index_unique(limits, "part_id", "limits")
    point_idx = _index_unique(delay_point_df, "_part_id", "delay_point_df")
    quant_idx = _index_unique(delay_quantiles_df, "_part_id", "delay_quantiles_df")

    forecasts: dict[str, dict[str, Any]] = {}
    for product in products:
        pid = product["part_id"]
        for name, frame in (
            ("demand_predictions_df", demand_idx),
            ("limits", limits_idx),
            ("delay_point_df", point_idx),
            ("delay_quantiles_df", quant_idx),
        ):
            if pid not in frame.index:
                raise KeyError(f"Part {pid!r} missing from {name}.")

        profile = supply_profiles[pid]
        effective_tier = (
            tier_by_part[pid] if tier_by_part and pid in tier_by_part else supplier_tier
        )
        if effective_tier not in profile["tiers"]:
            raise ValueError(
                f"Supplier tier {effective_tier!r} missing for {pid!r}."
            )
        tier_profile = profile["tiers"][effective_tier]

        dem_row = demand_idx.loc[pid]
        lim_row = limits_idx.loc[pid]
        pt_row = point_idx.loc[pid]
        qt_row = quant_idx.loc[pid]

        predicted_weekly_kg = _require_finite(
            dem_row["predicted_weekly_demand_kg"], "predicted_weekly_demand_kg", pid, non_negative=True
        )
        weekly_std_kg = _require_finite(
            lim_row["weekly_demand_std_kg"], "weekly_demand_std_kg", pid, non_negative=True
        )
        daily_demand_kg = _require_finite(
            predicted_weekly_kg / 7.0, "daily_demand_kg", pid, non_negative=True
        )
        demand_std_kg = _require_finite(
            weekly_std_kg / math.sqrt(7.0), "demand_std_kg", pid, non_negative=True
        )

        expected_lead_days = _require_finite(
            tier_profile["expected_lead_days"], "expected_lead_days", pid, non_negative=True
        )
        predicted_delay_days = _require_finite(
            pt_row["predicted_delay_days"], "predicted_delay_days", pid
        )
        safety_lead_shift_days = _require_finite(
            pt_row["safety_lead_shift_days"], "safety_lead_shift_days", pid, non_negative=True
        )
        lead_time_days = _require_finite(
            max(expected_lead_days + safety_lead_shift_days, 0.0),
            "lead_time_days",
            pid,
            non_negative=True,
        )
        arrival_lead_days = _require_finite(
            max(expected_lead_days + predicted_delay_days, 0.0),
            "arrival_lead_days",
            pid,
            non_negative=True,
        )

        delay_p10 = _require_finite(qt_row["delay_p10"], "delay_p10", pid)
        delay_p50 = _require_finite(qt_row["delay_p50"], "delay_p50", pid)
        delay_p90 = _require_finite(qt_row["delay_p90"], "delay_p90", pid)
        if not (delay_p10 <= delay_p50 <= delay_p90):
            raise ValueError(
                f"Invalid delay quantiles for {pid}: "
                f"p10={delay_p10}, p50={delay_p50}, p90={delay_p90}"
            )

        delay_spread_80_days = _require_finite(
            qt_row["delay_spread_80_days"], "delay_spread_80_days", pid, non_negative=True
        )
        model_sigma_l = _require_finite(
            qt_row["sigma_l_approx_days"], "sigma_l_approx_days", pid, non_negative=True
        )
        historical_sigma_l = _require_finite(
            tier_profile["delay_std_days"], "historical_delay_std_days", pid, non_negative=True
        )

        if lead_sigma == "historical":
            lead_time_std_days = historical_sigma_l
        else:
            lead_time_std_days = model_sigma_l

        arrival_lead_p10_days = _require_finite(
            max(expected_lead_days + delay_p10, 0.0),
            "arrival_lead_p10_days",
            pid,
            non_negative=True,
        )
        arrival_lead_p90_days = _require_finite(
            max(expected_lead_days + delay_p90, 0.0),
            "arrival_lead_p90_days",
            pid,
            non_negative=True,
        )

        forecasts[pid] = {
            "predicted_weekly_demand_kg": predicted_weekly_kg,
            "daily_demand_kg": round(daily_demand_kg, 4),
            "demand_std_kg": round(demand_std_kg, 4),
            "lead_time_days": round(lead_time_days, 4),
            "arrival_lead_days": round(arrival_lead_days, 4),
            "expected_lead_days": round(expected_lead_days, 4),
            "predicted_delay_days": round(predicted_delay_days, 4),
            "safety_lead_shift_days": round(safety_lead_shift_days, 4),
            "delay_p10": round(delay_p10, 4),
            "delay_p50": round(delay_p50, 4),
            "delay_p90": round(delay_p90, 4),
            "delay_spread_80_days": round(delay_spread_80_days, 4),
            "sigma_l_approx_days": round(model_sigma_l, 4),
            "historical_delay_std_days": round(historical_sigma_l, 4),
            "model_sigma_l_approx_days": round(model_sigma_l, 4),
            "lead_time_std_days": round(lead_time_std_days, 4),
            "lead_sigma_source": lead_sigma,
            "arrival_lead_p10_days": round(arrival_lead_p10_days, 4),
            "arrival_lead_p90_days": round(arrival_lead_p90_days, 4),
            "spike_expected": bool(dem_row["predicted_spike_flag"]),
            "forecast_method": str(dem_row.get("forecast_method", "trained_demand_model_v1")),
            "supplier_tier": effective_tier,
            "tier_overridden": bool(tier_by_part and pid in tier_by_part),
            "supplier_name": str(tier_profile["supplier_name"]),
            "borrowed_supply_data": bool(profile["borrowed"]),
        }

    return forecasts
