"""
Combines the DEMAND model and the DELAY model into the `forecasts` dict the daily loop uses.

lead_time_days      = expected lead + safety_lead_shift_days   -> reorder point (Block 1/2)
arrival_lead_days   = expected lead + predicted_delay_days     -> arrival date for the space check (Block 5)
                      (signed, so an EARLY prediction would show up here)
lead_time_std_days  = std of past delays for that supplier tier (measured, not a guess)
"""
import math
import pandas as pd
from id_alignment import UNKNOWN_WAREHOUSE


def build_forecasts(today, products, limits, demand_predictions_df,
                    supply_profiles, get_delay_predictions, supplier_tier="Primary"):
    """
    demand_predictions_df : output of get_demand_predictions(), one row per part_id (coming week)
    get_delay_predictions : the function from model_output_v2.py
    supplier_tier         : which supplier the next order goes to ("Primary" or "Backup")
    """
    # 1. one row per part, shaped exactly like the delay model's input
    rows = []
    for p in products:
        prof = supply_profiles[p["part_id"]]
        tier = prof["tiers"][supplier_tier]
        qty_kg = prof["typical_order_kg"]            # real order size is not known yet
        rows.append({
            "part_id": prof["delay_part_id"],        # id the model was trained with
            "warehouse_id": UNKNOWN_WAREHOUSE,
            "supplier_name": tier["supplier_name"],
            "supplier_tier": supplier_tier,
            "package_type": prof["package_type"],
            "package_count": qty_kg / prof["pack_kg"],
            "unit_weight_kg": prof["pack_kg"],
            "order_qty_kg": qty_kg,
            "warehouse_cap_kg": p["warehouse_cap_kg"],
            "shelf_life_days": prof["shelf_life_days"],
            "expected_lead_days": tier["expected_lead_days"],
            "order_date": str(today),
            "is_late_week_order": int(today.weekday() >= 3),   # data: Thu/Fri orders = 1
            "_part_id": p["part_id"],
        })
    delay_df = get_delay_predictions(pd.DataFrame(rows)).set_index("_part_id")

    # 2. demand side
    weekly_std = limits.set_index("part_id")["weekly_demand_std_kg"]
    demand_by_part = demand_predictions_df.set_index("part_id")

    forecasts = {}
    for p in products:
        part_id = p["part_id"]
        d = delay_df.loc[part_id]
        tier = supply_profiles[part_id]["tiers"][supplier_tier]
        forecasts[part_id] = {
            "daily_demand_kg": demand_by_part.loc[part_id, "predicted_weekly_demand_kg"] / 7,
            "demand_std_kg": weekly_std[part_id] / math.sqrt(7),
            "lead_time_days": d["expected_lead_days"] + d["safety_lead_shift_days"],
            "arrival_lead_days": d["expected_lead_days"] + d["predicted_delay_days"],
            "lead_time_std_days": tier["delay_std_days"],
            "spike_expected": bool(demand_by_part.loc[part_id, "predicted_spike_flag"]),
            "supplier_tier": supplier_tier,
        }
    return forecasts
