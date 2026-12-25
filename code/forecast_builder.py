"""
FORECAST BUILDER

Purpose:
    Combine the demand forecast and supplier profile into one forecast record
    for each product. The daily loop uses these records for reorder calculations
    and delivery-date projections.

Important:
    delay_p10 and delay_p90 remain signed fractional day estimates. Arrival
    lead times are derived from expected lead time plus each signed estimate.
"""
import math
import pandas as pd

from .product_id_mapping import UNKNOWN_WAREHOUSE


def build_forecasts(today, products, limits, demand_predictions_df,
                    supply_profiles, get_delay_predictions, supplier_tier="Primary"):
    """Build one combined demand/supplier forecast dictionary per product."""
    rows = []

    # Create model-input rows using the supplier profile selected for each product.
    for product in products:
        profile = supply_profiles[product["part_id"]]
        tier_profile = profile["tiers"][supplier_tier]
        typical_order_kg = profile["typical_order_kg"]
        rows.append({
            "part_id": profile["delay_part_id"],
            "warehouse_id": UNKNOWN_WAREHOUSE,
            "supplier_name": tier_profile["supplier_name"],
            "supplier_tier": supplier_tier,
            "package_type": profile["package_type"],
            "package_count": typical_order_kg / profile["pack_kg"],
            "unit_weight_kg": profile["pack_kg"],
            "order_qty_kg": typical_order_kg,
            "warehouse_cap_kg": product["warehouse_cap_kg"],
            "shelf_life_days": profile["shelf_life_days"],
            "expected_lead_days": tier_profile["expected_lead_days"],
            "order_date": str(today),
            "is_late_week_order": int(today.weekday() >= 3),
            "_part_id": product["part_id"],
        })

    # The delay model expects the older supplier-history IDs; restore master IDs
    # as the index so each result can be matched to its current product.
    delay_df = get_delay_predictions(pd.DataFrame(rows)).set_index("_part_id")
    weekly_std = limits.set_index("part_id")["weekly_demand_std_kg"]
    demand_by_part = demand_predictions_df.set_index("part_id")

    forecasts = {}
    for product in products:
        part_id = product["part_id"]
        delay_prediction = delay_df.loc[part_id]
        tier_profile = supply_profiles[part_id]["tiers"][supplier_tier]

        expected_lead_days = float(tier_profile["expected_lead_days"])
        delay_p10 = float(tier_profile["delay_p10"])
        delay_p90 = float(tier_profile["delay_p90"])
        if delay_p10 > delay_p90:
            raise ValueError(
                f"Invalid delay percentiles for {part_id}: "
                "delay_p10 must be <= delay_p90."
            )

        # Preserve signed delay values. Clamp only the derived total arrival lead.
        arrival_lead_p10_days = max(expected_lead_days + delay_p10, 0.0)
        arrival_lead_p90_days = max(expected_lead_days + delay_p90, 0.0)

        forecasts[part_id] = {
            "daily_demand_kg": (
                demand_by_part.loc[part_id, "predicted_weekly_demand_kg"] / 7
            ),
            "demand_std_kg": weekly_std[part_id] / math.sqrt(7),
            "lead_time_days": (
                delay_prediction["expected_lead_days"]
                + delay_prediction["safety_lead_shift_days"]
            ),
            "arrival_lead_days": (
                delay_prediction["expected_lead_days"]
                + delay_prediction["predicted_delay_days"]
            ),
            "expected_lead_days": expected_lead_days,
            "predicted_delay_days": float(delay_prediction["predicted_delay_days"]),
            "delay_p10": delay_p10,
            "delay_p90": delay_p90,
            "delay_spread_80_days": float(tier_profile["delay_spread_80_days"]),
            "sigma_l_approx_days": float(tier_profile["sigma_l_approx_days"]),
            "arrival_lead_p10_days": arrival_lead_p10_days,
            "arrival_lead_p90_days": arrival_lead_p90_days,
            "lead_time_std_days": tier_profile["delay_std_days"],
            "spike_expected": bool(
                demand_by_part.loc[part_id, "predicted_spike_flag"]
            ),
            "supplier_tier": supplier_tier,
        }
    return forecasts
