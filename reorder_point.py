"""
BLOCK 1 — REORDER POINT

Purpose:
    Decide WHEN a product should be reordered.

Inputs:
    Daily demand and its variation, expected supplier lead time and its
    variation, plus the service-level factor z.

Outputs:
    A tuple containing (reorder_point_kg, safety_stock_kg).
"""
import math


def reorder_point(daily_demand, demand_std, lead_time, lead_time_std, z=1.65):
    # Expected demand while we wait for the supplier to deliver.
    demand_during_lead_time = daily_demand * lead_time

    # Safety stock protects against demand and lead-time uncertainty.
    uncertainty = math.sqrt(
        lead_time * demand_std**2
        + daily_demand**2 * lead_time_std**2
    )
    safety_stock = z * uncertainty

    # Reorder when stock position reaches this threshold.
    reorder_point_kg = round(demand_during_lead_time + safety_stock)
    return reorder_point_kg, round(safety_stock)
