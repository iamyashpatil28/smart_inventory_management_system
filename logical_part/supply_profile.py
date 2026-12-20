"""Per-part supply facts taken from the delay data (replaces the old placeholders)."""
import pandas as pd
from id_alignment import PART_ID_MAP, BORROWED_PARTS


def build_supply_profiles(delay_df, part_id_map=PART_ID_MAP):
    """Returns {part_id (demand-CSV id): profile dict}."""
    by_delay_id = {}
    for delay_part_id, g in delay_df.groupby("part_id"):
        tiers = {}
        for tier, gt in g.groupby("supplier_tier"):
            tiers[tier] = {
                "supplier_name": gt["supplier_name"].mode().iloc[0],
                "expected_lead_days": float(gt["expected_lead_days"].mean()),
                "delay_mean_days": float(gt["delay_days"].mean()),
                "delay_std_days": float(gt["delay_days"].std()),   # becomes lead_time_std_days
                "orders": int(len(gt)),
            }
        by_delay_id[delay_part_id] = {
            "delay_part_id": delay_part_id,
            "shelf_life_days": int(g["shelf_life_days"].iloc[0]),
            "pack_kg": float(g["unit_weight_kg"].iloc[0]),
            "package_type": g["package_type"].iloc[0],
            "moq_kg": float(g["order_qty_kg"].min()),
            "typical_order_kg": float(g["order_qty_kg"].median()),
            "tiers": tiers,
        }
    profiles = {}
    for part_id, delay_part_id in part_id_map.items():
        profile = dict(by_delay_id[delay_part_id])
        profile["borrowed"] = part_id in BORROWED_PARTS
        profiles[part_id] = profile
    return profiles
