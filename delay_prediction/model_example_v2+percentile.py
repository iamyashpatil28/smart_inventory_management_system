import pandas as pd
from model_output_v2 import get_delay_predictions
from delay_percentiles_hgb_output import add_delay_percentiles

new_orders = pd.DataFrame([
    {
        "order_date": "2026-03-11",  # Wednesday (peak fiscal year-end month)
        "is_late_week_order": 0,
        "warehouse_id": "WH_BULK_RESIN",
        "part_id": "EPX_BASE_101",
        "supplier_name": "Huntsman ChemCorp",
        "supplier_tier": "PRIMARY",
        "package_type": "1000kg_IBC",
        "package_count": 4,
        "unit_weight_kg": 1000,
        "order_qty_kg": 4000,
        "warehouse_cap_kg": 15000,
        "shelf_life_days": 365,
        "expected_lead_days": 5.0,
    },
    {
        "order_date": "2026-10-16",  # Friday (late-week + peak Q4 month + backup supplier)
        "is_late_week_order": 1,
        "warehouse_id": "WH_HAZMAT_HARD",
        "part_id": "HRD_AMN_201",
        "supplier_name": "Cardolite Bio-Hardeners",
        "supplier_tier": "BACKUP",
        "package_type": "200kg_Drum",
        "package_count": 5,
        "unit_weight_kg": 200,
        "order_qty_kg": 1000,
        "warehouse_cap_kg": 9000,
        "shelf_life_days": 180,
        "expected_lead_days": 11.0,
    },
    {
        "order_date": "2026-07-18",  # Saturday (weekend order + monsoon month + primary diluent)
        "is_late_week_order": 1,
        "warehouse_id": "WH_SOLVENT_DIL",
        "part_id": "DIL_RCT_301",
        "supplier_name": "Aditya Birla Epoxy",
        "supplier_tier": "PRIMARY",
        "package_type": "200kg_Drum",
        "package_count": 6,
        "unit_weight_kg": 200,
        "order_qty_kg": 1200,
        "warehouse_cap_kg": 6000,
        "shelf_life_days": 180,
        "expected_lead_days": 4.0,
    },
])

result_df1 = get_delay_predictions(new_orders)
result_df2 = add_delay_percentiles(new_orders)
print("-"*140)
print(result_df1)
print("-"*140)
print(result_df2)
print("-"*140)
