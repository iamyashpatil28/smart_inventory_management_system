import pandas as pd
from demand_model_output_v1 import get_demand_predictions

new_weeks = pd.DataFrame([
    {
        "week_start": "2026-03-09",  # March (peak fiscal year-end month + bulk resin)
        "stream_id": "STREAM_1_RESIN",
        "warehouse_id": "WH_BULK_RESIN",
        "warehouse_cap_kg": 15000,
        "part_id": "EPX_BASE_101",
        "weekly_baseline_kg": 5800.0,
    },
    {
        "week_start": "2026-10-12",  # October (peak Q4 month + hardener stream)
        "stream_id": "STREAM_2_HARDENER",
        "warehouse_id": "WH_HAZMAT_HARD",
        "warehouse_cap_kg": 9000,
        "part_id": "HRD_AMN_201",
        "weekly_baseline_kg": 2100.0,
    },
    {
        "week_start": "2026-07-13",  # July (monsoon month + solvent diluent stream)
        "stream_id": "STREAM_3_DILUENT",
        "warehouse_id": "WH_SOLVENT_DIL",
        "warehouse_cap_kg": 6000,
        "part_id": "DIL_RCT_301",
        "weekly_baseline_kg": 520.0,
    },
])

result_df = get_demand_predictions(new_weeks)
print(result_df)