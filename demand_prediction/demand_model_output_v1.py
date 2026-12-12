from pathlib import Path
import joblib
import pandas as pd

# 1. Load the saved pipeline anchored to this script's folder
BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR / "demand_model_v1.joblib"
_MODEL = joblib.load(model_path)


def get_demand_predictions(
    weeks_df: pd.DataFrame, spike_ratio_threshold: float = 1.20
) -> pd.DataFrame:
    out = weeks_df.copy()

    week_dt = pd.to_datetime(out["week_start"])
    out["week_month"] = week_dt.dt.month
    out["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
    out["week_quarter"] = week_dt.dt.quarter

    preds = _MODEL.predict(out)
    out["predicted_weekly_demand_kg"] = preds.round(1)
    out["predicted_ratio_to_baseline"] = (
        out["predicted_weekly_demand_kg"] / out["weekly_baseline_kg"].replace(0, 1.0)
    ).round(2)
    out["predicted_spike_flag"] = (
        out["predicted_ratio_to_baseline"] >= spike_ratio_threshold
    ).astype(int)

    return out


if __name__ == "__main__":
    # 2. Sample upcoming weeks to test (matching weekly_chemical_demand_spikes.csv columns)
    upcoming_weeks = pd.DataFrame([
        {
            "week_start": "2026-03-09",
            "stream_id": "STREAM_1_RESIN",
            "warehouse_id": "WH_BULK_RESIN",
            "warehouse_cap_kg": 15000,
            "part_id": "EPX_BASE_101",
            "weekly_baseline_kg": 5800.0,
        },
        {
            "week_start": "2026-10-12",
            "stream_id": "STREAM_2_HARDENER",
            "warehouse_id": "WH_HAZMAT_HARD",
            "warehouse_cap_kg": 9000,
            "part_id": "HRD_AMN_201",
            "weekly_baseline_kg": 2100.0,
        },
        {
            "week_start": "2026-07-13",
            "stream_id": "STREAM_3_DILUENT",
            "warehouse_id": "WH_SOLVENT_DIL",
            "warehouse_cap_kg": 6000,
            "part_id": "DIL_RCT_301",
            "weekly_baseline_kg": 520.0,
        },
    ])

    result_df = get_demand_predictions(upcoming_weeks)

    print(
        result_df[[
            "week_start",
            "warehouse_id",
            "part_id",
            "weekly_baseline_kg",
            "predicted_weekly_demand_kg",
            "predicted_ratio_to_baseline",
            "predicted_spike_flag",
        ]]
    )

    # Optional: export for another script to read
    # result_df.to_csv(BASE_DIR / "demand_predictions.csv", index=False)