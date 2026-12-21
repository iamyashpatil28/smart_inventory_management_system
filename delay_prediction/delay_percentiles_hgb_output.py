from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
bundle = joblib.load(BASE_DIR / "delay_percentiles_hgb.joblib")


def add_delay_percentiles(orders_df: pd.DataFrame) -> pd.DataFrame:

    out = orders_df.copy()
    order_dt = pd.to_datetime(out["order_date"])
    out["order_day_of_week"] = order_dt.dt.day_of_week
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = (out["order_day_of_week"] >= 5).astype(int)

    # Block C: Run all 3 quantile pipelines & enforce ordering
    X = out[bundle["feature_cols"]]
    raw = np.column_stack([bundle["models"][q].predict(X) for q in bundle["quantiles"]])
    sorted_q = np.sort(raw, axis=1)

    # Block D: Attach bounds, spread, and normal-approx uncertainty
    out["delay_p10"] = np.round(sorted_q[:, 0], 2)
    out["delay_p50"] = np.round(sorted_q[:, 1], 2)
    out["delay_p90"] = np.round(sorted_q[:, 2], 2)
    out["delay_spread_80"] = np.round(out["delay_p90"] - out["delay_p10"], 2)
    out["sigma_L_approx"] = np.round(out["delay_spread_80"] / 2.56, 2)

    out = out[["order_date","supplier_name","warehouse_id","expected_lead_days","delay_p10","delay_p90","delay_spread_80","sigma_L_approx"]].copy()
    return out