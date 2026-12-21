from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
_MODEL = joblib.load(BASE_DIR / "delay_model_v2.joblib")


def get_delay_predictions(orders_df: pd.DataFrame, deadband_days: float = 0.75) -> pd.DataFrame:
    out = orders_df.copy()
    order_dt = pd.to_datetime(out["order_date"])
    out["order_day_of_week"] = order_dt.dt.day_of_week
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = (out["order_day_of_week"] >= 5).astype(int)

    preds = _MODEL.predict(out)
    out["predicted_delay_days"] = preds.round(2)
    out["safety_lead_shift_days"] = (
        out["predicted_delay_days"].where(out["predicted_delay_days"] >= deadband_days, 0.0).round(2)
    )

    out = out[["order_date","supplier_name","warehouse_id","expected_lead_days","predicted_delay_days","safety_lead_shift_days"]].copy()
    return out