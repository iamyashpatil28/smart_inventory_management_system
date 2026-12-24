"""
DEMAND FORECAST ADAPTER

Purpose:
    Return a weekly demand estimate for each product.

Model behaviour:
    If demand_spike_model.joblib exists, use its prediction.
    If the model file is absent, return weekly baseline X and label the result
    as a fallback. This fallback is NOT an ML prediction and does not predict
    demand spikes.
"""
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "demand_spike_model.joblib"
_MODEL = None
_MODEL_CHECKED = False


def _load_model():
    # Load the model at most once during this Python process.
    global _MODEL, _MODEL_CHECKED
    if _MODEL_CHECKED:
        return _MODEL

    _MODEL_CHECKED = True
    if not MODEL_PATH.exists():
        _MODEL = None
        return None

    try:
        import joblib
        _MODEL = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load demand model at {MODEL_PATH}: {exc}") from exc
    return _MODEL


def get_demand_predictions(weeks_df: pd.DataFrame, spike_ratio_threshold: float = 1.20):
    """Return weekly demand, a ratio-to-baseline and a predicted spike flag."""
    required = {
        "week_start", "stream_id", "warehouse_id", "warehouse_cap_kg",
        "part_id", "part_name", "weekly_baseline_kg",
    }
    missing = required.difference(weeks_df.columns)
    if missing:
        raise ValueError(f"Demand forecast input is missing: {sorted(missing)}")
    if weeks_df.empty:
        raise ValueError("Demand forecast input contains no products.")

    out = weeks_df.copy()

    # These calendar features are included in the input if the trained model exists.
    week_dt = pd.to_datetime(out["week_start"], errors="raise")
    out["week_month"] = week_dt.dt.month
    out["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
    out["week_quarter"] = week_dt.dt.quarter

    model = _load_model()
    if model is not None:
        predicted = model.predict(out)
        out["forecast_method"] = "trained_demand_model_v1"
    else:
        # Transparent degraded mode: use baseline X, without claiming an ML result.
        predicted = pd.to_numeric(out["weekly_baseline_kg"], errors="raise")
        out["forecast_method"] = "baseline_fallback_missing_demand_model"

    out["predicted_weekly_demand_kg"] = (
        pd.Series(predicted, index=out.index).astype(float).round(1)
    )
    baseline = pd.to_numeric(
        out["weekly_baseline_kg"], errors="raise"
    ).replace(0, 1.0)
    out["predicted_ratio_to_baseline"] = (
        out["predicted_weekly_demand_kg"] / baseline
    ).round(2)

    # A spike flag is created only when the estimated ratio reaches the threshold.
    out["predicted_spike_flag"] = (
        out["predicted_ratio_to_baseline"] >= spike_ratio_threshold
    ).astype(int)
    return out


if __name__ == "__main__":
    # Small example to show the columns returned by the adapter.
    example = pd.DataFrame([{
        "week_start": "2026-12-28",
        "stream_id": "STREAM_1_RESIN",
        "warehouse_id": "WH_BULK_RESIN",
        "warehouse_cap_kg": 15000,
        "part_id": "EPX_BASE_101",
        "part_name": "Bisphenol-A Epoxy Base Resin",
        "weekly_baseline_kg": 5000.0,
    }])
    result = get_demand_predictions(example)
    print(result[[
        "week_start", "part_id", "predicted_weekly_demand_kg",
        "predicted_ratio_to_baseline", "predicted_spike_flag", "forecast_method",
    ]])
