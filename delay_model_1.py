import joblib
import pandas as pd

# 1. Load the saved pipeline
model = joblib.load("delay_model.joblib")

# 2. Prepare new data 

new_orders = pd.DataFrame({
    "order_date": ['2025-02-02', "2026-06-05", "2026-12-10"],
    "expected_delivery_days": [9, 7, 4],
    "supplier_id": ["C", "B", "A"],
})
dates = pd.to_datetime(new_orders["order_date"])
new_orders['order_day_of_week'] = dates.dt.dayofweek
new_orders['order_month'] = dates.dt.month
new_orders['is_weekend_order'] = (new_orders['order_day_of_week'] > 4).astype(int)

# 3. Predict delay (in days)
predicted_delays = model.predict(new_orders)
new_orders["predicted_delay_days"] = predicted_delays

print(new_orders)