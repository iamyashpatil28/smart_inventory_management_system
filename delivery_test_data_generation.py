import numpy as np
import pandas as pd

#Seed
rng = np.random.default_rng(42)

#amount to generate
n_rows = 500

#order_date generation
order_dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(
    rng.integers(0, 365, size=n_rows), unit="D")

#expected delivery days
expected_delivery_days = rng.integers(2, 11, size=n_rows)

#weekend lag
weekday = order_dates.dayofweek
weekend_lag = (weekday > 3 ).astype(int) * rng.integers(0,3, size = n_rows)

#Random
random_offset = rng.integers(-2, 4, size=n_rows)

#month variation

months = order_dates.month
month_lag = np.zeros(n_rows, dtype=int)

spike_months = np.isin(months, [3, 5, 10, 11])
dip_months = np.isin(months, [7, 8, 12])

month_lag[spike_months] = rng.integers(0, 3, size=spike_months.sum())
month_lag[dip_months] = rng.integers(-1, 1, size=dip_months.sum())

actual_delivery_days = np.maximum(1, expected_delivery_days + weekend_lag + random_offset + month_lag)

df = pd.DataFrame({
    "order_date": order_dates.strftime("%Y-%m-%d"),
    "expected_delivery_days": expected_delivery_days,
    "actual_delivery_days": actual_delivery_days,
})

df.to_csv("proof_of_concept_data", index=False)

print(f"Saved {n_rows} rows to proof_of_concept_data.csv")
print(df.head(10))