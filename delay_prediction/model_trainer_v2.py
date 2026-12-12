import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path

# data_importer
BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "data_v2.csv"
df = pd.read_csv(csv_path)
print(df.head())

# Calender converter
order_dt = pd.to_datetime(df["order_date"])
df["order_day_of_week"] = order_dt.dt.day_of_week
df["order_month"] = order_dt.dt.month
df["is_weekend_order"] = (df["order_day_of_week"] >= 5).astype(int)

# Target DATA
if "delay_days" not in df.columns:
  df["delay_days"] = df["actual_lead_days"] - df["expected_lead_days"]

#Removing Impossible to predict Extreme cases
df = df[df["delay_days"]<=6].copy()

# COLUMNS
categorical_cols = [
    "warehouse_id",
    "part_id",
    "supplier_name",
    "supplier_tier",
    "package_type",
]
numeric_cols = [
    "order_day_of_week",
    "is_late_week_order",
    "order_month",
    "package_count",
    "unit_weight_kg",
    "order_qty_kg",
    "warehouse_cap_kg",
    "shelf_life_days",
    "expected_lead_days",
    "is_weekend_order",
]

target_col = "delay_days"

cat_present = [c for c in categorical_cols if c in df.columns]
num_present = [c for c in numeric_cols if c in df.columns]
clean_df = df[cat_present + num_present + [target_col]].dropna().copy()

x = clean_df[cat_present + num_present]
y = clean_df[target_col]

# 80% training and 20% testing
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
)

# Build preprocessing + Random Forest pipeline
transformers = []
if cat_present:
  transformers.append(
      ("cat", OneHotEncoder(handle_unknown="ignore"), cat_present)
  )

transformers.append(("num", "passthrough", num_present))

# Adding everything inside the pipeline
model = Pipeline(
    steps=[
        ("prep", ColumnTransformer(transformers=transformers)),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# training
model.fit(x_train, y_train)
preds = model.predict(x_test)

# testing
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Test MAE: {mae:.2f} days")
print(f"Test R²: {r2:.3f}")

train_preds = model.predict(x_train)
print(
    f"Train MAE: {mean_absolute_error(y_train, train_preds):.3f} days | Train"
    f" R²: {r2_score(y_train, train_preds):.3f}"
)

# Save trained model
joblib.dump(model, "delay_model_v2.joblib")
print("Saved trained model to delay_model_v2.joblib")