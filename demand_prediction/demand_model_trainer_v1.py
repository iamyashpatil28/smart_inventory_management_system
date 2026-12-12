from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Anchor paths to this script's folder
BASE_DIR = Path(__file__).resolve().parent

# data_importer
df = pd.read_csv(BASE_DIR / "weekly_chemical_demand_spikes.csv")
print(df.head())

# Calendar converter (from week_start)
week_dt = pd.to_datetime(df["week_start"])
df["week_month"] = week_dt.dt.month
df["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
df["week_quarter"] = week_dt.dt.quarter

# Target DATA
target_col = "weekly_demand_kg"

# COLUMNS (no lag features; excludes post-week realized columns to avoid leakage)
categorical_cols = [
    "stream_id",
    "warehouse_id",
    "part_id",
]
numeric_cols = [
    "warehouse_cap_kg",
    "weekly_baseline_kg",
    "week_month",
    "week_of_year",
    "week_quarter",
]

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
                min_samples_leaf=5,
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

print(f"Test MAE: {mae:.2f} kg")
print(f"Test R²: {r2:.3f}")

train_preds = model.predict(x_train)
print(
    f"Train MAE: {mean_absolute_error(y_train, train_preds):.2f} kg | Train"
    f" R²: {r2_score(y_train, train_preds):.3f}"
)

# Save trained model
model_path = BASE_DIR / "demand_model_v1.joblib"
joblib.dump(model, model_path)
print(f"Saved trained model to {model_path.name}")

import numpy as np

eval_df = clean_df.loc[x_test.index].copy()
eval_df["actual_kg"] = y_test
eval_df["pred_kg"] = preds
eval_df["abs_err_kg"] = (eval_df["actual_kg"] - eval_df["pred_kg"]).abs()
eval_df["sq_err"] = (eval_df["actual_kg"] - eval_df["pred_kg"]) ** 2
eval_df["pct_err"] = (
    eval_df["abs_err_kg"] / eval_df["actual_kg"].replace(0, np.nan)
) * 100.0

per_chemical = (
    eval_df.groupby(["part_id", "warehouse_id"])
    .agg(
        n_test=("actual_kg", "count"),
        mean_actual_kg=("actual_kg", "mean"),
        mae_kg=("abs_err_kg", "mean"),
        rmse_kg=("sq_err", lambda s: np.sqrt(s.mean())),
        mape_pct=("pct_err", "mean"),
    )
    .round(2)
)
per_chemical["mae_pct_of_mean"] = (
    per_chemical["mae_kg"] / per_chemical["mean_actual_kg"] * 100.0
).round(2)

print("\n=== Per-Chemical Test Error ===")
print(per_chemical)