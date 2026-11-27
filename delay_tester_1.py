import pandas as pd

#data_importer
df = pd.read_csv("proof_of_concept_data.csv")
print(df.head())

#Calender converter
order_dt = pd.to_datetime(df["order_date"])
df["order_day_of_week"] = order_dt.dt.dayofweek
df["order_month"] = order_dt.dt.month
df["is_weekend_order"] = (df["order_day_of_week"] >= 5).astype(int)

#Target DATA
if "delay_days" not in df.columns:
  df["delay_days"] = df["actual_lead_days"] - df["expected_lead_days"]

#COLUMNS
categorical_cols = ["supplier_id", "warehouse_id", "part_id"]
numeric_cols = [
    "expected_lead_days",
    "order_qty",
    "shelf_life_days",
    "order_day_of_week",
    "order_month",
    "is_weekend_order",]

target_col = "delay_days"

cat_present = [c for c in categorical_cols if c in df.columns]
num_present = [c for c in numeric_cols if c in df.columns]
clean_df = df[cat_present + num_present + [target_col]].dropna().copy()

X = clean_df[cat_present + num_present]
y = clean_df[target_col]

#80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42