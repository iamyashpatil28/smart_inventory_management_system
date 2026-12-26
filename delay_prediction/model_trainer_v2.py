from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_COLS = [
    "warehouse_id",
    "part_id",
    "supplier_name",
    "supplier_tier",
    "package_type",
]

NUMERIC_COLS = [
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

TARGET_COL = "delay_days"


def add_features(data: pd.DataFrame, date_format: str | None = None) -> pd.DataFrame:
    out = data.copy()
    if "order_date" not in out.columns:
        raise ValueError("Missing required column: 'order_date'")

    order_dt = pd.to_datetime(out["order_date"], format=date_format)
    out["order_day_of_week"] = order_dt.dt.day_of_week
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = (out["order_day_of_week"] >= 5).astype(int)

    if "is_late_week_order" not in out.columns:
        out["is_late_week_order"] = (out["order_day_of_week"] >= 3).astype(int)

    return out


def add_target(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    if TARGET_COL not in out.columns:
        if {"actual_lead_days", "expected_lead_days"} - set(out.columns):
            raise ValueError(
                "Need 'delay_days' or both 'actual_lead_days' and 'expected_lead_days'"
            )
        out[TARGET_COL] = out["actual_lead_days"] - out["expected_lead_days"]
    return out


def delay_model_trainer(
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    max_depth: int = 8,
    min_samples_leaf: int = 10,
    random_state: int = 42,
    trim_quantiles: tuple[float, float] | None = (0.01, 0.99),
    date_format: str | None = None,
) -> tuple[Pipeline, dict]:
    train_df = add_target(add_features(df, date_format=date_format))
    test_df = add_target(add_features(df_test, date_format=date_format))

    required_cols = CATEGORICAL_COLS + NUMERIC_COLS
    missing_train = set(required_cols) - set(train_df.columns)
    missing_test = set(required_cols) - set(test_df.columns)
    if missing_train or missing_test:
        raise ValueError(
            f"Missing feature columns — train: {sorted(missing_train)}, "
            f"test: {sorted(missing_test)}"
        )

    # Drop missing targets first so counts and quantile bounds are accurate
    missing_target_train = int(train_df[TARGET_COL].isna().sum())
    train_df = train_df.dropna(subset=[TARGET_COL]).copy()
    print(f"Train rows with missing target: {missing_target_train}")

    missing_target_test = int(test_df[TARGET_COL].isna().sum())
    test_df = test_df.dropna(subset=[TARGET_COL]).copy()
    print(f"Test rows with missing target: {missing_target_test}")

    if train_df.empty:
        raise ValueError("No training rows remaining after dropping missing targets.")
    if test_df.empty:
        raise ValueError("No test rows remaining after dropping missing targets.")

    trim_low, trim_high = None, None
    before_filter = len(train_df)

    # Exclude only values outside [p01, p99] on training data; keep test_df untouched
    if trim_quantiles is not None:
        q_low, q_high = trim_quantiles
        if not (0.0 < q_low < q_high < 1.0):
            raise ValueError("trim_quantiles must satisfy 0 < q_low < q_high < 1")

        low, high = train_df[TARGET_COL].quantile([q_low, q_high])
        trim_low, trim_high = float(low), float(high)
        train_df = train_df[train_df[TARGET_COL].between(low, high)].copy()
        print(f"Kept {len(train_df)}/{before_filter} rows in [{low:.2f}, {high:.2f}]")

        if train_df.empty:
            raise ValueError(
                "Training set became empty after quantile trimming; "
                "widen or disable trim_quantiles."
            )

    x_train = train_df[required_cols]
    y_train = train_df[TARGET_COL]
    x_test = test_df[required_cols]
    y_test = test_df[TARGET_COL]

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    prep = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_COLS),
            ("num", num_pipe, NUMERIC_COLS),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", prep),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)

    dummy = DummyRegressor(strategy="median").fit(x_train, y_train)
    dummy_preds = dummy.predict(x_test)

    preds = model.predict(x_test)
    train_preds = model.predict(x_train)

    baseline_mae = float(mean_absolute_error(y_test, dummy_preds))
    baseline_rmse = float(root_mean_squared_error(y_test, dummy_preds))
    test_mae = float(mean_absolute_error(y_test, preds))
    test_rmse = float(root_mean_squared_error(y_test, preds))
    test_r2 = float(r2_score(y_test, preds)) if len(y_test) >= 2 else float("nan")
    train_mae = float(mean_absolute_error(y_train, train_preds))
    train_rmse = float(root_mean_squared_error(y_train, train_preds))
    train_r2 = float(r2_score(y_train, train_preds)) if len(y_train) >= 2 else float("nan")

    print(
        f"Baseline (train median) Test MAE: {baseline_mae:.2f} days | "
        f"Test RMSE: {baseline_rmse:.2f} days"
    )
    print(f"Test MAE: {test_mae:.2f} days | Test RMSE: {test_rmse:.2f} days | Test R²: {test_r2:.3f}")
    print(
        f"Train MAE: {train_mae:.3f} days | Train RMSE: {train_rmse:.3f} days | "
        f"Train R²: {train_r2:.3f}"
    )

    metrics = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "dropped_missing_target_train": missing_target_train,
        "dropped_missing_target_test": missing_target_test,
        "trim_quantiles": trim_quantiles,
        "trim_bounds": [trim_low, trim_high] if trim_quantiles is not None else None,
        "baseline_test_mae": round(baseline_mae, 4),
        "baseline_test_rmse": round(baseline_rmse, 4),
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
        "test_r2": None if pd.isna(test_r2) else round(test_r2, 4),
        "train_mae": round(train_mae, 4),
        "train_rmse": round(train_rmse, 4),
        "train_r2": None if pd.isna(train_r2) else round(train_r2, 4),
    }

    return model, metrics


def save_model(model, location: Path | str) -> Path:
    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    df_train = pd.read_csv(base_dir / "delay_train_2025.csv")
    df_test = pd.read_csv(base_dir / "delay_test_2026.csv")

    train_max = pd.to_datetime(df_train["order_date"]).max()
    test_min = pd.to_datetime(df_test["order_date"]).min()
    if train_max > pd.Timestamp("2025-12-31"):
        raise ValueError(f"Delay train file contains post-2025 order_date: {train_max.date()}")
    if test_min < pd.Timestamp("2026-01-01"):
        raise ValueError(f"Delay test file contains pre-2026 order_date: {test_min.date()}")

    print(f"Train rows: {len(df_train)} ({df_train['order_date'].min()} .. {df_train['order_date'].max()})")
    print(f"Test  rows: {len(df_test)} ({df_test['order_date'].min()} .. {df_test['order_date'].max()})")

    model, metrics = delay_model_trainer(df_train, df_test)
    out_path = save_model(model, base_dir / "delay_model_v2.joblib")
    print(f"Saved {out_path.name}")

    # Persist training-only supplier lookup artifact (no 2026 rows touched).
    repo_root = str(base_dir.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import context_builder

    profiles = context_builder.build_supply_profiles(df_train)
    profiles_path = base_dir / "artifacts" / "supply_profiles_v1_2025.json"
    context_builder.save_supply_profiles(
        profiles,
        profiles_path,
        metadata={
            "version": "v1_2025",
            "source_csv": "delay_train_2025.csv",
            "n_rows": int(len(df_train)),
            "data_min_order_date": str(df_train["order_date"].min()),
            "data_max_order_date": str(df_train["order_date"].max()),
            "data_max_actual_arrival_date": str(df_train["actual_arrival_date"].max()),
            "trim_bounds": metrics["trim_bounds"],
        },
    )
    print(f"Saved lookup artifact {profiles_path.relative_to(base_dir.parent)}")
    print("\n=== Point Delay Metrics (2025 Train -> 2026 Out-of-Time Test) ===")
    print(metrics)