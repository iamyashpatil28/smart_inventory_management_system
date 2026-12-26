from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DEMAND_CATEGORICAL_COLS = [
    "stream_id",
    "warehouse_id",
    "part_id",
]

DEMAND_NUMERIC_COLS = [
    "warehouse_cap_kg",
    "weekly_baseline_kg",
    "week_month",
    "week_of_year",
    "week_quarter",
]

DEMAND_TARGET_COL = "weekly_demand_kg"


def add_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "week_start" not in out.columns:
        raise ValueError("Missing required column: 'week_start'")

    week_dt = pd.to_datetime(out["week_start"])
    out["week_month"] = week_dt.dt.month
    out["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
    out["week_quarter"] = week_dt.dt.quarter
    return out


def train_demand_model(
    df: pd.DataFrame,
    df_test: pd.DataFrame | None = None,
    test_size: float = 0.2,
    n_estimators: int = 200,
    max_depth: int | None = 8,
    min_samples_leaf: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Train a Random Forest weekly demand regressor and return (model, metrics, per_chemical_df)."""
    cat_cols = DEMAND_CATEGORICAL_COLS
    num_cols = DEMAND_NUMERIC_COLS
    target_col = DEMAND_TARGET_COL

    if df_test is None:
        prep_df = add_demand_features(df)
        cat_present = [c for c in cat_cols if c in prep_df.columns]
        num_present = [c for c in num_cols if c in prep_df.columns]
        feature_cols = cat_present + num_present

        clean_df = prep_df[feature_cols + [target_col]].dropna().copy()
        if clean_df.empty:
            raise ValueError("No rows remaining after dropping missing values.")

        x_train, x_test, y_train, y_test = train_test_split(
            clean_df[feature_cols],
            clean_df[target_col],
            test_size=test_size,
            random_state=random_state,
        )
        test_meta = clean_df.loc[x_test.index, [c for c in ["part_id", "warehouse_id"] if c in clean_df.columns]].copy()
    else:
        train_df = add_demand_features(df)
        test_df_prep = add_demand_features(df_test)

        cat_present = [c for c in cat_cols if c in train_df.columns and c in test_df_prep.columns]
        num_present = [c for c in num_cols if c in train_df.columns and c in test_df_prep.columns]
        feature_cols = cat_present + num_present

        clean_train = train_df[feature_cols + [target_col]].dropna().copy()
        clean_test = test_df_prep[feature_cols + [target_col]].dropna().copy()
        if clean_train.empty or clean_test.empty:
            raise ValueError("Train or test set is empty after dropping missing values.")

        x_train, y_train = clean_train[feature_cols], clean_train[target_col]
        x_test, y_test = clean_test[feature_cols], clean_test[target_col]
        test_meta = clean_test[[c for c in ["part_id", "warehouse_id"] if c in clean_test.columns]].copy()

    transformers = []
    if cat_present:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_present)
        )
    transformers.append(("num", "passthrough", num_present))

    model = Pipeline(
        steps=[
            ("prep", ColumnTransformer(transformers=transformers)),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    train_preds = model.predict(x_train)

    test_mae = float(mean_absolute_error(y_test, preds))
    test_r2 = float(r2_score(y_test, preds))
    train_mae = float(mean_absolute_error(y_train, train_preds))
    train_r2 = float(r2_score(y_train, train_preds))

    print(f"Test MAE: {test_mae:.2f} kg")
    print(f"Test R²: {test_r2:.3f}")
    print(f"Train MAE: {train_mae:.3f} kg | Train R²: {train_r2:.3f}")

    eval_df = test_meta.copy()
    eval_df["actual_kg"] = y_test.to_numpy()
    eval_df["pred_kg"] = preds
    eval_df["abs_err_kg"] = (eval_df["actual_kg"] - eval_df["pred_kg"]).abs()
    eval_df["sq_err"] = (eval_df["actual_kg"] - eval_df["pred_kg"]) ** 2
    eval_df["pct_err"] = (
        eval_df["abs_err_kg"] / eval_df["actual_kg"].replace(0, np.nan)
    ) * 100.0

    group_cols = [c for c in ["part_id", "warehouse_id"] if c in eval_df.columns]
    if group_cols:
        per_chemical = (
            eval_df.groupby(group_cols)
            .agg(
                n_test=("actual_kg", "count"),
                mean_actual_kg=("actual_kg", "mean"),
                mae_kg=("abs_err_kg", "mean"),
                rmse_kg=("sq_err", lambda s: float(np.sqrt(s.mean()))),
                mape_pct=("pct_err", "mean"),
            )
            .round(2)
        )
        per_chemical["mae_pct_of_mean"] = (
            per_chemical["mae_kg"] / per_chemical["mean_actual_kg"].replace(0, np.nan) * 100.0
        ).round(2)
    else:
        per_chemical = pd.DataFrame()

    metrics = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "feature_cols": feature_cols,
        "test_mae_kg": round(test_mae, 4),
        "test_r2": round(test_r2, 4),
        "train_mae_kg": round(train_mae, 4),
        "train_r2": round(train_r2, 4),
    }

    return model, metrics, per_chemical


def save_demand_model(model: Pipeline, out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved trained model to {path.name}")
    return path


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    train_path = base_dir / "weekly_demand_train_2025.csv"
    test_path = base_dir / "weekly_demand_test_2026.csv"
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    train_max = pd.to_datetime(df_train["week_start"]).max()
    test_min = pd.to_datetime(df_test["week_start"]).min()
    if train_max > pd.Timestamp("2025-12-31"):
        raise ValueError(f"Demand train file contains post-2025 week_start: {train_max.date()}")
    if test_min < pd.Timestamp("2025-12-29"):
        raise ValueError(f"Demand test file contains unexpected pre-2026 week_start: {test_min.date()}")

    print(f"Train rows: {len(df_train)} ({df_train['week_start'].min()} .. {df_train['week_start'].max()})")
    print(f"Test  rows: {len(df_test)} ({df_test['week_start'].min()} .. {df_test['week_start'].max()})")

    model, metrics, per_chemical = train_demand_model(df_train, df_test=df_test)
    save_demand_model(model, base_dir / "demand_model_v1.joblib")

    print("\n=== Demand Metrics (2025 Train -> 2026 Out-of-Time Test) ===")
    print(metrics)
    print("\n=== Per-Chemical 2026 Test Error ===")
    print(per_chemical)