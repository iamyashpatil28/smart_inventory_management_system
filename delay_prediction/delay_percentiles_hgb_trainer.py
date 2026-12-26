from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    r2_score,
    root_mean_squared_error,
)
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


def _build_preprocessor() -> ColumnTransformer:
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_COLS),
            ("num", num_pipe, NUMERIC_COLS),
        ]
    )


def delay_percentile_trainer(
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90),
    max_iter: int = 150,
    learning_rate: float = 0.05,
    max_depth: int = 8,
    min_samples_leaf: int = 10,
    random_state: int = 42,
    trim_quantiles: tuple[float, float] | None = (0.01, 0.99),
    date_format: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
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

    X_train = train_df[required_cols]
    y_train = train_df[TARGET_COL]
    X_test = test_df[required_cols]
    y_test = test_df[TARGET_COL]

    models = {}
    for q in quantiles:
        pipe = Pipeline(
            steps=[
                ("prep", _build_preprocessor()),
                (
                    "hgb",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q,
                        max_iter=max_iter,
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        models[q] = pipe

    raw_test = np.column_stack([models[q].predict(X_test) for q in quantiles])
    preds_test = np.sort(raw_test, axis=1)
    y_test_arr = y_test.to_numpy()

    quantile_metrics = {}
    for idx, q in enumerate(quantiles):
        loss = float(mean_pinball_loss(y_test_arr, preds_test[:, idx], alpha=q))
        cov = float((y_test_arr <= preds_test[:, idx]).mean())
        quantile_metrics[f"q{int(round(q * 100)):02d}"] = {
            "pinball_loss": round(loss, 4),
            "empirical_cdf": round(cov, 4),
        }
        print(f"q{int(round(q * 100)):02d} -> pinball={loss:.3f}, empirical_cdf={cov:.1%}")

    p_low, p_high = preds_test[:, 0], preds_test[:, -1]
    in_band = float(((y_test_arr >= p_low) & (y_test_arr <= p_high)).mean())
    avg_width = float((p_high - p_low).mean())

    mid_idx = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    mid_preds = preds_test[:, mid_idx]
    test_mae = float(mean_absolute_error(y_test_arr, mid_preds))
    test_rmse = float(root_mean_squared_error(y_test_arr, mid_preds))
    test_r2 = float(r2_score(y_test_arr, mid_preds)) if len(y_test_arr) >= 2 else float("nan")
    print(
        f"q{int(round(quantiles[mid_idx] * 100)):02d} point metrics -> "
        f"Test MAE: {test_mae:.3f} days | Test RMSE: {test_rmse:.3f} days | Test R²: {test_r2:.3f}"
    )
    print(
        f"p{int(round(quantiles[0] * 100)):02d}-p{int(round(quantiles[-1] * 100)):02d} "
        f"coverage: {in_band:.1%} | avg width: {avg_width:.2f} days"
    )

    bundle = {
        "quantiles": quantiles,
        "models": models,
        "feature_cols": required_cols,
        "trim_quantiles": trim_quantiles,
        "trim_bounds": [trim_low, trim_high] if trim_quantiles is not None else None,
    }

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dropped_missing_target_train": missing_target_train,
        "dropped_missing_target_test": missing_target_test,
        "trim_quantiles": trim_quantiles,
        "trim_bounds": [trim_low, trim_high] if trim_quantiles is not None else None,
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
        "test_r2": None if pd.isna(test_r2) else round(test_r2, 4),
        "band_coverage": round(in_band, 4),
        "avg_band_width_days": round(avg_width, 4),
        "quantiles": quantile_metrics,
    }

    return bundle, metrics


def save_bundle(bundle: dict[str, Any], out_path: Path | str) -> Path:
    """Save a trained model/quantile bundle to a .joblib file without overwriting other artifacts."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    print(f"Saved {path.name}")
    return path


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    df_train = pd.read_csv(base_dir / "delay_train_2025.csv")
    df_test = pd.read_csv(base_dir / "delay_test_2026.csv")

    train_max = pd.to_datetime(df_train["order_date"]).max()
    test_min = pd.to_datetime(df_test["order_date"]).min()
    if train_max > pd.Timestamp("2025-12-31"):
        raise ValueError(f"Quantile train file contains post-2025 order_date: {train_max.date()}")
    if test_min < pd.Timestamp("2026-01-01"):
        raise ValueError(f"Quantile test file contains pre-2026 order_date: {test_min.date()}")

    print(f"Train rows: {len(df_train)} ({df_train['order_date'].min()} .. {df_train['order_date'].max()})")
    print(f"Test  rows: {len(df_test)} ({df_test['order_date'].min()} .. {df_test['order_date'].max()})")

    bundle, metrics = delay_percentile_trainer(df_train, df_test)
    save_bundle(bundle, base_dir / "delay_percentiles_hgb.joblib")
    print("\n=== Quantile Delay Metrics (2025 Train -> 2026 Out-of-Time Test) ===")
    print(metrics)