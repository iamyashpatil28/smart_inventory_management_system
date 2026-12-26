"""Stage 3 — ML Inference.

Lazy-loads:
  - demand_prediction/demand_model_v1.joblib
  - delay_prediction/delay_model_v2.joblib
  - delay_prediction/delay_percentiles_hgb.joblib

Guaranteed zero import-time I/O (does NOT import existing model_output scripts
that call joblib.load at module import time). All inference wrappers preserve
exact DataFrame index alignment and carry through `_part_id` when supplied.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DEMAND_MODEL_PATH = BASE_DIR / "demand_prediction" / "demand_model_v1.joblib"
DEFAULT_DELAY_MODEL_PATH = BASE_DIR / "delay_prediction" / "delay_model_v2.joblib"
DEFAULT_QUANTILE_BUNDLE_PATH = (
    BASE_DIR / "delay_prediction" / "delay_percentiles_hgb.joblib"
)

DEMAND_REQUIRED_COLS = frozenset({
    "week_start",
    "stream_id",
    "warehouse_id",
    "warehouse_cap_kg",
    "part_id",
    "weekly_baseline_kg",
})

DELAY_REQUIRED_COLS = frozenset({
    "order_date",
    "part_id",
    "warehouse_id",
    "supplier_name",
    "supplier_tier",
    "package_type",
    "package_count",
    "unit_weight_kg",
    "order_qty_kg",
    "warehouse_cap_kg",
    "shelf_life_days",
    "expected_lead_days",
})

_CACHE_LOCK = Lock()
_CACHE: dict[tuple[str, Path], Any] = {}


def _load_joblib_cached(kind: str, path: Path) -> Any:
    resolved = Path(path).resolve()
    key = (kind, resolved)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
        if not resolved.exists():
            raise FileNotFoundError(f"{kind} artifact not found: {resolved}")
        import joblib

        try:
            artifact = joblib.load(resolved)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {kind} at {resolved}: {exc}") from exc
        _CACHE[key] = artifact
        return artifact


def clear_model_cache() -> None:
    """Clear lazily loaded models (useful for testing)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def load_demand_model(model_path: Path | str | None = None) -> Any:
    """Lazy-load the trained weekly demand pipeline."""
    return _load_joblib_cached("demand_model", Path(model_path or DEFAULT_DEMAND_MODEL_PATH))


def load_delay_model(model_path: Path | str | None = None) -> Any:
    """Lazy-load the trained point delay pipeline."""
    return _load_joblib_cached("delay_model", Path(model_path or DEFAULT_DELAY_MODEL_PATH))


def load_quantile_bundle(bundle_path: Path | str | None = None) -> dict[str, Any]:
    """Lazy-load and validate the quantile delay HGB bundle."""
    bundle = _load_joblib_cached(
        "quantile_bundle", Path(bundle_path or DEFAULT_QUANTILE_BUNDLE_PATH)
    )
    required_keys = {"quantiles", "models", "feature_cols"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError(
            f"Quantile bundle is missing required keys {sorted(required_keys)}."
        )
    quantiles = tuple(float(q) for q in bundle["quantiles"])
    if not {0.1, 0.5, 0.9}.issubset(set(quantiles)):
        raise ValueError(f"Quantile bundle must include (0.1, 0.5, 0.9); got {quantiles}.")
    return bundle


def assert_aligned(
    input_df: pd.DataFrame,
    output_df: pd.DataFrame,
    *,
    id_col: str = "_part_id",
) -> None:
    """Verify exact row count, index alignment, and optional _part_id preservation."""
    if len(output_df) != len(input_df):
        raise RuntimeError(
            f"Prediction row count mismatch: expected {len(input_df)}, got {len(output_df)}."
        )
    if not output_df.index.equals(input_df.index):
        raise RuntimeError("Prediction output index does not match input index.")
    if id_col in input_df.columns:
        if id_col not in output_df.columns:
            raise RuntimeError(f"Prediction output dropped required column {id_col!r}.")
        if not (output_df[id_col].to_numpy() == input_df[id_col].to_numpy()).all():
            raise RuntimeError(f"Prediction output misaligned on {id_col!r}.")


def _prepare_delay_features(orders_df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(DELAY_REQUIRED_COLS.difference(orders_df.columns))
    if missing:
        raise ValueError(f"Delay model input is missing required columns: {missing}")
    if orders_df.empty:
        raise ValueError("Delay model input contains no rows.")

    out = orders_df.copy()
    order_dt = pd.to_datetime(out["order_date"], errors="raise")
    out["order_day_of_week"] = order_dt.dt.day_of_week
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = (out["order_day_of_week"] >= 5).astype(int)
    if "is_late_week_order" not in out.columns:
        out["is_late_week_order"] = (out["order_day_of_week"] >= 3).astype(int)
    return out


def predict_demand(
    weeks_df: pd.DataFrame,
    *,
    spike_ratio_threshold: float = 1.20,
    model_path: Path | str | None = None,
) -> pd.DataFrame:
    """Run demand_model_v1.joblib while preserving index and `_part_id`."""
    missing = sorted(DEMAND_REQUIRED_COLS.difference(weeks_df.columns))
    if missing:
        raise ValueError(f"Demand model input is missing required columns: {missing}")
    if weeks_df.empty:
        raise ValueError("Demand model input contains no rows.")

    out = weeks_df.copy()
    week_dt = pd.to_datetime(out["week_start"], errors="raise")
    out["week_month"] = week_dt.dt.month
    out["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
    out["week_quarter"] = week_dt.dt.quarter

    model = load_demand_model(model_path)
    raw_preds = np.asarray(model.predict(out), dtype=float)
    if not np.isfinite(raw_preds).all():
        raise ValueError("Demand model returned non-finite predictions.")

    out["predicted_weekly_demand_kg"] = pd.Series(raw_preds, index=out.index).round(1)
    baseline = pd.to_numeric(out["weekly_baseline_kg"], errors="raise").astype(float)
    safe_baseline = baseline.replace(0.0, 1.0)
    out["predicted_ratio_to_baseline"] = (
        out["predicted_weekly_demand_kg"] / safe_baseline
    ).round(2)
    out["predicted_spike_flag"] = (
        out["predicted_ratio_to_baseline"] >= spike_ratio_threshold
    ).astype(int)
    out["forecast_method"] = "trained_demand_model_v1"

    assert_aligned(weeks_df, out)
    return out


def predict_delay_point(
    orders_df: pd.DataFrame,
    *,
    deadband_days: float = 0.75,
    deadband_by_part: dict[str, float] | None = None,
    model_path: Path | str | None = None,
) -> pd.DataFrame:
    """Run delay_model_v2.joblib while preserving index and `_part_id`."""
    if not np.isfinite(deadband_days) or deadband_days < 0.0:
        raise ValueError(f"deadband_days must be finite and >= 0, got {deadband_days!r}.")
    if deadband_by_part is not None:
        for pid, val in deadband_by_part.items():
            fval = float(val)
            if not np.isfinite(fval) or fval < 0.0:
                raise ValueError(
                    f"deadband_by_part[{pid!r}] must be finite and >= 0, got {val!r}."
                )

    prep = _prepare_delay_features(orders_df)
    model = load_delay_model(model_path)

    raw_preds = np.asarray(model.predict(prep), dtype=float)
    if not np.isfinite(raw_preds).all():
        raise ValueError("Point delay model returned non-finite predictions.")

    pred_series = pd.Series(raw_preds, index=prep.index).round(2)
    key_col = "_part_id" if "_part_id" in prep.columns else "part_id"
    if deadband_by_part:
        db_series = prep[key_col].map(
            lambda pid: float(deadband_by_part.get(pid, deadband_days))
        )
    else:
        db_series = pd.Series(float(deadband_days), index=prep.index)
    shift_series = pred_series.where(pred_series >= db_series, 0.0).round(2)

    cols = [
        "order_date",
        "part_id",
        "supplier_name",
        "supplier_tier",
        "warehouse_id",
        "expected_lead_days",
    ]
    out = prep[cols].copy()
    if "_part_id" in prep.columns:
        out.insert(0, "_part_id", prep["_part_id"].to_numpy())
    out["predicted_delay_days"] = pred_series
    out["deadband_days_used"] = db_series.round(2)
    out["safety_lead_shift_days"] = shift_series

    assert_aligned(orders_df, out)
    return out


def predict_delay_quantiles(
    orders_df: pd.DataFrame,
    *,
    bundle_path: Path | str | None = None,
) -> pd.DataFrame:
    """Run delay_percentiles_hgb.joblib while preserving index and `_part_id`."""
    prep = _prepare_delay_features(orders_df)
    bundle = load_quantile_bundle(bundle_path)

    feature_cols = list(bundle["feature_cols"])
    missing_feats = sorted(set(feature_cols).difference(prep.columns))
    if missing_feats:
        raise ValueError(f"Quantile bundle features missing from input: {missing_feats}")

    quantiles = sorted(float(q) for q in bundle["quantiles"])
    model_map = {float(k): v for k, v in bundle["models"].items()}

    X = prep[feature_cols]
    raw = np.column_stack([np.asarray(model_map[q].predict(X), dtype=float) for q in quantiles])
    if not np.isfinite(raw).all():
        raise ValueError("Quantile delay bundle returned non-finite predictions.")

    # Enforce monotonic ordering across quantile predictions per row.
    sorted_q = np.sort(raw, axis=1)
    q_index = {round(q, 2): idx for idx, q in enumerate(quantiles)}

    p10 = np.round(sorted_q[:, q_index[0.1]], 2)
    p50 = np.round(sorted_q[:, q_index[0.5]], 2)
    p90 = np.round(sorted_q[:, q_index[0.9]], 2)
    spread_80 = np.round(p90 - p10, 2)
    sigma_l_approx = np.round(spread_80 / 2.56, 4)

    cols = [
        "order_date",
        "part_id",
        "supplier_name",
        "supplier_tier",
        "warehouse_id",
        "expected_lead_days",
    ]
    out = prep[cols].copy()
    if "_part_id" in prep.columns:
        out.insert(0, "_part_id", prep["_part_id"].to_numpy())
    out["delay_p10"] = pd.Series(p10, index=prep.index)
    out["delay_p50"] = pd.Series(p50, index=prep.index)
    out["delay_p90"] = pd.Series(p90, index=prep.index)
    out["delay_spread_80_days"] = pd.Series(spread_80, index=prep.index)
    out["sigma_l_approx_days"] = pd.Series(sigma_l_approx, index=prep.index)

    assert_aligned(orders_df, out)
    return out
