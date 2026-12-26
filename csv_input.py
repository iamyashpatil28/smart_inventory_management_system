"""Stage 1 — CSV Inputs.

Loads and validates only:
  - demand_prediction/weekly_chemical_demand_spikes.csv
  - delay_prediction/data_v2.csv

Does NOT require or read daily_chemical_demand_spikes.csv at runtime.
Zero import-time I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEEKLY_DEMAND_CSV = (
    BASE_DIR / "demand_prediction" / "weekly_chemical_demand_spikes.csv"
)
DEFAULT_DELAY_DATA_CSV = BASE_DIR / "delay_prediction" / "data_v2.csv"

WEEKLY_REQUIRED_COLS = frozenset({
    "week_start",
    "stream_id",
    "warehouse_id",
    "warehouse_cap_kg",
    "part_id",
    "part_name",
    "weekly_baseline_kg",
    "weekly_demand_kg",
})

WEEKLY_NUMERIC_COLS = (
    "warehouse_cap_kg",
    "weekly_baseline_kg",
    "weekly_demand_kg",
)

DELAY_REQUIRED_COLS = frozenset({
    "shipment_id",
    "order_date",
    "part_id",
    "supplier_name",
    "supplier_tier",
    "package_type",
    "unit_weight_kg",
    "order_qty_kg",
    "warehouse_cap_kg",
    "shelf_life_days",
    "expected_lead_days",
    "actual_arrival_date",
})

DELAY_NUMERIC_COLS = (
    "unit_weight_kg",
    "order_qty_kg",
    "warehouse_cap_kg",
    "shelf_life_days",
    "expected_lead_days",
)

PARTS_REQUIRED_COLS = frozenset({
    "part_id",
    "part_name",
    "warehouse_id",
    "warehouse_cap_kg",
})

PARTS_POSITIVE_OPTIONAL_COLS = (
    "pack_kg",
    "moq_kg",
    "shelf_life_days",
)


@dataclass(frozen=True)
class CsvInputs:
    """Validated Stage 1 container passed to Stage 2 (context_builder)."""

    weekly_df: pd.DataFrame
    delay_df: pd.DataFrame
    partial_weeks: pd.DataFrame
    weekly_path: Path
    delay_path: Path
    as_of_date: date | None
    summary: dict[str, Any]
    parts_df: pd.DataFrame | None = None
    parts_path: Path | None = None


def _load_default_part_id_map() -> dict[str, str]:
    """Read PART_ID_MAP from repo ./code/product_id_mapping.py without shadowing stdlib `code`."""
    mapping_path = BASE_DIR / "code" / "product_id_mapping.py"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Mapping module not found: {mapping_path}")
    spec = importlib.util.spec_from_file_location("_sim_csv_part_mapping", mapping_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mapping_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.PART_ID_MAP)


def parse_iso_date(value: date | datetime | str, field_name: str = "date") -> date:
    """Parse a date, datetime, or ISO YYYY-MM-DD string into a datetime.date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a date or ISO YYYY-MM-DD string, got {value!r}."
        ) from exc


def _require_file(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} CSV not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{label} path is not a file: {resolved}")
    return resolved


def _validate_finite_numeric(
    df: pd.DataFrame,
    col: str,
    label: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> pd.Series:
    series = pd.to_numeric(df[col], errors="raise").astype(float)
    if not np.isfinite(series.to_numpy()).all():
        bad = int((~np.isfinite(series.to_numpy())).sum())
        raise ValueError(f"{label} column '{col}' contains {bad} non-finite value(s).")
    if strictly_positive and (series <= 0).any():
        raise ValueError(f"{label} column '{col}' must be > 0.")
    if non_negative and (series < 0).any():
        raise ValueError(f"{label} column '{col}' must be >= 0.")
    return series


def flag_partial_weeks(
    weekly_df: pd.DataFrame,
    *,
    as_of_date: date | None = None,
    baseline_ratio_threshold: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag incomplete leading/trailing weeks using only weekly CSV data.

    A week is flagged partial when any of these holds:
      1. Fewer unique parts appear in the week than the catalog maximum.
      2. as_of_date falls inside the week (week_start <= as_of_date < week_end),
         meaning the trailing week has not yet completed.
      3. It is a leading or trailing boundary week whose total weekly_baseline_kg
         is below baseline_ratio_threshold * median weekly total baseline.
    """
    if weekly_df.empty:
        raise ValueError("Cannot flag partial weeks on an empty weekly DataFrame.")
    if not (0.0 < baseline_ratio_threshold < 1.0):
        raise ValueError("baseline_ratio_threshold must be strictly between 0 and 1.")

    out = weekly_df.copy()
    ws_dt = pd.to_datetime(out["week_start"], errors="raise")
    out["week_end"] = (ws_dt + pd.Timedelta(days=6)).dt.strftime("%Y-%m-%d")

    expected_parts = int(out.groupby("week_start")["part_id"].nunique().max())
    week_stats = (
        out.groupby(["week_start", "week_end"], as_index=False)
        .agg(
            n_parts=("part_id", "nunique"),
            total_baseline_kg=("weekly_baseline_kg", "sum"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    median_total = float(week_stats["total_baseline_kg"].median())
    if median_total <= 0.0:
        week_stats["baseline_vs_median_ratio"] = np.nan
    else:
        week_stats["baseline_vs_median_ratio"] = (
            week_stats["total_baseline_kg"] / median_total
        ).round(4)

    first_week = week_stats["week_start"].iloc[0]
    last_week = week_stats["week_start"].iloc[-1]

    reasons_by_week: dict[str, list[str]] = {}
    for _, row in week_stats.iterrows():
        wk_start = str(row["week_start"])
        wk_end = str(row["week_end"])
        wk_start_d = date.fromisoformat(wk_start)
        wk_end_d = date.fromisoformat(wk_end)
        reasons: list[str] = []

        if int(row["n_parts"]) < expected_parts:
            reasons.append(f"missing_parts({int(row['n_parts'])}/{expected_parts})")

        if as_of_date is not None and wk_start_d <= as_of_date < wk_end_d:
            reasons.append(f"in_progress_as_of_{as_of_date.isoformat()}")

        ratio = row["baseline_vs_median_ratio"]
        is_boundary = wk_start in (first_week, last_week)
        if is_boundary and pd.notna(ratio) and float(ratio) < baseline_ratio_threshold:
            edge = "leading" if wk_start == first_week else "trailing"
            reasons.append(
                f"{edge}_low_baseline_ratio({float(ratio):.3f}<{baseline_ratio_threshold:.2f})"
            )

        if reasons:
            reasons_by_week[wk_start] = reasons

    out["is_partial_week"] = out["week_start"].isin(reasons_by_week)
    out["partial_week_reason"] = out["week_start"].map(
        lambda wk: ";".join(reasons_by_week.get(wk, []))
    )

    partial_summary = week_stats[week_stats["week_start"].isin(reasons_by_week)].copy()
    partial_summary["reason"] = partial_summary["week_start"].map(
        lambda wk: ";".join(reasons_by_week[wk])
    )
    partial_summary = partial_summary.reset_index(drop=True)
    return out, partial_summary


def load_weekly_demand(
    weekly_csv: Path | str = DEFAULT_WEEKLY_DEMAND_CSV,
    *,
    as_of_date: date | datetime | str | None = None,
    baseline_ratio_threshold: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, validate, and annotate the weekly demand CSV."""
    path = _require_file(Path(weekly_csv), "Weekly demand")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Weekly demand CSV is empty: {path}")

    missing = sorted(WEEKLY_REQUIRED_COLS.difference(df.columns))
    if missing:
        raise ValueError(f"Weekly demand CSV is missing required columns: {missing}")

    out = df.copy()
    week_dt = pd.to_datetime(out["week_start"], errors="raise")
    out["week_start"] = week_dt.dt.strftime("%Y-%m-%d")

    for col in ("stream_id", "warehouse_id", "part_id", "part_name"):
        if out[col].isna().any() or (out[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Weekly demand CSV column '{col}' contains null/blank values.")
        out[col] = out[col].astype(str).str.strip()

    out["warehouse_cap_kg"] = _validate_finite_numeric(
        out, "warehouse_cap_kg", "Weekly demand CSV", strictly_positive=True
    )
    out["weekly_baseline_kg"] = _validate_finite_numeric(
        out, "weekly_baseline_kg", "Weekly demand CSV", non_negative=True
    )
    out["weekly_demand_kg"] = _validate_finite_numeric(
        out, "weekly_demand_kg", "Weekly demand CSV", non_negative=True
    )

    dupes = out.duplicated(subset=["week_start", "part_id"], keep=False)
    if dupes.any():
        sample = out.loc[dupes, ["week_start", "part_id"]].head(5).to_dict("records")
        raise ValueError(
            f"Weekly demand CSV has duplicate (week_start, part_id) keys: {sample}"
        )

    cap_counts = out.groupby("warehouse_id")["warehouse_cap_kg"].nunique()
    inconsistent_caps = cap_counts[cap_counts > 1]
    if not inconsistent_caps.empty:
        raise ValueError(
            f"Weekly demand CSV has inconsistent warehouse_cap_kg for: "
            f"{inconsistent_caps.index.tolist()}"
        )

    out = out.sort_values(["week_start", "part_id"]).reset_index(drop=True)
    as_of = parse_iso_date(as_of_date, "as_of_date") if as_of_date is not None else None
    if as_of is not None:
        ws_dates = pd.to_datetime(out["week_start"], errors="raise").dt.date
        out = out[ws_dates <= as_of].reset_index(drop=True)
        if out.empty:
            raise ValueError(
                f"No weekly demand rows exist on or before as_of_date={as_of.isoformat()}."
            )
    return flag_partial_weeks(
        out,
        as_of_date=as_of,
        baseline_ratio_threshold=baseline_ratio_threshold,
    )


def load_delay_history(
    delay_csv: Path | str = DEFAULT_DELAY_DATA_CSV,
    *,
    as_of_date: date | datetime | str | None = None,
) -> pd.DataFrame:
    """Load and validate delay_prediction/data_v2.csv."""
    path = _require_file(Path(delay_csv), "Delay history")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Delay history CSV is empty: {path}")

    missing = sorted(DELAY_REQUIRED_COLS.difference(df.columns))
    if missing:
        raise ValueError(f"Delay history CSV is missing required columns: {missing}")

    out = df.copy()
    if "delay_days" not in out.columns:
        if "actual_lead_days" not in out.columns:
            raise ValueError(
                "Delay history CSV must contain 'delay_days' or 'actual_lead_days'."
            )
        actual_lead = _validate_finite_numeric(
            out, "actual_lead_days", "Delay history CSV", non_negative=True
        )
        expected_lead = _validate_finite_numeric(
            out, "expected_lead_days", "Delay history CSV", non_negative=True
        )
        out["delay_days"] = actual_lead - expected_lead

    order_dt = pd.to_datetime(out["order_date"], errors="raise")
    out["order_date"] = order_dt.dt.strftime("%Y-%m-%d")
    actual_arr_dt = pd.to_datetime(out["actual_arrival_date"], errors="raise")
    out["actual_arrival_date"] = actual_arr_dt.dt.strftime("%Y-%m-%d")

    for date_col in ("manufacturing_date", "expiry_date", "expected_arrival_date"):
        if date_col in out.columns:
            parsed = pd.to_datetime(out[date_col], errors="raise")
            out[date_col] = parsed.dt.strftime("%Y-%m-%d")

    for col in ("shipment_id", "part_id", "supplier_name", "supplier_tier", "package_type"):
        if out[col].isna().any() or (out[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Delay history CSV column '{col}' contains null/blank values.")
        out[col] = out[col].astype(str).str.strip()

    dupes = out.duplicated(subset=["shipment_id"], keep=False)
    if dupes.any():
        sample = out.loc[dupes, "shipment_id"].head(5).tolist()
        raise ValueError(f"Delay history CSV has duplicate shipment_id values: {sample}")

    for col in ("unit_weight_kg", "order_qty_kg", "warehouse_cap_kg", "shelf_life_days"):
        out[col] = _validate_finite_numeric(
            out, col, "Delay history CSV", strictly_positive=True
        )
    out["expected_lead_days"] = _validate_finite_numeric(
        out, "expected_lead_days", "Delay history CSV", non_negative=True
    )
    out["delay_days"] = _validate_finite_numeric(out, "delay_days", "Delay history CSV")
    if "actual_lead_days" in out.columns:
        out["actual_lead_days"] = _validate_finite_numeric(
            out, "actual_lead_days", "Delay history CSV", non_negative=True
        )

    out = out.sort_values(["order_date", "shipment_id"]).reset_index(drop=True)
    if as_of_date is not None:
        as_of = parse_iso_date(as_of_date, "as_of_date")
        ord_dates = pd.to_datetime(out["order_date"], errors="raise").dt.date
        arr_dates = pd.to_datetime(out["actual_arrival_date"], errors="raise").dt.date
        # Strictly exclude future orders and shipments whose outcome was not yet known.
        out = out[(ord_dates <= as_of) & (arr_dates <= as_of)].reset_index(drop=True)
        if out.empty:
            raise ValueError(
                f"No completed delay shipments exist on or before as_of_date={as_of.isoformat()}."
            )
    return out


def load_parts_list(
    parts_csv: Path | str,
    *,
    weekly_df: pd.DataFrame | None = None,
    delay_df: pd.DataFrame | None = None,
    part_id_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load and validate an uploaded parts-list CSV including ID aliases and bounds."""
    path = _require_file(Path(parts_csv), "Parts list")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Parts list CSV is empty: {path}")

    missing = sorted(PARTS_REQUIRED_COLS.difference(df.columns))
    if missing:
        raise ValueError(f"Parts list CSV is missing required columns: {missing}")

    out = df.copy()
    for col in ("part_id", "part_name", "warehouse_id"):
        if out[col].isna().any() or (out[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Parts list CSV column '{col}' contains null/blank values.")
        out[col] = out[col].astype(str).str.strip()

    dupes = out.duplicated(subset=["part_id"], keep=False)
    if dupes.any():
        bad = out.loc[dupes, "part_id"].unique().tolist()
        raise ValueError(f"Parts list CSV contains duplicate part_id values: {bad}")

    out["warehouse_cap_kg"] = _validate_finite_numeric(
        out, "warehouse_cap_kg", "Parts list CSV", strictly_positive=True
    )
    cap_counts = out.groupby("warehouse_id")["warehouse_cap_kg"].nunique()
    inconsistent_caps = cap_counts[cap_counts > 1]
    if not inconsistent_caps.empty:
        raise ValueError(
            f"Parts list CSV has inconsistent warehouse_cap_kg for: "
            f"{inconsistent_caps.index.tolist()}"
        )

    for opt_col in PARTS_POSITIVE_OPTIONAL_COLS:
        if opt_col in out.columns:
            non_null = out[opt_col].notna()
            if non_null.any():
                vals = _validate_finite_numeric(
                    out.loc[non_null], opt_col, "Parts list CSV", strictly_positive=True
                )
                out[opt_col] = pd.Series(float("nan"), index=out.index, dtype=float)
                out.loc[non_null, opt_col] = vals

    alias_map = dict(part_id_map) if part_id_map is not None else _load_default_part_id_map()
    if "delay_part_id" in out.columns:
        resolved_aliases: list[str] = []
        for pid, raw_alias in zip(out["part_id"], out["delay_part_id"]):
            if pd.notna(raw_alias) and str(raw_alias).strip() != "":
                resolved_aliases.append(str(raw_alias).strip())
            elif pid in alias_map:
                resolved_aliases.append(alias_map[pid])
            else:
                raise ValueError(
                    f"Parts list CSV part_id {pid!r} has blank delay_part_id and no known alias."
                )
        out["delay_part_id"] = resolved_aliases
    else:
        unmapped = sorted(set(out["part_id"]).difference(alias_map.keys()))
        if unmapped:
            raise ValueError(
                f"Parts list CSV contains unmapped part_id(s) with no delay_part_id alias: {unmapped}"
            )
        out["delay_part_id"] = out["part_id"].map(alias_map)

    if delay_df is not None:
        known_delay_ids = set(delay_df["part_id"].unique())
        bad_aliases = sorted(set(out["delay_part_id"]).difference(known_delay_ids))
        if bad_aliases:
            raise ValueError(
                f"Parts list CSV delay_part_id alias(es) not found in delay CSV: {bad_aliases}"
            )

    if weekly_df is not None:
        missing_from_parts = sorted(set(weekly_df["part_id"].unique()).difference(set(out["part_id"])))
        if missing_from_parts:
            raise ValueError(
                f"Weekly demand CSV part_id(s) missing from parts list CSV: {missing_from_parts}"
            )

    return out.sort_values("part_id").reset_index(drop=True)


def load_inputs(
    weekly_csv: Path | str | None = None,
    delay_csv: Path | str | None = None,
    *,
    parts_csv: Path | str | None = None,
    as_of_date: date | datetime | str | None = None,
    baseline_ratio_threshold: float = 0.65,
) -> CsvInputs:
    """Load and validate Stage 1 inputs from the weekly demand CSV, data_v2.csv, and optional parts CSV."""
    weekly_path = Path(weekly_csv or DEFAULT_WEEKLY_DEMAND_CSV).resolve()
    delay_path = Path(delay_csv or DEFAULT_DELAY_DATA_CSV).resolve()
    as_of = parse_iso_date(as_of_date, "as_of_date") if as_of_date is not None else None

    weekly_df, partial_weeks = load_weekly_demand(
        weekly_path,
        as_of_date=as_of,
        baseline_ratio_threshold=baseline_ratio_threshold,
    )
    delay_df = load_delay_history(delay_path, as_of_date=as_of)

    parts_df: pd.DataFrame | None = None
    parts_path: Path | None = None
    if parts_csv is not None:
        parts_path = Path(parts_csv).resolve()
        parts_df = load_parts_list(
            parts_path,
            weekly_df=weekly_df,
            delay_df=delay_df,
        )

    weekly_min = str(weekly_df["week_start"].min())
    weekly_max = str(weekly_df["week_start"].max())
    weekly_max_end = (date.fromisoformat(weekly_max) + timedelta(days=6)).isoformat()

    warnings: list[str] = []
    if not partial_weeks.empty:
        warnings.append(
            f"Flagged {len(partial_weeks)} partial week(s): "
            f"{partial_weeks['week_start'].tolist()}"
        )
    if as_of is not None and as_of < date.fromisoformat(weekly_min):
        warnings.append(
            f"as_of_date {as_of.isoformat()} is earlier than weekly CSV start {weekly_min}."
        )

    summary = {
        "weekly_rows": int(len(weekly_df)),
        "weekly_weeks": int(weekly_df["week_start"].nunique()),
        "weekly_date_range": (weekly_min, weekly_max_end),
        "weekly_parts": sorted(weekly_df["part_id"].unique().tolist()),
        "weekly_warehouses": sorted(weekly_df["warehouse_id"].unique().tolist()),
        "partial_week_dates": partial_weeks["week_start"].tolist(),
        "delay_rows": int(len(delay_df)),
        "delay_date_range": (
            str(delay_df["order_date"].min()),
            str(delay_df["order_date"].max()),
        ),
        "delay_parts": sorted(delay_df["part_id"].unique().tolist()),
        "delay_tiers": sorted(delay_df["supplier_tier"].unique().tolist()),
        "parts_list_rows": int(len(parts_df)) if parts_df is not None else None,
        "warnings": warnings,
    }

    return CsvInputs(
        weekly_df=weekly_df,
        delay_df=delay_df,
        partial_weeks=partial_weeks,
        weekly_path=weekly_path,
        delay_path=delay_path,
        as_of_date=as_of,
        summary=summary,
        parts_df=parts_df,
        parts_path=parts_path,
    )


def validate_uploaded_csvs(
    weekly_csv: Path | str,
    delay_csv: Path | str,
    parts_csv: Path | str | None = None,
    *,
    as_of_date: date | datetime | str | None = None,
    baseline_ratio_threshold: float = 0.65,
) -> CsvInputs:
    """Validate uploaded weekly demand, delay history, and optional parts-list CSVs."""
    return load_inputs(
        weekly_csv=weekly_csv,
        delay_csv=delay_csv,
        parts_csv=parts_csv,
        as_of_date=as_of_date,
        baseline_ratio_threshold=baseline_ratio_threshold,
    )
