import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def generate_demand_data(
    start_date: str = "2025-01-01",
    end_date: str = "2026-12-31",
    seed: int = 42,
    output_daily_csv: Path | str | None = None,
    output_weekly_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic daily and weekly chemical demand data for a date range."""
    rng = np.random.default_rng(seed)

    # 1. Segregated 3-Stream Warehouse & Chemical Catalog
    streams = {
        "STREAM_1_RESIN": {
            "warehouse_id": "WH_BULK_RESIN",
            "warehouse_cap_kg": 15000,
            "base_share": 0.65,
            "skus": [
                {"part_id": "EPX_BASE_101", "part_name": "Bisphenol-A Epoxy Base Resin"},
                {"part_id": "EPX_NOV_102", "part_name": "Epoxy Novolac Resin"},
            ],
        },
        "STREAM_2_HARDENER": {
            "warehouse_id": "WH_HAZMAT_HARD",
            "warehouse_cap_kg": 9000,
            "base_share": 0.25,
            "skus": [
                {"part_id": "HRD_AMN_201", "part_name": "Polyamide Curing Hardener"},
                {"part_id": "HRD_CYC_202", "part_name": "Cycloaliphatic Amine Hardener"},
            ],
        },
        "STREAM_3_DILUENT": {
            "warehouse_id": "WH_SOLVENT_DIL",
            "warehouse_cap_kg": 6000,
            "base_share": 0.10,
            "skus": [
                {"part_id": "DIL_RCT_301", "part_name": "Reactive Epoxy Diluent"},
                {"part_id": "DIL_SLV_302", "part_name": "Low-Viscosity Glycidyl Ether"},
            ],
        },
    }

    # Realistic Epoxy Formulation Recipes (Resin : Hardener : Diluent sum to 1.00)
    recipes = [
        {
            "name": "STD_POLYAMIDE_COAT",
            "prob": 0.55,
            "ratios": {"STREAM_1_RESIN": 0.65, "STREAM_2_HARDENER": 0.25, "STREAM_3_DILUENT": 0.10},
            "sku_split": {
                "STREAM_1_RESIN": (0.80, 0.20),
                "STREAM_2_HARDENER": (0.75, 0.25),
                "STREAM_3_DILUENT": (0.70, 0.30),
            },
        },
        {
            "name": "LOW_VISC_INJECTION",
            "prob": 0.25,
            "ratios": {"STREAM_1_RESIN": 0.60, "STREAM_2_HARDENER": 0.26, "STREAM_3_DILUENT": 0.14},
            "sku_split": {
                "STREAM_1_RESIN": (0.85, 0.15),
                "STREAM_2_HARDENER": (0.35, 0.65),
                "STREAM_3_DILUENT": (0.30, 0.70),
            },
        },
        {
            "name": "HIGH_TEMP_NOVOLAC",
            "prob": 0.20,
            "ratios": {"STREAM_1_RESIN": 0.70, "STREAM_2_HARDENER": 0.24, "STREAM_3_DILUENT": 0.06},
            "sku_split": {
                "STREAM_1_RESIN": (0.30, 0.70),
                "STREAM_2_HARDENER": (0.40, 0.60),
                "STREAM_3_DILUENT": (0.75, 0.25),
            },
        },
    ]

    # 2. Calendar & Seasonality
    dates = pd.date_range(start_date, end_date, freq="D")
    if dates.empty:
        raise ValueError(f"Empty date range: {start_date} to {end_date}")
    n_days = len(dates)

    base_factory_output_kg = 1800.0

    month_mult = np.array([
        {
            1: 0.85, 2: 0.98, 3: 1.30, 4: 1.08,
            5: 1.22, 6: 1.20, 7: 0.78, 8: 0.80,
            9: 1.05, 10: 1.35, 11: 1.30, 12: 0.85,
        }[d.month]
        for d in dates
    ])

    dow = dates.dayofweek.to_numpy()
    dow_mult = np.where(dow == 6, 0.20, np.where(dow == 5, 0.60, 1.0))

    # 3. Inject Rush-Batch Demand Spikes (1 to 3 day bursts on weekdays)
    spike_mult = np.ones(n_days, dtype=float)
    spike_reason = np.array(["NORMAL"] * n_days, dtype=object)

    i = 0
    while i < n_days:
        if dow[i] < 5 and rng.random() < 0.065:
            burst_len = int(rng.integers(1, 4))
            burst_factor = float(rng.uniform(1.60, 2.40))
            end_idx = min(n_days, i + burst_len)
            spike_mult[i:end_idx] = burst_factor
            spike_reason[i:end_idx] = "RUSH_BATCH_SURGE"
            i = end_idx + int(rng.integers(4, 9))
        else:
            i += 1

    # 4. Generate Coupled Daily Chemical Consumption with Recipe-Aware Baseline
    rows = []
    recipe_probs = [r["prob"] for r in recipes]

    for idx, dt in enumerate(dates):
        expected_batch_kg = base_factory_output_kg * month_mult[idx] * dow_mult[idx]
        batch_noise = rng.normal(0.0, expected_batch_kg * 0.08)
        actual_batch_kg = max(0.0, expected_batch_kg * spike_mult[idx] + batch_noise)

        rec = recipes[int(rng.choice(len(recipes), p=recipe_probs))]

        for stream_id, s_cfg in streams.items():
            stream_ratio = rec["ratios"][stream_id]
            sku_weights = rec["sku_split"][stream_id]

            # Normal stream consumption for TODAY's scheduled batch & recipe
            stream_recipe_expected_kg = expected_batch_kg * stream_ratio
            line_variance = float(rng.uniform(0.97, 1.03))
            stream_actual_kg = actual_batch_kg * stream_ratio * line_variance

            for sku_idx, sku in enumerate(s_cfg["skus"]):
                # Recipe-aware expected baseline (eliminates false spike flags from recipe mix swaps)
                sku_expected_kg = round(stream_recipe_expected_kg * sku_weights[sku_idx], 1)
                sku_demand_kg = round(max(0.0, stream_actual_kg * sku_weights[sku_idx]), 1)

                ratio_vs_base = round(sku_demand_kg / max(sku_expected_kg, 1.0), 2)
                is_spike = int((spike_mult[idx] > 1.3) or (ratio_vs_base >= 1.35 and sku_demand_kg > 50))

                rows.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "month": dt.month,
                    "day_of_week": int(dow[idx]),
                    "active_recipe": rec["name"],
                    "stream_id": stream_id,
                    "warehouse_id": s_cfg["warehouse_id"],
                    "warehouse_cap_kg": s_cfg["warehouse_cap_kg"],
                    "part_id": sku["part_id"],
                    "part_name": sku["part_name"],
                    "formulation_ratio": stream_ratio,
                    "expected_baseline_kg": sku_expected_kg,
                    "demand_kg": sku_demand_kg,
                    "spike_multiplier": round(float(spike_mult[idx]), 2),
                    "demand_ratio_to_baseline": ratio_vs_base,
                    "is_spike": is_spike,
                    "spike_event_type": spike_reason[idx] if is_spike else "NORMAL",
                })

    daily_df = pd.DataFrame(rows)
    if output_daily_csv is not None:
        daily_path = Path(output_daily_csv)
        daily_path.parent.mkdir(parents=True, exist_ok=True)
        daily_df.to_csv(daily_path, index=False)

    # 5. Roll Up to Weekly Chemical Demand & Spike Dataset (Weeks starting Monday)
    week_df_src = daily_df.copy()
    week_df_src["week_start"] = pd.to_datetime(week_df_src["date"]).dt.to_period("W-SUN").dt.start_time
    weekly_df = (
        week_df_src.groupby(
            ["week_start", "stream_id", "warehouse_id", "warehouse_cap_kg", "part_id", "part_name"],
            as_index=False,
        )
        .agg(
            weekly_baseline_kg=("expected_baseline_kg", "sum"),
            weekly_demand_kg=("demand_kg", "sum"),
            spike_days_in_week=("is_spike", "sum"),
            max_daily_spike_mult=("spike_multiplier", "max"),
        )
    )
    weekly_df["weekly_ratio_to_baseline"] = (
        weekly_df["weekly_demand_kg"] / weekly_df["weekly_baseline_kg"].replace(0, np.nan)
    ).round(2)
    weekly_df["is_weekly_spike"] = (weekly_df["weekly_ratio_to_baseline"] >= 1.25).astype(int)
    weekly_df["week_start"] = weekly_df["week_start"].dt.strftime("%Y-%m-%d")

    if output_weekly_csv is not None:
        weekly_path = Path(output_weekly_csv)
        weekly_path.parent.mkdir(parents=True, exist_ok=True)
        weekly_df.to_csv(weekly_path, index=False)

    return daily_df, weekly_df


def _print_summary(label: str, daily_df: pd.DataFrame, weekly_df: pd.DataFrame) -> None:
    print(f"\n=== {label} ===")
    print(f"Daily:  {len(daily_df)} rows | {daily_df['date'].min()} .. {daily_df['date'].max()} | spike_rate={daily_df['is_spike'].mean():.1%}")
    print(f"Weekly: {len(weekly_df)} rows | {weekly_df['week_start'].min()} .. {weekly_df['week_start'].max()} | spike_rate={weekly_df['is_weekly_spike'].mean():.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic daily & weekly chemical demand CSVs.")
    parser.add_argument("--split", choices=("both", "train", "test", "combined"), default="both")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-seed", type=int, default=1042)
    parser.add_argument("--output-daily", default=None)
    parser.add_argument("--output-weekly", default=None)
    args = parser.parse_args()

    if args.split == "both":
        d_tr, w_tr = generate_demand_data(
            "2025-01-01", "2025-12-31", seed=args.seed,
            output_daily_csv=BASE_DIR / "daily_demand_train_2025.csv",
            output_weekly_csv=BASE_DIR / "weekly_demand_train_2025.csv",
        )
        _print_summary("TRAIN 2025 (seed=%d)" % args.seed, d_tr, w_tr)
        d_te, w_te = generate_demand_data(
            "2026-01-01", "2026-12-31", seed=args.test_seed,
            output_daily_csv=BASE_DIR / "daily_demand_test_2026.csv",
            output_weekly_csv=BASE_DIR / "weekly_demand_test_2026.csv",
        )
        _print_summary("TEST 2026 (seed=%d)" % args.test_seed, d_te, w_te)
    elif args.split == "train":
        d_tr, w_tr = generate_demand_data(
            args.start_date or "2025-01-01", args.end_date or "2025-12-31", seed=args.seed,
            output_daily_csv=args.output_daily or (BASE_DIR / "daily_demand_train_2025.csv"),
            output_weekly_csv=args.output_weekly or (BASE_DIR / "weekly_demand_train_2025.csv"),
        )
        _print_summary("TRAIN 2025", d_tr, w_tr)
    elif args.split == "test":
        d_te, w_te = generate_demand_data(
            args.start_date or "2026-01-01", args.end_date or "2026-12-31", seed=args.test_seed,
            output_daily_csv=args.output_daily or (BASE_DIR / "daily_demand_test_2026.csv"),
            output_weekly_csv=args.output_weekly or (BASE_DIR / "weekly_demand_test_2026.csv"),
        )
        _print_summary("TEST 2026", d_te, w_te)
    else:
        d_all, w_all = generate_demand_data(
            args.start_date or "2025-01-01", args.end_date or "2026-12-31", seed=args.seed,
            output_daily_csv=args.output_daily or (BASE_DIR / "daily_chemical_demand_spikes.csv"),
            output_weekly_csv=args.output_weekly or (BASE_DIR / "weekly_chemical_demand_spikes.csv"),
        )
        _print_summary("COMBINED 2025-2026", d_all, w_all)