import argparse
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_STREAMS: list[dict[str, Any]] = [
    {
        "part_id": "EPX-101",
        "part_name": "Bisphenol-A Epoxy Base Resin",
        "pkg_type": "1000kg_IBC",
        "unit_weight_kg": 1000,
        "pkg_range": (2, 7),
        "shelf_life_days": 365,
        "warehouse_cap_kg": 15000,
        "primary_sup": "Hexion Specialty Chemicals",
        "backup_sup": "Olin Specialty Resins",
    },
    {
        "part_id": "HRD-204",
        "part_name": "Polyamide Curing Hardener",
        "pkg_type": "200kg_Drum",
        "unit_weight_kg": 200,
        "pkg_range": (5, 16),
        "shelf_life_days": 270,
        "warehouse_cap_kg": 9000,
        "primary_sup": "Evonik Curing Agents",
        "backup_sup": "Cardolite Bio-Hardeners",
    },
    {
        "part_id": "DIL-309",
        "part_name": "Reactive Epoxy Diluent",
        "pkg_type": "200kg_Drum",
        "unit_weight_kg": 200,
        "pkg_range": (4, 13),
        "shelf_life_days": 180,
        "warehouse_cap_kg": 6000,
        "primary_sup": "Aditya Birla Epoxy",
        "backup_sup": "Kukdo Chemical Co.",
    },
]

DEFAULT_SUPPLIER_PROFILES: dict[str, dict[str, Any]] = {
    "Hexion Specialty Chemicals": {"tier": "Primary", "base_lead": 4.0, "p_early": 0.25, "p_ontime": 0.43, "late_scale": 1.2},
    "Olin Specialty Resins":      {"tier": "Backup",  "base_lead": 9.0, "p_early": 0.08, "p_ontime": 0.27, "late_scale": 2.4},
    "Evonik Curing Agents":       {"tier": "Primary", "base_lead": 5.0, "p_early": 0.22, "p_ontime": 0.45, "late_scale": 1.3},
    "Cardolite Bio-Hardeners":    {"tier": "Backup",  "base_lead": 10.0,"p_early": 0.05, "p_ontime": 0.25, "late_scale": 2.8},
    "Aditya Birla Epoxy":         {"tier": "Primary", "base_lead": 3.5, "p_early": 0.28, "p_ontime": 0.42, "late_scale": 1.1},
    "Kukdo Chemical Co.":         {"tier": "Backup",  "base_lead": 8.5, "p_early": 0.07, "p_ontime": 0.28, "late_scale": 2.5},
}

DEFAULT_WAREHOUSES = ["WH-NORTH", "WH-WEST", "WH-SOUTH"]


def generate_orders(
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
    streams: list[dict[str, Any]] | None = None,
    supplier_profiles: dict[str, dict[str, Any]] | None = None,
    warehouses: list[str] | None = None,
    warehouse_caps_kg: dict[str, float] | None = None,
    backup_share: float = 0.20,
    peak_months: tuple[int, ...] = (3, 5, 10, 11),
    skip_weekends: bool = True,
    monday_order_probs: tuple[float, float, float] = (0.25, 0.50, 0.25),
    weekday_order_probs: tuple[float, float, float] = (0.30, 0.50, 0.20),
    late_week_cutoff_dow: int = 3,
    output_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Generate synthetic epoxy supply-chain order and arrival records with configurable parameters."""
    if not (0.0 <= backup_share <= 1.0):
        raise ValueError("backup_share must be between 0.0 and 1.0")

    stream_list = streams if streams is not None else DEFAULT_STREAMS
    profiles = supplier_profiles if supplier_profiles is not None else DEFAULT_SUPPLIER_PROFILES
    wh_list = warehouses if warehouses is not None else DEFAULT_WAREHOUSES

    if not stream_list or not profiles or not wh_list:
        raise ValueError("streams, supplier_profiles, and warehouses must be non-empty.")

    # Validate supplier profile coverage upfront
    missing_suppliers = sorted({
        sup
        for s in stream_list
        for sup in (s["primary_sup"], s["backup_sup"])
        if sup not in profiles
    })
    if missing_suppliers:
        raise ValueError(f"Missing supplier_profiles entries for: {missing_suppliers}")

    rng = np.random.default_rng(seed)
    raw_dates = pd.date_range(start=start_date, end=end_date, freq="D")

    rows: list[dict[str, Any]] = []
    shp_counter = 1
    order_sizes = [2, 3, 4]
    weekday_sizes = [1, 2, 3]

    for dt in raw_dates:
        dow = dt.dayofweek  # 0=Mon .. 6=Sun
        if skip_weekends and dow >= 5:
            continue

        if dow == 0:
            n_orders = int(rng.choice(order_sizes, p=monday_order_probs))
        else:
            n_orders = int(rng.choice(weekday_sizes, p=weekday_order_probs))

        month = dt.month
        is_peak_month = month in peak_months
        is_late_week = int(dow >= late_week_cutoff_dow)

        for _ in range(n_orders):
            stream = stream_list[int(rng.integers(0, len(stream_list)))]
            wh_id = str(rng.choice(wh_list))

            use_backup = rng.random() < backup_share
            sup_name = stream["backup_sup"] if use_backup else stream["primary_sup"]
            sup_cfg = profiles[sup_name]

            expected_lead = sup_cfg["base_lead"] + (0.5 if is_peak_month else 0.0)

            late_bump = (0.08 if is_late_week else 0.0) + (0.07 if is_peak_month else 0.0)
            p_early = max(0.05, sup_cfg["p_early"] - late_bump * 0.5)
            p_ontime = max(0.15, sup_cfg["p_ontime"] - late_bump * 0.5)

            # Keep p_early + p_ontime strictly < 1.0 so a delayed tail always remains
            total_non_late = p_early + p_ontime
            if total_non_late >= 0.95:
                scale = 0.95 / total_non_late
                p_early *= scale
                p_ontime *= scale

            roll = rng.random()
            if roll < p_early:
                delay_days = -float(rng.choice([0.5, 1.0, 1.5], p=[0.5, 0.35, 0.15]))
            elif roll < p_early + p_ontime:
                delay_days = 0.0
            else:
                raw_late = max(0.5, rng.exponential(scale=sup_cfg["late_scale"]))
                delay_days = float(np.round(raw_late * 2) / 2)

            actual_lead = max(1.0, expected_lead + delay_days)
            delay_days = round(actual_lead - expected_lead, 1)

            if delay_days < 0:
                status = "Early"
            elif delay_days == 0:
                status = "On-Time"
            else:
                status = "Delayed"

            pkg_low, pkg_high = stream["pkg_range"]
            pkg_count = int(rng.integers(pkg_low, pkg_high + 1))
            order_qty_kg = pkg_count * stream["unit_weight_kg"]

            wh_cap_kg = (
                warehouse_caps_kg[wh_id]
                if warehouse_caps_kg is not None and wh_id in warehouse_caps_kg
                else stream["warehouse_cap_kg"]
            )

            mfg_offset = int(rng.integers(5, 31))
            mfg_date = dt - pd.Timedelta(days=mfg_offset)
            expiry_date = mfg_date + pd.Timedelta(days=stream["shelf_life_days"])
            exp_arrival = dt + pd.to_timedelta(expected_lead, unit="D")
            act_arrival = dt + pd.to_timedelta(actual_lead, unit="D")

            rows.append({
                "shipment_id": f"SHP-{shp_counter:05d}",
                "order_date": dt.strftime("%Y-%m-%d"),
                "order_day_of_week": dow,
                "is_late_week_order": is_late_week,
                "warehouse_id": wh_id,
                "part_id": stream["part_id"],
                "part_name": stream["part_name"],
                "supplier_name": sup_name,
                "supplier_tier": sup_cfg["tier"],
                "package_type": stream["pkg_type"],
                "package_count": pkg_count,
                "unit_weight_kg": stream["unit_weight_kg"],
                "order_qty_kg": order_qty_kg,
                "warehouse_cap_kg": wh_cap_kg,
                "manufacturing_date": mfg_date.strftime("%Y-%m-%d"),
                "shelf_life_days": stream["shelf_life_days"],
                "expiry_date": expiry_date.strftime("%Y-%m-%d"),
                "expected_lead_days": expected_lead,
                "actual_lead_days": actual_lead,
                "delay_days": delay_days,
                "arrival_status": status,
                "expected_arrival_date": exp_arrival.strftime("%Y-%m-%d"),
                "actual_arrival_date": act_arrival.strftime("%Y-%m-%d"),
            })
            shp_counter += 1

    df = pd.DataFrame(rows)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    base_dir = BASE_DIR
    parser = argparse.ArgumentParser(description="Generate synthetic delay/order history CSVs.")
    parser.add_argument("--split", choices=("both", "train", "test", "single"), default="both")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-seed", type=int, default=1042)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.split == "both":
        df_train = generate_orders(
            start_date="2025-01-01",
            end_date="2025-12-31",
            seed=args.seed,
            output_csv=base_dir / "delay_train_2025.csv",
        )
        df_test = generate_orders(
            start_date="2026-01-01",
            end_date="2026-12-31",
            seed=args.test_seed,
            output_csv=base_dir / "delay_test_2026.csv",
        )
        print(f"TRAIN 2025 (seed={args.seed}): {len(df_train)} rows | {df_train['order_date'].min()} .. {df_train['order_date'].max()}")
        print(f"TEST  2026 (seed={args.test_seed}): {len(df_test)} rows | {df_test['order_date'].min()} .. {df_test['order_date'].max()}")
    elif args.split == "train":
        df_orders = generate_orders(
            start_date=args.start_date or "2025-01-01",
            end_date=args.end_date or "2025-12-31",
            seed=args.seed,
            output_csv=args.output or (base_dir / "delay_train_2025.csv"),
        )
        print(f"TRAIN: {len(df_orders)} rows | {df_orders['order_date'].min()} .. {df_orders['order_date'].max()}")
    elif args.split == "test":
        df_orders = generate_orders(
            start_date=args.start_date or "2026-01-01",
            end_date=args.end_date or "2026-12-31",
            seed=args.test_seed,
            output_csv=args.output or (base_dir / "delay_test_2026.csv"),
        )
        print(f"TEST: {len(df_orders)} rows | {df_orders['order_date'].min()} .. {df_orders['order_date'].max()}")
    else:
        df_orders = generate_orders(
            start_date=args.start_date or "2025-01-01",
            end_date=args.end_date or "2025-12-31",
            seed=args.seed,
            output_csv=args.output or (base_dir / "epoxy_supply_chain_2025.csv"),
        )
        print(f"SINGLE: {len(df_orders)} rows | {df_orders['order_date'].min()} .. {df_orders['order_date'].max()}")