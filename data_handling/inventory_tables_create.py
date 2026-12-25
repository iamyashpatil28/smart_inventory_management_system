import os
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.getenv(
    "EDI_DB_URL",
    "mysql+pymysql://root:yash@1234@127.0.0.1:3306/edi_inventory",
)
engine = create_engine(DB_URL, future=True, pool_pre_ping=True)

CLIENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS warehouses (
    warehouse_id VARCHAR(32) PRIMARY KEY,
    warehouse_capacity_kg DECIMAL(12,3) NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    part_id VARCHAR(32) PRIMARY KEY,
    part_name VARCHAR(128) NOT NULL,
    warehouse_id VARCHAR(32) NOT NULL,
    stream_name VARCHAR(64) NOT NULL,
    min_order_qty_kg DECIMAL(12,3) NOT NULL,
    pack_size_kg DECIMAL(12,3) NOT NULL,
    shelf_life_days INT NOT NULL,
    FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS demand_history (
    week_start DATE NOT NULL,
    part_id VARCHAR(32) NOT NULL,
    baseline_weekly_kg DECIMAL(12,3) NOT NULL,
    actual_weekly_kg DECIMAL(12,3) NOT NULL,
    is_spike TINYINT NOT NULL DEFAULT 0,
    PRIMARY KEY (week_start, part_id),
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS shipment_history (
    shipment_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    part_id VARCHAR(32) NOT NULL,
    supplier_tier VARCHAR(32) NOT NULL,
    supplier_name VARCHAR(128) NOT NULL,
    order_date DATE NOT NULL,
    expected_lead_days DECIMAL(10,3) NOT NULL,
    delay_days DECIMAL(10,3) NOT NULL,
    actual_arrival_date DATE NULL,
    order_qty_kg DECIMAL(12,3) NOT NULL,
    batch_id VARCHAR(64) NULL UNIQUE,
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS inventory_batches (
    batch_id VARCHAR(64) PRIMARY KEY,
    part_id VARCHAR(32) NOT NULL,
    qty_kg DECIMAL(12,3) NOT NULL,
    expiry_date DATE NOT NULL,
    expiry_estimated TINYINT NOT NULL DEFAULT 0,
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS incoming_orders (
    order_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    batch_id VARCHAR(64) NOT NULL UNIQUE,
    part_id VARCHAR(32) NOT NULL,
    qty_kg DECIMAL(12,3) NOT NULL,
    expected_arrival_date DATE NOT NULL,
    actual_arrival_date DATE NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'in_transit',
    expiry_date DATE NULL,
    expiry_estimated TINYINT NOT NULL DEFAULT 1,
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS reuse_bins (
    part_id VARCHAR(32) NOT NULL,
    grade TINYINT NOT NULL,
    qty_kg DECIMAL(12,3) NOT NULL DEFAULT 0,
    PRIMARY KEY (part_id, grade),
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS daily_runs (
    run_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    run_date DATE NOT NULL,
    run_key VARCHAR(128) NOT NULL UNIQUE,
    status VARCHAR(32) NOT NULL DEFAULT 'running',
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP NULL
);

CREATE TABLE IF NOT EXISTS daily_forecasts (
    run_date DATE NOT NULL,
    part_id VARCHAR(32) NOT NULL,
    run_id BIGINT UNSIGNED NULL,
    predicted_weekly_demand_kg DECIMAL(12,3) NULL,
    demand_std_kg DECIMAL(12,3) NULL,
    spike_expected TINYINT NOT NULL DEFAULT 0,
    predicted_delay_days DECIMAL(10,3) NULL,
    delay_p10 DECIMAL(10,3) NULL,
    delay_p90 DECIMAL(10,3) NULL,
    PRIMARY KEY (run_date, part_id),
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY (run_id) REFERENCES daily_runs(run_id)
        ON UPDATE CASCADE ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS stock_movements (
    movement_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    run_id BIGINT UNSIGNED NULL,
    occurred_on DATE NOT NULL,
    part_id VARCHAR(32) NOT NULL,
    source_ref VARCHAR(64) NOT NULL,
    movement_type VARCHAR(32) NOT NULL,
    delta_kg DECIMAL(12,3) NOT NULL,
    FOREIGN KEY (part_id) REFERENCES products(part_id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY (run_id) REFERENCES daily_runs(run_id)
        ON UPDATE CASCADE ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS run_logs (
    log_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    run_id BIGINT UNSIGNED NOT NULL,
    warehouse_id VARCHAR(32) NULL,
    part_id VARCHAR(32) NULL,
    event_type VARCHAR(32) NOT NULL,
    message TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES daily_runs(run_id)
        ON UPDATE CASCADE ON DELETE CASCADE
);
"""

# Temporary rename maps for ML pipelines only (never written back to DB)
DEMAND_MODEL_RENAME = {
    "stream_name": "stream_id",
    "warehouse_capacity_kg": "warehouse_cap_kg",
    "baseline_weekly_kg": "weekly_baseline_kg",
    "actual_weekly_kg": "weekly_demand_kg",
    "is_spike": "is_weekly_spike",
}

DELAY_MODEL_RENAME = {
    "warehouse_capacity_kg": "warehouse_cap_kg",
    "min_order_qty_kg": "moq_kg",
    "pack_size_kg": "pack_kg",
}


def init_db(eng=engine) -> None:
    statements = [s.strip() for s in CLIENT_SCHEMA_SQL.split(";") if s.strip()]
    with eng.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def read_df(sql: str, params: dict | None = None, eng=engine) -> pd.DataFrame:
    return pd.read_sql(text(sql), con=eng, params=params or {})


def write_df(df: pd.DataFrame, table: str, if_exists: str = "append", eng=engine) -> None:
    df.to_sql(table, con=eng, if_exists=if_exists, index=False, method="multi", chunksize=1000)


def enrich_forecasts_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived forecast metrics in memory for UI/planning without storing duplicates."""
    out = df.copy()
    if "predicted_weekly_demand_kg" in out.columns:
        out["predicted_daily_demand_kg"] = out["predicted_weekly_demand_kg"] / 7.0
    if {"delay_p10", "delay_p90"}.issubset(out.columns):
        out["delay_spread_80_days"] = out["delay_p90"] - out["delay_p10"]
        out["sigma_l_approx_days"] = out["delay_spread_80_days"] / 2.56
    return out


def to_model_df(
    df: pd.DataFrame,
    rename_map: dict[str, str],
    sku_alias: dict[str, str] | None = None,
) -> pd.DataFrame:
    out = df.rename(columns=rename_map).copy()
    if sku_alias and "part_id" in out.columns:
        out["part_id"] = out["part_id"].replace(sku_alias)
    return out


if __name__ == "__main__":
    init_db()
    with engine.connect() as conn:
        print("Active DB:", conn.execute(text("SELECT DATABASE()")).scalar_one())
    print(read_df("SHOW TABLES"))