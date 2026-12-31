"""Load the raw Telco CSV into Postgres. Safe to re-run."""

import logging

import pandas as pd
from sqlalchemy import text

from churn.clean import to_snake_case
from churn.config import RAW_CSV, RAW_TABLE, get_engine, setup_logging

log = logging.getLogger(__name__)

# Raw layer: values are stored as they arrived. total_charges stays TEXT
# because the source has blank cells; cleaning happens in the next stage.
CREATE_SQL = f"""
CREATE TABLE IF NOT EXISTS {RAW_TABLE} (
    customer_id        TEXT PRIMARY KEY,
    gender             TEXT,
    senior_citizen     INTEGER,
    partner            TEXT,
    dependents         TEXT,
    tenure             INTEGER,
    phone_service      TEXT,
    multiple_lines     TEXT,
    internet_service   TEXT,
    online_security    TEXT,
    online_backup      TEXT,
    device_protection  TEXT,
    tech_support       TEXT,
    streaming_tv       TEXT,
    streaming_movies   TEXT,
    contract           TEXT,
    paperless_billing  TEXT,
    payment_method     TEXT,
    monthly_charges    DOUBLE PRECISION,
    total_charges      TEXT,
    churn              TEXT
)
"""


def main() -> None:
    setup_logging()

    df = pd.read_csv(RAW_CSV)
    df.columns = [to_snake_case(c) for c in df.columns]
    log.info("Read %d rows from %s", len(df), RAW_CSV)

    if not df["customer_id"].is_unique:
        raise ValueError("customer_id is not unique in the source file")

    engine = get_engine()
    # One transaction: if anything fails, the table keeps its previous contents.
    with engine.begin() as conn:
        conn.execute(text(CREATE_SQL))
        conn.execute(text(f"TRUNCATE TABLE {RAW_TABLE}"))
        df.to_sql(RAW_TABLE, conn, if_exists="append", index=False, method="multi", chunksize=500)
        loaded = conn.execute(text(f"SELECT COUNT(*) FROM {RAW_TABLE}")).scalar_one()

    if loaded != len(df):
        raise RuntimeError(f"Row count mismatch: read {len(df)}, loaded {loaded}")
    log.info("Loaded %d rows into %s", loaded, RAW_TABLE)


if __name__ == "__main__":
    main()