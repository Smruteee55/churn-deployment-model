"""Load the raw Telco CSV into Postgres. Safe to re-run."""

import logging
import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from clean_data import RAW_PATH, to_snake_case

log = logging.getLogger("ingest")
TABLE = "raw_telco"

# Raw layer: values are stored as they arrived. total_charges stays TEXT
# because the source has blank cells; cleaning happens in the next stage.
CREATE_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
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


def get_engine():
    load_dotenv()
    url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        database=os.environ["POSTGRES_DB"],
    )
    return create_engine(url, connect_args={"connect_timeout": 10})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = pd.read_csv(RAW_PATH)
    df.columns = [to_snake_case(c) for c in df.columns]
    log.info("Read %d rows from %s", len(df), RAW_PATH)

    if not df["customer_id"].is_unique:
        raise ValueError("customer_id is not unique in the source file")

    engine = get_engine()
    # One transaction: if anything fails, the table keeps its previous contents.
    with engine.begin() as conn:
        conn.execute(text(CREATE_SQL))
        conn.execute(text(f"TRUNCATE TABLE {TABLE}"))
        df.to_sql(TABLE, conn, if_exists="append", index=False, method="multi", chunksize=500)
        loaded = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE}")).scalar_one()

    if loaded != len(df):
        raise RuntimeError(f"Row count mismatch: read {len(df)}, loaded {loaded}")
    log.info("Loaded %d rows into %s", loaded, TABLE)


if __name__ == "__main__":
    main()