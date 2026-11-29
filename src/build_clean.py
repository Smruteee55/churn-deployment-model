"""Read the raw table, clean it, validate it, write the clean table."""

import logging

import pandas as pd
from pandera.errors import SchemaErrors
from sqlalchemy import text

from clean_data import clean
from ingest import TABLE as RAW_TABLE, get_engine
from schema import telco_schema

log = logging.getLogger("build_clean")
CLEAN_TABLE = "clean_telco"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = get_engine()

    with engine.connect() as conn:
        raw = pd.read_sql(text(f"SELECT * FROM {RAW_TABLE}"), conn)
    log.info("Read %d rows from %s", len(raw), RAW_TABLE)

    cleaned = clean(raw)

    try:
        telco_schema.validate(cleaned, lazy=True)  # lazy: report every failure, not just the first
    except SchemaErrors as err:
        log.error("Validation failed. Nothing was written.\n%s", err.failure_cases)
        raise SystemExit(1)
    log.info("Validation passed")

    with engine.begin() as conn:
        cleaned.to_sql(CLEAN_TABLE, conn, if_exists="replace", index=False, method="multi", chunksize=500)
        conn.execute(text(f"ALTER TABLE {CLEAN_TABLE} ADD PRIMARY KEY (customer_id)"))
        count = conn.execute(text(f"SELECT COUNT(*) FROM {CLEAN_TABLE}")).scalar_one()
    log.info("Wrote %d validated rows to %s", count, CLEAN_TABLE)


if __name__ == "__main__":
    main()