"""Central configuration: paths, constants, database connection, logging."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

RAW_CSV = ROOT / "data" / "raw" / "telco_churn.csv"
MODEL_PATH = ROOT / "model" / "churn_pipeline.joblib"
METADATA_PATH = ROOT / "model" / "model_metadata.json"
TOP_FEATURES_PATH = ROOT / "outputs" / "top_features.csv"
COMPARISON_PATH = ROOT / "outputs" / "model_comparison.csv"

RAW_TABLE = "raw_telco"
CLEAN_TABLE = "clean_telco"
SEED = 42


def get_engine():
    """Database connection built from the .env file. Fails after 10s if unreachable."""
    url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        database=os.environ["POSTGRES_DB"],
    )
    return create_engine(url, connect_args={"connect_timeout": 10})


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")