"""Load the validated clean table and split it into train and test sets."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import text

from churn.config import CLEAN_TABLE, SEED, get_engine


def load_clean() -> pd.DataFrame:
    # ORDER BY makes the row order, and therefore the split, reproducible.
    with get_engine().connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM {CLEAN_TABLE} ORDER BY customer_id"), conn)


def split(df: pd.DataFrame):
    """80/20 stratified split. customer_id is an identifier, not a feature."""
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)