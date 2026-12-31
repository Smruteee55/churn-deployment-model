"""Cleaning functions for the raw Telco data."""

import re

import pandas as pd


def to_snake_case(name: str) -> str:
    """customerID -> customer_id, StreamingTV -> streaming_tv."""
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [to_snake_case(c) for c in df.columns]

    # total_charges arrives as text because a few cells are blank spaces.
    df["total_charges"] = pd.to_numeric(df["total_charges"].str.strip(), errors="coerce")

    # Customers with tenure 0 have not been billed yet, so their total is 0.
    # Any other missing value is unexpected, so fail instead of guessing.
    new_customer = df["tenure"] == 0
    df.loc[new_customer & df["total_charges"].isna(), "total_charges"] = 0.0
    if df["total_charges"].isna().any():
        raise ValueError("Unexpected missing total_charges outside tenure 0 rows")

    df["churn"] = df["churn"].map({"Yes": 1, "No": 0})
    return df