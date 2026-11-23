"""Clean the raw IBM Telco churn data and save a model-ready CSV."""

import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/telco_churn.csv")
OUT_PATH = Path("data/processed/telco_clean.csv")


def to_snake_case(name: str) -> str:
    """customerID -> customer_id, StreamingTV -> streaming_tv."""
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [to_snake_case(c) for c in df.columns]

    # TotalCharges is text because a few cells are blank spaces.
    df["total_charges"] = pd.to_numeric(df["total_charges"].str.strip(), errors="coerce")

    # Customers with tenure 0 have not been billed yet, so their total is 0.
    # Any other missing value is unexpected, so fail instead of guessing.
    new_customer = df["tenure"] == 0
    df.loc[new_customer & df["total_charges"].isna(), "total_charges"] = 0.0
    if df["total_charges"].isna().any():
        raise ValueError("Unexpected missing total_charges outside tenure 0 rows")

    df["churn"] = df["churn"].map({"Yes": 1, "No": 0})
    return df


def check(df: pd.DataFrame) -> None:
    assert df["customer_id"].is_unique, "duplicate customer_id"
    assert df.isna().sum().sum() == 0, "missing values remain"
    assert set(df["churn"].unique()) == {0, 1}, "churn must be 0/1"


if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    cleaned = clean(raw)
    check(cleaned)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH}  shape={cleaned.shape}")
    print(f"Churn rate: {cleaned['churn'].mean():.3f}")