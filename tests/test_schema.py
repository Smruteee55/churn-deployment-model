import pandas as pd
import pytest
from pandera.errors import SchemaError

from churn.schema import telco_schema


def good_row(**overrides):
    row = {
        "customer_id": "0001-AAAAA", "gender": "Female", "senior_citizen": 0,
        "partner": "Yes", "dependents": "No", "tenure": 12, "phone_service": "Yes",
        "multiple_lines": "No", "internet_service": "DSL", "online_security": "No",
        "online_backup": "Yes", "device_protection": "No", "tech_support": "No",
        "streaming_tv": "No", "streaming_movies": "No", "contract": "Month-to-month",
        "paperless_billing": "Yes", "payment_method": "Mailed check",
        "monthly_charges": 50.0, "total_charges": 600.0, "churn": 0,
    }
    row.update(overrides)
    return row


def make_df(*rows):
    return pd.DataFrame(list(rows))


def test_valid_row_passes():
    telco_schema.validate(make_df(good_row()))


@pytest.mark.parametrize(
    "bad",
    [
        {"tenure": -1},
        {"contract": "Three year"},
        {"monthly_charges": 0.0},
        {"churn": 2},
        {"total_charges": -5.0},
        {"tenure": 0, "total_charges": 100.0},
    ],
)
def test_bad_values_are_rejected(bad):
    with pytest.raises(SchemaError):
        telco_schema.validate(make_df(good_row(**bad)))


def test_duplicate_customer_id_is_rejected():
    with pytest.raises(SchemaError):
        telco_schema.validate(make_df(good_row(), good_row()))


def test_missing_column_is_rejected():
    with pytest.raises(SchemaError):
        telco_schema.validate(make_df(good_row()).drop(columns=["contract"]))