"""Data contract for the cleaned Telco table. Rules come from the observed data."""

import pandera.pandas as pa

YES_NO = ["No", "Yes"]
YES_NO_NO_SERVICE = ["No", "No internet service", "Yes"]


def _category(values):
    """A text column that may only hold the listed values."""
    return pa.Column(checks=pa.Check.isin(values), nullable=False)


telco_schema = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(unique=True, nullable=False),
        "gender": _category(["Female", "Male"]),
        "senior_citizen": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "partner": _category(YES_NO),
        "dependents": _category(YES_NO),
        "tenure": pa.Column(int, pa.Check.in_range(0, 120), nullable=False),
        "phone_service": _category(YES_NO),
        "multiple_lines": _category(["No", "No phone service", "Yes"]),
        "internet_service": _category(["DSL", "Fiber optic", "No"]),
        "online_security": _category(YES_NO_NO_SERVICE),
        "online_backup": _category(YES_NO_NO_SERVICE),
        "device_protection": _category(YES_NO_NO_SERVICE),
        "tech_support": _category(YES_NO_NO_SERVICE),
        "streaming_tv": _category(YES_NO_NO_SERVICE),
        "streaming_movies": _category(YES_NO_NO_SERVICE),
        "contract": _category(["Month-to-month", "One year", "Two year"]),
        "paperless_billing": _category(YES_NO),
        "payment_method": _category(
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
            ]
        ),
        "monthly_charges": pa.Column(float, [pa.Check.gt(0), pa.Check.le(500)], nullable=False),
        "total_charges": pa.Column(float, pa.Check.ge(0), nullable=False),
        "churn": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    checks=pa.Check(
        lambda df: (df.loc[df["tenure"] == 0, "total_charges"] == 0).all(),
        error="customers with tenure 0 must have total_charges of 0",
    ),
    strict=True,  # unexpected or missing columns are errors
)