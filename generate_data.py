"""
Generates a realistic synthetic telecom customer-churn dataset.

Public churn datasets (e.g. Kaggle's Telco Customer Churn) aren't reachable
from this environment's network, so we simulate a dataset with the same
structure and realistic underlying relationships (tenure, contract type,
monthly charges, support calls, etc. driving churn probability). This keeps
the ML pipeline, API, and deployment code fully real and testable end-to-end.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 3000

contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
tenure_months = np.random.randint(0, 73, N)
monthly_charges = np.round(np.random.normal(65, 25, N).clip(18, 120), 2)
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20])
tech_support = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
)
support_calls_last_month = np.random.poisson(1.2, N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])

# Underlying churn probability driven by realistic risk factors
churn_logit = (
    -1.6
    + 1.8 * (contract_type == "Month-to-month")
    - 1.1 * (contract_type == "Two year")
    - 0.03 * tenure_months
    + 0.015 * (monthly_charges - 65)
    + 0.9 * (internet_service == "Fiber optic")
    - 0.6 * (tech_support == "Yes")
    + 0.35 * support_calls_last_month
    + 0.4 * senior_citizen
    - 0.25 * (partner == "Yes")
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "tenure_months": tenure_months,
    "contract_type": contract_type,
    "monthly_charges": monthly_charges,
    "internet_service": internet_service,
    "tech_support": tech_support,
    "payment_method": payment_method,
    "support_calls_last_month": support_calls_last_month,
    "senior_citizen": senior_citizen,
    "partner": partner,
    "churn": churn,
})

df.to_csv("data/telecom_churn.csv", index=False)
print(df.shape)
print(df["churn"].value_counts(normalize=True))
print(df.head())
