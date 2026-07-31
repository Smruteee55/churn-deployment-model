"""
Automated tests for the churn-prediction API.
Run with: python -m pytest tests/ -v   (from project root)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from app import app  # noqa: E402


VALID_RECORD = {
    "tenure_months": 2,
    "monthly_charges": 95.5,
    "support_calls_last_month": 4,
    "senior_citizen": 0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "tech_support": "No",
    "payment_method": "Electronic check",
    "partner": "No",
}


def get_client():
    app.testing = True
    return app.test_client()


def test_health():
    client = get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_predict_valid_record():
    client = get_client()
    resp = client.post("/predict", json=VALID_RECORD)
    assert resp.status_code == 200
    body = resp.get_json()
    assert "churn_prediction" in body
    assert "churn_probability" in body
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"Low", "Medium", "High"}


def test_predict_missing_fields():
    client = get_client()
    resp = client.post("/predict", json={"tenure_months": 5})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_batch():
    client = get_client()
    resp = client.post("/predict/batch", json=[VALID_RECORD, VALID_RECORD])
    assert resp.status_code == 200
    body = resp.get_json()
    assert len(body) == 2


def test_predict_batch_invalid_payload():
    client = get_client()
    resp = client.post("/predict/batch", json={"not": "a list"})
    assert resp.status_code == 400


if __name__ == "__main__":
    test_health()
    test_predict_valid_record()
    test_predict_missing_fields()
    test_predict_batch()
    test_predict_batch_invalid_payload()
    print("All tests passed.")
