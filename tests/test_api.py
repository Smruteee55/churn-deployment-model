import json

import pytest

from churn.api import METADATA_PATH, Customer, create_app

LOW_RISK = {
    "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes",
    "tenure": 60, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "DSL", "online_security": "Yes", "online_backup": "Yes",
    "device_protection": "Yes", "tech_support": "Yes", "streaming_tv": "No",
    "streaming_movies": "No", "contract": "Two year", "paperless_billing": "No",
    "payment_method": "Credit card (automatic)", "monthly_charges": 40.0,
    "total_charges": 2400.0,
}

HIGH_RISK = {
    **LOW_RISK, "senior_citizen": 1, "partner": "No", "dependents": "No", "tenure": 1,
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No", "contract": "Month-to-month",
    "paperless_billing": "Yes", "payment_method": "Electronic check",
    "monthly_charges": 95.0, "total_charges": 95.0,
}


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_model_info_has_metadata(client):
    data = client.get("/model-info").get_json()
    assert 0 < data["threshold"] < 1
    assert len(data["features"]) == 19
    assert "roc_auc" in data["test_metrics"]


def test_customer_fields_match_model_features():
    saved = json.loads(METADATA_PATH.read_text())["features"]
    assert set(Customer.model_fields) == set(saved)


def test_predict_valid_customer(client):
    response = client.post("/predict", json=LOW_RISK)
    assert response.status_code == 200
    data = response.get_json()
    assert 0 <= data["risk_score"] <= 1
    assert data["risk_band"] in {"Low", "Medium", "High"}
    assert isinstance(data["flagged"], bool)


def test_risky_profile_scores_higher_than_safe_profile(client):
    low = client.post("/predict", json=LOW_RISK).get_json()["risk_score"]
    high = client.post("/predict", json=HIGH_RISK).get_json()["risk_score"]
    assert high > low


@pytest.mark.parametrize(
    "change",
    [
        {"contract": "Three year"},
        {"tenure": -1},
        {"tenure": "abc"},
        {"monthly_charges": 0},
        {"unknown_field": 1},
        {"tenure": 0, "total_charges": 100.0},
    ],
)
def test_invalid_input_is_rejected(client, change):
    response = client.post("/predict", json={**LOW_RISK, **change})
    assert response.status_code == 422
    assert response.get_json()["error"] == "Invalid input"


def test_missing_field_is_rejected(client):
    incomplete = {k: v for k, v in LOW_RISK.items() if k != "contract"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_non_json_body_is_rejected(client):
    response = client.post("/predict", data="not json", content_type="application/json")
    assert response.status_code == 400


def test_batch_predict(client):
    response = client.post("/predict/batch", json={"customers": [LOW_RISK, HIGH_RISK]})
    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 2


def test_batch_with_one_bad_customer_is_rejected(client):
    bad = {**HIGH_RISK, "contract": "Three year"}
    response = client.post("/predict/batch", json={"customers": [LOW_RISK, bad]})
    assert response.status_code == 422
    # the error says which customer in the list was wrong (index 1)
    assert response.get_json()["details"][0]["loc"][:2] == ["customers", 1]


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422