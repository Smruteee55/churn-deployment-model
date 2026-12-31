"""Flask API that serves the churn risk model. Loads the saved model once at startup."""

import json
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import sklearn
from flask import Flask, jsonify, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

# The API needs only the saved model and its metadata, never the database.
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "churn_pipeline.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", ROOT / "model" / "model_metadata.json"))
MAX_BATCH = 1000

YesNo = Literal["No", "Yes"]
YesNoNoInternet = Literal["No", "No internet service", "Yes"]


class Customer(BaseModel):
    """One customer. Checked before it ever reaches the model."""

    model_config = ConfigDict(extra="forbid")  # unknown fields are errors

    gender: Literal["Female", "Male"]
    senior_citizen: Literal[0, 1]
    partner: YesNo
    dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    phone_service: YesNo
    multiple_lines: Literal["No", "No phone service", "Yes"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: YesNoNoInternet
    online_backup: YesNoNoInternet
    device_protection: YesNoNoInternet
    tech_support: YesNoNoInternet
    streaming_tv: YesNoNoInternet
    streaming_movies: YesNoNoInternet
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    monthly_charges: float = Field(gt=0, le=500)
    total_charges: float = Field(ge=0)

    @model_validator(mode="after")
    def new_customers_have_no_charges(self):
        if self.tenure == 0 and self.total_charges != 0:
            raise ValueError("total_charges must be 0 when tenure is 0")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


def risk_band(score: float, threshold: float) -> str:
    """High at or above the saved threshold, Medium at or above half of it."""
    if score >= threshold:
        return "High"
    if score >= threshold / 2:
        return "Medium"
    return "Low"


def _details(err: ValidationError) -> list[dict]:
    return err.errors(include_url=False, include_context=False, include_input=False)


def create_app(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> Flask:
    app = Flask(__name__)

    model = joblib.load(model_path)  # loaded once, not on every request
    metadata = json.loads(Path(metadata_path).read_text())
    if metadata["sklearn_version"] != sklearn.__version__:
        log.warning(
            "Model was trained with scikit-learn %s but %s is installed",
            metadata["sklearn_version"], sklearn.__version__,
        )
    features = metadata["features"]
    threshold = metadata["threshold"]

    def score(customers: list[Customer]) -> list[dict]:
        frame = pd.DataFrame([c.model_dump() for c in customers])[features]
        probabilities = model.predict_proba(frame)[:, 1]
        return [
            {
                "risk_score": round(float(p), 4),
                "risk_band": risk_band(float(p), threshold),
                "flagged": bool(p >= threshold),
            }
            for p in probabilities
        ]

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/model-info")
    def model_info():
        return jsonify(metadata)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Request body must be a JSON object"), 400
        try:
            customer = Customer.model_validate(payload)
        except ValidationError as err:
            return jsonify(error="Invalid input", details=_details(err)), 422
        return jsonify(score([customer])[0])

    @app.post("/predict/batch")
    def predict_batch():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Request body must be a JSON object"), 400
        try:
            batch = BatchRequest.model_validate(payload)
        except ValidationError as err:
            return jsonify(error="Invalid input", details=_details(err)), 422
        return jsonify(predictions=score(batch.customers))

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(error="Not found"), 404

    @app.errorhandler(405)
    def method_not_allowed(_):
        return jsonify(error="Method not allowed"), 405

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=5000)