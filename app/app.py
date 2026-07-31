"""
REST API to serve the churn-prediction model.

Endpoints:
  GET  /health   -> service liveness check
  POST /predict  -> single-record prediction
  POST /predict/batch -> multi-record prediction
"""

import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_pipeline.pkl")
SCHEMA_PATH = os.path.join(BASE_DIR, "model", "feature_schema.pkl")

pipeline = joblib.load(MODEL_PATH)
schema = joblib.load(SCHEMA_PATH)
REQUIRED_FIELDS = schema["numeric"] + schema["categorical"]


def validate_payload(record: dict):
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        return f"Missing required fields: {missing}"
    return None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": pipeline is not None})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400

    record_df = pd.DataFrame([{k: payload[k] for k in REQUIRED_FIELDS}])
    proba = pipeline.predict_proba(record_df)[0, 1]
    prediction = int(proba >= 0.5)

    return jsonify({
        "churn_prediction": prediction,
        "churn_probability": round(float(proba), 4),
        "risk_band": "High" if proba >= 0.6 else "Medium" if proba >= 0.3 else "Low",
    })


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    payload = request.get_json(force=True, silent=True)
    if not isinstance(payload, list):
        return jsonify({"error": "Request body must be a JSON array of records"}), 400

    for i, record in enumerate(payload):
        error = validate_payload(record)
        if error:
            return jsonify({"error": f"Record {i}: {error}"}), 400

    df = pd.DataFrame([{k: r[k] for k in REQUIRED_FIELDS} for r in payload])
    probas = pipeline.predict_proba(df)[:, 1]
    results = [
        {
            "churn_prediction": int(p >= 0.5),
            "churn_probability": round(float(p), 4),
            "risk_band": "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low",
        }
        for p in probas
    ]
    return jsonify(results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
