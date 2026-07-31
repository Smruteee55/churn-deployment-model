# Customer Churn Prediction — Deployed as a Scalable ML Web Service

An end-to-end project: train a customer-churn classification model, wrap it in a
production-style REST API, containerize it, and document the path to a
scalable cloud deployment.

> **Note on data:** public telecom-churn datasets weren't reachable from the
> build environment, so this project uses a synthetically generated dataset
> with realistic churn-driving relationships (contract type, tenure, monthly
> charges, support calls, etc.). The full pipeline — training, serialization,
> API, tests, and containerization — is real and runs end-to-end; swapping in
> a real dataset only requires pointing `train_model.py` at a new CSV with the
> same schema.

## Architecture

```
generate_data.py   -> data/telecom_churn.csv          (synthetic training data)
train_model.py      -> model/churn_pipeline.pkl        (trained sklearn Pipeline: preprocessing + RandomForest)
                     -> model/feature_schema.pkl        (expected input schema)
app/app.py           -> Flask REST API serving the model
tests/test_api.py    -> automated tests against the API
Dockerfile            -> containerizes the service behind gunicorn
```

## What this project demonstrates

1. **Model training & serialization** — a single scikit-learn `Pipeline` bundles preprocessing (scaling + one-hot encoding) and the classifier, so inference-time preprocessing is guaranteed identical to training time. Serialized with `joblib`.
2. **REST API service** — Flask app exposing `/health`, `/predict`, and `/predict/batch`, with input validation and clear error responses.
3. **Automated testing** — 5 tests covering health check, valid prediction, missing-field errors, and batch prediction, run against Flask's test client.
4. **Containerization** — a `Dockerfile` that installs dependencies and serves the app via `gunicorn` (production WSGI server, not Flask's dev server).
5. **Documented cloud deployment path** — see below for how this container would be shipped to AWS/GCP/Azure with CI/CD, monitoring, and security.

## Model performance

RandomForestClassifier, evaluated on a held-out 20% test split:

- **ROC-AUC: 0.83**
- See `outputs/model_evaluation_report.txt` for full precision/recall/F1 by class.

## How to run locally

```bash
pip install -r requirements.txt
python generate_data.py     # generate the synthetic dataset
python train_model.py       # train + save the model pipeline
python app/app.py           # start the API on http://localhost:5000
```

Test it:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": 2, "monthly_charges": 95.5, "support_calls_last_month": 4, "senior_citizen": 0, "contract_type": "Month-to-month", "internet_service": "Fiber optic", "tech_support": "No", "payment_method": "Electronic check", "partner": "No"}'
```

Run the test suite:

```bash
python -m pytest tests/ -v
```

## Running with Docker

```bash
docker build -t churn-api .
docker run -p 5000:5000 churn-api
```

## Path to cloud deployment (documented, not yet live)

1. **Container registry** — push the built image to AWS ECR / GCP Artifact Registry / Azure Container Registry.
2. **Compute** — deploy via a managed container service (AWS ECS/Fargate, GCP Cloud Run, or Azure Container Apps) for auto-scaling without managing servers.
3. **CI/CD** — GitHub Actions pipeline: on push to `main`, run tests → build image → push to registry → deploy.
4. **Monitoring** — CloudWatch / Cloud Monitoring for request latency, error rate, and resource usage; alert on elevated 4xx/5xx rates.
5. **Security** — HTTPS termination at the load balancer, API-key or OAuth-based auth on the `/predict` endpoints, IAM roles scoped to least privilege.
6. **Scaling** — auto-scaling policy based on request volume/CPU, so the service scales out under load and back down when idle.

## Tech stack

`Python`, `scikit-learn`, `Flask`, `gunicorn`, `Docker`, `pandas`, `NumPy`, `pytest`
