"""
Train a customer-churn classification model and serialize it (+ its
preprocessing pipeline) for deployment behind a REST API.
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_calls_last_month", "senior_citizen"]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "tech_support", "payment_method", "partner"]

df = pd.read_csv("data/telecom_churn.csv")
X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), NUMERIC_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
])

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

report = classification_report(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(report)
print(f"ROC-AUC: {auc:.4f}")

with open("outputs/model_evaluation_report.txt", "w") as f:
    f.write("CHURN MODEL EVALUATION REPORT\n")
    f.write("=" * 40 + "\n\n")
    f.write(report)
    f.write(f"\nROC-AUC: {auc:.4f}\n")

# Serialize the full pipeline (preprocessing + model) as a single artifact —
# guarantees identical preprocessing at inference time.
joblib.dump(pipeline, "model/churn_pipeline.pkl")
joblib.dump({"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES}, "model/feature_schema.pkl")

print("\nSaved model/churn_pipeline.pkl and model/feature_schema.pkl")
