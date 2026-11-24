"""Pick a decision threshold from training data, then evaluate once on the test set."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from compare_models import DATA_PATH, SEED, build_preprocessor

MODEL_PATH = Path("model/churn_pipeline.joblib")
METRICS_PATH = Path("outputs/final_metrics.json")
MIN_PRECISION = 0.50  # business rule: at least half of flagged customers are real churners


def pick_threshold(y_true, proba, min_precision):
    """Highest-recall threshold whose precision stays at or above min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        raise ValueError("No threshold reaches the minimum precision")
    best = int(np.argmax(np.where(ok, recall[:-1], -1)))
    return float(thresholds[best])


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    # Step 1: choose the threshold using out-of-fold predictions (training data only).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_train, oof, MIN_PRECISION)

    # Step 2: fit on all training data and look at the test set once.
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "model": "logistic_regression",
        "threshold": round(threshold, 3),
        "min_precision_rule": MIN_PRECISION,
        "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
        "test_pr_auc": round(average_precision_score(y_test, proba), 3),
        "test_precision": round(precision_score(y_test, pred), 3),
        "test_recall": round(recall_score(y_test, pred), 3),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()