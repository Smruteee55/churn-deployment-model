"""Train the final model from the clean table and save it with metadata."""

import hashlib
import json
import logging
from datetime import datetime, timezone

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
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from churn.config import METADATA_PATH, MODEL_PATH, SEED, TOP_FEATURES_PATH, setup_logging
from churn.data import load_clean, split
from churn.features import build_preprocessor

log = logging.getLogger(__name__)
MIN_PRECISION = 0.50  # business rule: at least half of flagged customers are real churners


def pick_threshold(y_true, proba, min_precision: float) -> float:
    """Highest-recall threshold whose precision stays at or above min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        raise ValueError("No threshold reaches the minimum precision")
    best = int(np.argmax(np.where(ok, recall[:-1], -1)))
    return float(thresholds[best])


def data_fingerprint(df: pd.DataFrame) -> str:
    """Short hash of the training data, so a model can be tied to the data it saw."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]


def main() -> None:
    setup_logging()
    df = load_clean()
    X_train, X_test, y_train, y_test = split(df)

    pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    # Step 1: choose the threshold from out-of-fold predictions (training data only).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_train, oof, MIN_PRECISION)

    # Step 2: fit on all training data and look at the test set once.
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    metadata = {
        "model": "logistic_regression (class_weight=balanced)",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data_fingerprint": data_fingerprint(df),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": list(X_train.columns),
        "threshold": round(threshold, 3),
        "min_precision_rule": MIN_PRECISION,
        "test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 3),
            "precision": round(float(precision_score(y_test, pred)), 3),
            "recall": round(float(recall_score(y_test, pred)), 3),
        },
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    # Which inputs push the churn risk score up or down (logistic regression is explainable).
    names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    top = pd.DataFrame({"feature": names, "coefficient": coefs})
    top = top.reindex(top["coefficient"].abs().sort_values(ascending=False).index)
    TOP_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(TOP_FEATURES_PATH, index=False)

    print(json.dumps(metadata, indent=2))
    print("\nStrongest drivers of the risk score:")
    print(top.head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()