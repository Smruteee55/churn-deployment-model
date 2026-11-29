"""Compare a baseline and three models with stratified 5-fold cross-validation."""

import logging

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn.config import COMPARISON_PATH, SEED, setup_logging
from churn.data import load_clean, split
from churn.features import build_preprocessor

log = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    df = load_clean()
    # The test set stays locked away. All comparison below uses training data only.
    X_train, X_test, y_train, y_test = split(df)
    log.info("Train %s, test %s, churn rate train %.3f / test %.3f",
             X_train.shape, X_test.shape, y_train.mean(), y_test.mean())

    models = {
        "dummy_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=SEED,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    for name, model in models.items():
        # Preprocessing lives inside the Pipeline, so each fold fits its own
        # scaler and encoder on that fold's training part only (no leakage).
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            scores = res[f"test_{metric}"]
            row[metric] = scores.mean()
            row[f"{metric}_std"] = scores.std()
        rows.append(row)
        log.info("done: %s", name)

    results = pd.DataFrame(rows).round(3)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(COMPARISON_PATH, index=False)
    print("\n5-fold CV on the training set (precision and recall at threshold 0.5):")
    print(results[["model", "roc_auc", "pr_auc", "precision", "recall"]].to_string(index=False))


if __name__ == "__main__":
    main()