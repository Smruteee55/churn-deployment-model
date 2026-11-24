"""Compare a baseline and three real models with stratified cross-validation."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/processed/telco_clean.csv")
OUT_PATH = Path("outputs/model_comparison.csv")
SEED = 42
NUMERIC = ["tenure", "monthly_charges", "total_charges"]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode everything else."""
    categorical = [c for c in X.columns if c not in NUMERIC]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    # customer_id is an identifier, not a signal, so it is not a feature.
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]

    # The test set is locked away. All comparison below uses the training data only.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Churn rate  train: {y_train.mean():.3f}  test: {y_test.mean():.3f}\n")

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
        # The preprocessing lives inside the Pipeline, so each CV fold fits its
        # scaler and encoder on that fold's training part only (no leakage).
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            scores = res[f"test_{metric}"]
            row[metric] = scores.mean()
            row[f"{metric}_std"] = scores.std()
        rows.append(row)
        print(f"done: {name}")

    results = pd.DataFrame(rows).round(3)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_PATH, index=False)
    print("\n5-fold CV on the training set (precision and recall at threshold 0.5):")
    print(results[["model", "roc_auc", "pr_auc", "precision", "recall"]].to_string(index=False))


if __name__ == "__main__":
    main()