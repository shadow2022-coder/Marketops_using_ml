"""
train_sla_model.py

Trains SLA breach prediction models using:
1. Logistic Regression (baseline)
2. Random Forest (production model)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

import sys
sys.path.insert(0, "src")
from feature_engineering import (
    build_preprocessor,
    load_and_validate,
    ALL_FEATURE_COLS,
    get_feature_names,
)

TARGET     = "is_sla_breached"
MODEL_DIR  = "models"
REPORT_DIR = "reports"
DATA_PATH  = "data/trade_operations.csv"
SEED = 42


def evaluate_model(model, X_test, y_test, label: str) -> dict:
    """Same evaluation function as settlement — reusable pattern."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred).tolist()
    return {
        "model":            label,
        "roc_auc":          round(roc_auc_score(y_test, y_proba), 4),
        "avg_precision":    round(average_precision_score(y_test, y_proba), 4),
        "precision_class1": round(report["1"]["precision"], 4),
        "recall_class1":    round(report["1"]["recall"], 4),
        "f1_class1":        round(report["1"]["f1-score"], 4),
        "support_class1":   int(report["1"]["support"]),
        "confusion_matrix": cm,
    }


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("[SLA] Loading data ...")
    df = load_and_validate(DATA_PATH)

    X = df[ALL_FEATURE_COLS]
    y = df[TARGET]

    print(f"[SLA] Class distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    all_metrics = []

    # ── Model 1: Logistic Regression (Baseline) ───────────────────────────────
    print("\n[SLA] Training Logistic Regression baseline ...")

    lr_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier",   LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=SEED,
        )),
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_metrics = evaluate_model(lr_pipeline, X_test, y_test, "LogisticRegression")
    all_metrics.append(lr_metrics)

    print(f"  ROC-AUC: {lr_metrics['roc_auc']} | Avg Precision: {lr_metrics['avg_precision']}")

    joblib.dump(lr_pipeline, f"{MODEL_DIR}/sla_lr.pkl")
    print(f"  Saved → {MODEL_DIR}/sla_lr.pkl")

    # ── Model 2: Random Forest (Production Model) ─────────────────────────────
    print("\n[SLA] Training Random Forest ...")

    preprocessor = build_preprocessor()
    X_train_enc  = preprocessor.fit_transform(X_train, y_train)
    X_test_enc   = preprocessor.transform(X_test)

    rf_model = RandomForestClassifier(
        n_estimators=300,      # Number of trees
        max_depth=12,          # Max depth per tree
        min_samples_leaf=5,    # Minimum samples at each leaf — prevents overfitting
        # balanced_subsample recomputes class weights on each bootstrap sample
        # This is better than 'balanced' specifically for Random Forest
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,             # Use all CPU cores
    )
    rf_model.fit(X_train_enc, y_train)

    # Wrapper so evaluate_model works with raw features
    class RFWrapper:
        def __init__(self, prep, clf):
            self.preprocessor = prep
            self.clf = clf

        def predict(self, X):
            return self.clf.predict(self.preprocessor.transform(X))

        def predict_proba(self, X):
            return self.clf.predict_proba(self.preprocessor.transform(X))

    rf_wrapper = RFWrapper(preprocessor, rf_model)
    rf_metrics = evaluate_model(rf_wrapper, X_test, y_test, "RandomForest")
    all_metrics.append(rf_metrics)

    print(f"  ROC-AUC: {rf_metrics['roc_auc']} | Avg Precision: {rf_metrics['avg_precision']}")

    # ── Feature Importances ───────────────────────────────────────────────────
    # Extract feature names after fitting the preprocessor
    feature_names = get_feature_names(preprocessor)

    # feature_importances_ is built into Random Forest
    # Higher value = more useful for predicting SLA breach
    importances = rf_model.feature_importances_

    # zip pairs each feature name with its importance score
    # sorted() sorts by importance (second element of each tuple), highest first
    top_features = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True
    )[:15]

    print("\n[SLA] Top 15 most important features:")
    for name, importance in top_features:
        print(f"  {name:<50} {importance:.4f}")

    # Check this makes sense!
    # You expect exception_age_hours and sla_deadline_hours near the top
    # If they're not, something is wrong with your label generation

    # Save model and preprocessor separately (same reason as XGBoost — SHAP needs them)
    joblib.dump(preprocessor, f"{MODEL_DIR}/sla_preprocessor.pkl")
    joblib.dump(rf_model,     f"{MODEL_DIR}/sla_rf.pkl")
    print(f"\n  Saved → {MODEL_DIR}/sla_rf.pkl")
    print(f"  Saved → {MODEL_DIR}/sla_preprocessor.pkl")

    # ── Cross-Validation ──────────────────────────────────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X_full_enc = preprocessor.transform(X)
    cv_scores = cross_val_score(
        rf_model, X_full_enc, y, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    print(f"\n[SLA] 5-Fold CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Save Metrics Report ───────────────────────────────────────────────────
    report = {
        "target":          TARGET,
        "n_train":         len(X_train),
        "n_test":          len(X_test),
        "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_roc_auc_std":  round(float(cv_scores.std()), 4),
        "top_features": [
            {"feature": n, "importance": round(float(v), 5)}
            for n, v in top_features
        ],
        "models": all_metrics,
    }

    report_path = f"{REPORT_DIR}/sla_model_metrics.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[SLA] Metrics saved → {report_path}")
    return report


if __name__ == "__main__":
    train()