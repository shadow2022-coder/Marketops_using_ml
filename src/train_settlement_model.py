"""
train_settlement_model.py

Trains settlement failure prediction models.
Saves models to models/ and metrics to reports/.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Import our shared feature engineering
# sys.path tells Python where to look for modules
import sys
sys.path.insert(0, "src")
from feature_engineering import (
    build_preprocessor,
    load_and_validate,
    ALL_FEATURE_COLS,
    get_feature_names,
)

# Which column are we trying to predict?
TARGET = "is_settlement_failed"

# Where to save models and reports
MODEL_DIR  = "models"
REPORT_DIR = "reports"
DATA_PATH  = "data/trade_operations.csv"
SEED = 42


def evaluate_model(model, X_test, y_test, label: str) -> dict:
    """
    Calculates all the metrics we care about for a binary classifier.

    Parameters:
        model  — a trained model with .predict() and .predict_proba()
        X_test — test features (what the model sees)
        y_test — true labels (the right answers)
        label  — a name to identify this model in the report
    """
    # .predict() returns 0 or 1 for each trade
    y_pred = model.predict(X_test)

    # .predict_proba() returns [prob_class_0, prob_class_1] for each trade
    # [:, 1] takes the second column — probability of failure (class 1)
    y_proba = model.predict_proba(X_test)[:, 1]

    # classification_report gives precision, recall, f1 for each class
    # output_dict=True returns it as a Python dictionary we can work with
    report = classification_report(y_test, y_pred, output_dict=True)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    # TN = correctly predicted non-failure
    # FP = incorrectly flagged as failure (false alarm)
    # FN = missed a real failure (dangerous!)
    # TP = correctly predicted failure
    cm = confusion_matrix(y_test, y_pred).tolist()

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
    # Create output folders if they don't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("[Settlement] Loading data ...")
    df = load_and_validate(DATA_PATH)

    # X = features (inputs to the model)
    X = df[ALL_FEATURE_COLS]

    # y = labels (what we want to predict)
    y = df[TARGET]

    # Calculate class imbalance ratio for XGBoost
    # If 8400 trades are fine and 1600 failed, ratio = 8400/1600 = 5.25
    # This tells XGBoost: treat each failure as 5.25x more important
    pos_weight = (y == 0).sum() / (y == 1).sum()

    print(f"[Settlement] Class distribution:")
    print(y.value_counts())
    print(f"[Settlement] XGBoost pos_weight: {pos_weight:.2f}")

    # Split into training and test sets
    # test_size=0.20 → 20% for testing, 80% for training
    # random_state=42 → same split every run (reproducibility)
    # stratify=y → maintain the same class ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    print(f"[Settlement] Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    all_metrics = []

    # ── Model 1: Logistic Regression (Baseline) ───────────────────────────────
    print("\n[Settlement] Training Logistic Regression baseline ...")

    # Pipeline keeps preprocessor and model together
    # When you call lr_pipeline.fit(X_train, y_train):
    #   Step 1: preprocessor.fit_transform(X_train)
    #   Step 2: classifier.fit(transformed_X, y_train)
    lr_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier",   LogisticRegression(
            class_weight="balanced",  # Auto-adjust for class imbalance
            max_iter=1000,            # Max iterations to converge
            solver="lbfgs",           # Optimisation algorithm
            random_state=SEED,
        )),
    ])

    # Fit on training data ONLY
    lr_pipeline.fit(X_train, y_train)

    # Evaluate on test data (data the model has never seen)
    lr_metrics = evaluate_model(lr_pipeline, X_test, y_test, "LogisticRegression")
    all_metrics.append(lr_metrics)

    print(f"  ROC-AUC: {lr_metrics['roc_auc']} | Avg Precision: {lr_metrics['avg_precision']}")
    print(f"  Recall (failures caught): {lr_metrics['recall_class1']}")

    # Save as a single .pkl file — preprocessor + model together
    joblib.dump(lr_pipeline, f"{MODEL_DIR}/settlement_lr.pkl")
    print(f"  Saved → {MODEL_DIR}/settlement_lr.pkl")

    # ── Model 2: XGBoost (Production Model) ──────────────────────────────────
    print("\n[Settlement] Training XGBoost ...")

    # For XGBoost we save preprocessor and model SEPARATELY
    # Reason: SHAP needs direct access to the XGBoost model object
    preprocessor = build_preprocessor()

    # Fit the preprocessor on training data and transform it
    X_train_enc = preprocessor.fit_transform(X_train, y_train)

    # Only transform (don't refit!) the test data
    X_test_enc = preprocessor.transform(X_test)

    xgb_model = XGBClassifier(
        n_estimators=400,        # Number of trees to build
        max_depth=6,             # How deep each tree can grow (deeper = more complex)
        learning_rate=0.05,      # How much each tree corrects previous mistakes
        subsample=0.8,           # Each tree sees 80% of rows (adds randomness)
        colsample_bytree=0.8,    # Each tree sees 80% of features (adds randomness)
        scale_pos_weight=pos_weight,  # Handle class imbalance
        eval_metric="aucpr",     # Monitor PR-AUC during training
        random_state=SEED,
        n_jobs=-1,               # Use all CPU cores
    )

    # eval_set lets XGBoost print progress every 50 rounds
    xgb_model.fit(
        X_train_enc, y_train,
        eval_set=[(X_test_enc, y_test)],
        verbose=50,
    )

    # We need a wrapper so evaluate_model can call .predict() and .predict_proba()
    # on raw (unencoded) features — the same way the API will use it
    class XGBWrapper:
        """Wraps preprocessor + XGBoost so the API can call predict on raw data."""
        def __init__(self, prep, clf):
            self.preprocessor = prep
            self.clf = clf

        def predict(self, X):
            return self.clf.predict(self.preprocessor.transform(X))

        def predict_proba(self, X):
            return self.clf.predict_proba(self.preprocessor.transform(X))

    xgb_wrapper = XGBWrapper(preprocessor, xgb_model)
    xgb_metrics = evaluate_model(xgb_wrapper, X_test, y_test, "XGBoost")
    all_metrics.append(xgb_metrics)

    print(f"  ROC-AUC: {xgb_metrics['roc_auc']} | Avg Precision: {xgb_metrics['avg_precision']}")
    print(f"  Recall (failures caught): {xgb_metrics['recall_class1']}")

    # Save preprocessor and model separately
    joblib.dump(preprocessor, f"{MODEL_DIR}/settlement_preprocessor.pkl")
    joblib.dump(xgb_model,    f"{MODEL_DIR}/settlement_xgb.pkl")
    print(f"  Saved → {MODEL_DIR}/settlement_xgb.pkl")
    print(f"  Saved → {MODEL_DIR}/settlement_preprocessor.pkl")

    # ── Cross-Validation ──────────────────────────────────────────────────────
    # CV trains and evaluates the model 5 times on different data splits
    # This tells you if your score was lucky or genuinely stable
    print("\n[Settlement] Running 5-fold cross-validation ...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Need full encoded dataset for CV
    X_full_enc = preprocessor.transform(X)

    cv_scores = cross_val_score(
        xgb_model, X_full_enc, y,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    print(f"  CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    # If std is > 0.03, your model is unstable — investigate why

    # ── Save Metrics Report ───────────────────────────────────────────────────
    report = {
        "target":              TARGET,
        "n_train":             len(X_train),
        "n_test":              len(X_test),
        "cv_roc_auc_mean":     round(float(cv_scores.mean()), 4),
        "cv_roc_auc_std":      round(float(cv_scores.std()), 4),
        "models":              all_metrics,
    }

    report_path = f"{REPORT_DIR}/settlement_model_metrics.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[Settlement] Metrics saved → {report_path}")
    return report


# Only runs when you execute this file directly
if __name__ == "__main__":
    train()