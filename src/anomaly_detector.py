"""
anomaly_detector.py

Unsupervised anomaly detection using Isolation Forest.
Flags trades that look operationally unusual:
- Abnormally large notional for this counterparty
- Unusual product/region/currency combinations
- Potential data entry errors
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import sys
sys.path.insert(0, "src")
from feature_engineering import (
    build_preprocessor,
    load_and_validate,
    ALL_FEATURE_COLS,
)

MODEL_DIR  = "models"
REPORT_DIR = "reports"
DATA_PATH  = "data/trade_operations.csv"
SEED = 42

# Our estimate of what % of trades are genuinely anomalous
# In a real trading environment, 3-7% is realistic
CONTAMINATION = 0.05


def train_anomaly_detector():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("[Anomaly] Loading data ...")
    df = load_and_validate(DATA_PATH)
    X  = df[ALL_FEATURE_COLS]

    # Encode features — Isolation Forest needs numbers, not text
    print("[Anomaly] Encoding features ...")
    preprocessor = build_preprocessor()

    # For anomaly detection, we fit on the FULL dataset
    # There are no labels, so there's no train/test split concept here
    # We're learning what "normal" looks like from all available data
    X_enc = preprocessor.fit_transform(X)

    print(f"[Anomaly] Training Isolation Forest on {len(X_enc):,} trades ...")
    iso_model = IsolationForest(
        n_estimators=200,        # Number of isolation trees
        max_samples="auto",      # Samples per tree (auto = min(256, n_samples))
        contamination=CONTAMINATION,  # Expected % of anomalies
        random_state=SEED,
        n_jobs=-1,
    )
    iso_model.fit(X_enc)

    # decision_function returns anomaly scores
    # More NEGATIVE = more anomalous (further from normal)
    # Close to 0 or positive = normal
    scores = iso_model.decision_function(X_enc)

    # predict() returns -1 for anomaly, +1 for normal
    predictions = iso_model.predict(X_enc)

    n_anomalies = int((predictions == -1).sum())
    print(f"[Anomaly] Flagged {n_anomalies:,} anomalies ({n_anomalies/len(X):.2%})")

    # Add scores to dataframe so we can inspect what got flagged
    df["anomaly_score"] = scores
    df["is_anomaly"]    = (predictions == -1).astype(int)

    # Show the 5 most anomalous trades
    top_anomalies = (
        df[df["is_anomaly"] == 1]
        .nsmallest(5, "anomaly_score")  # Lowest (most negative) scores first
        [[
            "trade_id", "asset_class", "notional_amount",
            "exception_type", "counterparty_risk_score", "anomaly_score"
        ]]
    )
    print("\n[Anomaly] Top 5 most anomalous trades:")
    print(top_anomalies.to_string(index=False))
    print()

    # Save model and preprocessor
    joblib.dump(preprocessor, f"{MODEL_DIR}/anomaly_preprocessor.pkl")
    joblib.dump(iso_model,    f"{MODEL_DIR}/anomaly_isolation_forest.pkl")
    print(f"[Anomaly] Saved → {MODEL_DIR}/anomaly_isolation_forest.pkl")

    # Save summary report
    # np.percentile gives the score value at each percentile
    pcts = np.percentile(scores, [5, 25, 50, 75, 95]).tolist()

    report = {
        "n_records":    len(X),
        "n_anomalies":  n_anomalies,
        "anomaly_rate": round(n_anomalies / len(X), 4),
        "contamination": CONTAMINATION,
        "score_percentiles": {
            "p5":  round(pcts[0], 5),   # The most anomalous 5% are below this
            "p25": round(pcts[1], 5),
            "p50": round(pcts[2], 5),   # Median score
            "p75": round(pcts[3], 5),
            "p95": round(pcts[4], 5),   # The most normal 5% are above this
        },
    }

    report_path = f"{REPORT_DIR}/anomaly_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[Anomaly] Report saved → {report_path}")
    return report


if __name__ == "__main__":
    train_anomaly_detector()