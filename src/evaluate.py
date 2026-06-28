"""
evaluate.py

Loads all trained models, evaluates them on the test set,
and prints a unified comparison table.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, "src")
from feature_engineering import load_and_validate, ALL_FEATURE_COLS

MODEL_DIR  = "models"
REPORT_DIR = "reports"
DATA_PATH  = "data/trade_operations.csv"
SEED       = 42


def _eval(model, X, y, name: str) -> dict:
    y_pred  = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    rpt     = classification_report(y, y_pred, output_dict=True)
    return {
        "model":         name,
        "roc_auc":       round(roc_auc_score(y, y_proba), 4),
        "avg_precision": round(average_precision_score(y, y_proba), 4),
        "recall_1":      round(rpt["1"]["recall"], 4),
        "precision_1":   round(rpt["1"]["precision"], 4),
        "f1_1":          round(rpt["1"]["f1-score"], 4),
    }


class _Wrap:
    """Generic wrapper to pair a preprocessor with a model."""
    def __init__(self, prep, model):
        self.prep  = prep
        self.model = model

    def predict(self, X):
        return self.model.predict(self.prep.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.prep.transform(X))


def run_evaluation():
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = load_and_validate(DATA_PATH)
    X  = df[ALL_FEATURE_COLS]

    results = {}

    # ── Settlement Models ─────────────────────────────────────────────────────
    y_sf = df["is_settlement_failed"]
    _, X_test, _, y_test = train_test_split(
        X, y_sf, test_size=0.20, random_state=SEED, stratify=y_sf
    )

    lr_sf  = joblib.load(f"{MODEL_DIR}/settlement_lr.pkl")
    xgb    = _Wrap(
        joblib.load(f"{MODEL_DIR}/settlement_preprocessor.pkl"),
        joblib.load(f"{MODEL_DIR}/settlement_xgb.pkl"),
    )

    results["settlement"] = [
        _eval(lr_sf, X_test, y_test, "Settlement LR"),
        _eval(xgb,   X_test, y_test, "Settlement XGB"),
    ]

    # ── SLA Models ────────────────────────────────────────────────────────────
    y_sla = df["is_sla_breached"]
    _, X_test_s, _, y_test_s = train_test_split(
        X, y_sla, test_size=0.20, random_state=SEED, stratify=y_sla
    )

    lr_sla = joblib.load(f"{MODEL_DIR}/sla_lr.pkl")
    rf     = _Wrap(
        joblib.load(f"{MODEL_DIR}/sla_preprocessor.pkl"),
        joblib.load(f"{MODEL_DIR}/sla_rf.pkl"),
    )

    results["sla"] = [
        _eval(lr_sla, X_test_s, y_test_s, "SLA LR"),
        _eval(rf,     X_test_s, y_test_s, "SLA RF"),
    ]

    # ── Anomaly Summary ───────────────────────────────────────────────────────
    anomaly_path = f"{REPORT_DIR}/anomaly_report.json"
    with open(anomaly_path) as f:
        results["anomaly"] = json.load(f)

    # ── Print Table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  MARKETOPS EXCEPTION RISK ENGINE — MODEL EVALUATION")
    print("=" * 68)
    print(f"  {'Model':<28} {'AUC':>7} {'AvgPrec':>8} {'Recall':>7} {'Prec':>7} {'F1':>7}")
    print("  " + "-" * 62)

    for group in ["settlement", "sla"]:
        for r in results[group]:
            print(
                f"  {r['model']:<28} {r['roc_auc']:>7.4f} "
                f"{r['avg_precision']:>8.4f} {r['recall_1']:>7.4f} "
                f"{r['precision_1']:>7.4f} {r['f1_1']:>7.4f}"
            )

    print("  " + "-" * 62)
    a = results["anomaly"]
    print(f"\n  Anomaly: {a['n_anomalies']:,} of {a['n_records']:,} flagged ({a['anomaly_rate']:.2%})")
    print("=" * 68 + "\n")

    # Save combined report
    out_path = f"{REPORT_DIR}/model_evaluation_summary.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Evaluate] Saved → {out_path}")
    return results


if __name__ == "__main__":
    run_evaluation()