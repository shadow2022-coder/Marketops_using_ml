"""
explain.py

SHAP-based explanations for individual trade predictions.

For any flagged trade, this answers: "WHY was this flagged?"
Output goes into the API response so ops analysts understand the decision.
"""

import joblib
import numpy as np
import pandas as pd
import shap

import sys
sys.path.insert(0, "src")
from feature_engineering import get_feature_names, ALL_FEATURE_COLS

MODEL_DIR = "models"


def _load_artifacts(task: str):
    """
    Load the right model and preprocessor for the given task.

    task: 'settlement' or 'sla'
    Returns: (preprocessor, model, feature_names)
    """
    if task == "settlement":
        preprocessor = joblib.load(f"{MODEL_DIR}/settlement_preprocessor.pkl")
        model        = joblib.load(f"{MODEL_DIR}/settlement_xgb.pkl")
    elif task == "sla":
        preprocessor = joblib.load(f"{MODEL_DIR}/sla_preprocessor.pkl")
        model        = joblib.load(f"{MODEL_DIR}/sla_rf.pkl")
    else:
        raise ValueError(f"Unknown task '{task}'. Use 'settlement' or 'sla'.")

    # feature_names matches columns in the encoded matrix to human-readable names
    feature_names = get_feature_names(preprocessor)
    return preprocessor, model, feature_names


def explain_trade(trade_features: dict, task: str = "settlement", top_n: int = 8) -> dict:
    """
    Generate a SHAP explanation for a single trade.

    Parameters:
        trade_features : dict  — all feature values for one trade
        task           : str   — 'settlement' or 'sla'
        top_n          : int   — how many top factors to return

    Returns a dict with prediction probability and top contributing features.
    """
    preprocessor, model, feature_names = _load_artifacts(task)

    # Convert the single trade dict to a one-row DataFrame
    df  = pd.DataFrame([trade_features])[ALL_FEATURE_COLS]

    # Encode it
    enc = preprocessor.transform(df)

    # Get the prediction probability
    pred_proba = float(model.predict_proba(enc)[0][1])

    # Create a TreeExplainer — fast and exact for tree-based models (XGB, RF)
    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values for our encoded trade
    # shap_values is an array where each value shows how much
    # each feature pushed the prediction above or below the average
    shap_values = explainer.shap_values(enc)

    # Random Forest may return:
    # 1. A list: [class_0_shaps, class_1_shaps]
    # 2. A 3D array: (n_rows, n_features, n_classes)
    # XGBoost usually returns a 2D array: (n_rows, n_features)
    # We want class 1 (failure/breach) SHAP values
    if isinstance(shap_values, list):
        sv = shap_values[1][0]   # Class 1, first row
    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            sv = shap_values[0, :, 1]   # First row, class 1
        else:
            sv = shap_values[0]         # First row

    # base_value is the average prediction across the training set
    # Think of it as: "without knowing anything about this specific trade,
    # the model would predict X"
    base_value = float(
        explainer.expected_value
        if not isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value[1]
    )

    # Sort features by absolute SHAP value (biggest impact first)
    # np.argsort returns the indices that would sort the array
    # [::-1] reverses it to get descending order
    top_idx = np.argsort(np.abs(sv))[::-1][:top_n]

    factors = []
    for idx in top_idx:
        factors.append({
            "feature":    feature_names[idx],
            "shap_value": round(float(sv[idx]), 5),
            # Positive SHAP = pushed prediction higher = increases risk
            # Negative SHAP = pushed prediction lower = decreases risk
            "direction":  "increases_risk" if sv[idx] > 0 else "decreases_risk",
        })

    return {
        "task":              task,
        "prediction_proba":  round(pred_proba, 4),
        "base_value":        round(base_value, 4),
        "top_factors":       factors,
    }


if __name__ == "__main__":
    # Quick test — generate one fake trade and explain it
    import sys
    sys.path.insert(0, "src")
    from data_generator import generate_trade_data

    # Generate a small batch and take the first row
    df     = generate_trade_data(n_records=50)
    sample = df.iloc[0].to_dict()

    print("\n=== Settlement Explanation ===")
    result = explain_trade(sample, task="settlement")
    print(f"Prediction: {result['prediction_proba']:.2%} failure probability")
    print(f"Base rate:  {result['base_value']:.2%}")
    print("Top factors:")
    for f in result["top_factors"]:
        symbol = "▲" if f["direction"] == "increases_risk" else "▼"
        print(f"  {symbol} {f['feature']:<45} SHAP={f['shap_value']:+.4f}")

    print("\n=== SLA Explanation ===")
    result2 = explain_trade(sample, task="sla")
    print(f"Prediction: {result2['prediction_proba']:.2%} SLA breach probability")
    for f in result2["top_factors"]:
        symbol = "▲" if f["direction"] == "increases_risk" else "▼"
        print(f"  {symbol} {f['feature']:<45} SHAP={f['shap_value']:+.4f}")