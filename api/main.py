"""
api/main.py

FastAPI application exposing MarketOps ML models as REST endpoints.

Endpoints:
  POST /predict/settlement-risk  — Settlement failure probability + SHAP
  POST /predict/sla-breach       — SLA breach probability + SHAP
  POST /detect/anomaly           — Anomaly score and flag
  GET  /exceptions               — Recent flagged trades from database
  GET  /trade/{trade_id}         — Prediction history for one trade
  GET  /model/metrics            — Model evaluation report
  GET  /health                   — Health check (used by Docker)
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional

# FastAPI is the web framework
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# SQLAlchemy session type for type hints
from sqlalchemy.orm import Session

# Pydantic for request/response validation
from pydantic import BaseModel, Field

# Our modules
sys.path.insert(0, ".")
from api.database import create_tables, get_db, PredictionLog
from src.explain import explain_trade
from src.feature_engineering import ALL_FEATURE_COLS


# ── Helper Functions ──────────────────────────────────────────────────────────

def risk_level(proba: float) -> str:
    """
    Converts a probability to a human-readable risk level.
    These thresholds are a business decision — not ML.
    An ops manager decides what probability warrants 'HIGH' attention.
    """
    if proba >= 0.70:
        return "HIGH"
    elif proba >= 0.40:
        return "MEDIUM"
    else:
        return "LOW"


# ── Startup / Shutdown ────────────────────────────────────────────────────────

# This dictionary will hold all loaded models
# We load them once at startup so every request is fast
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs setup code when the API starts, cleanup when it stops.
    'async' means this function can run without blocking other operations.

    Loading models here (not inside endpoints) is critical:
    - joblib.load() reads a file from disk — slow
    - If you called it on every request, your API would be ~10x slower
    """
    print("[API] Loading models...")

    # Create database tables if they don't exist
    create_tables()

    # Load settlement models
    models["settlement_xgb"] = joblib.load("models/settlement_xgb.pkl")
    models["settlement_pre"] = joblib.load("models/settlement_preprocessor.pkl")
    models["settlement_lr"]  = joblib.load("models/settlement_lr.pkl")

    # Load SLA models
    models["sla_rf"]  = joblib.load("models/sla_rf.pkl")
    models["sla_pre"] = joblib.load("models/sla_preprocessor.pkl")
    models["sla_lr"]  = joblib.load("models/sla_lr.pkl")

    # Load anomaly models
    models["anomaly"]     = joblib.load("models/anomaly_isolation_forest.pkl")
    models["anomaly_pre"] = joblib.load("models/anomaly_preprocessor.pkl")

    print("[API] All models loaded. Ready.")

    # 'yield' is the point where the API runs and handles requests
    # Everything after yield runs when the API shuts down
    yield

    # Cleanup on shutdown
    models.clear()
    print("[API] Models cleared. Shutdown complete.")


# ── App Initialisation ────────────────────────────────────────────────────────

app = FastAPI(
    title="MarketOps Exception Risk Engine",
    description="ML-powered trade exception risk prediction for CIB Market Operations",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware allows the Streamlit dashboard (running on port 8501)
# to make requests to this API (running on port 8000)
# Without this, browsers block cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # In production, restrict this to specific domains
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Schema ────────────────────────────────────────────────────────────

class TradeInput(BaseModel):
    """
    Defines the expected structure of an incoming trade request.
    FastAPI automatically validates every request against this.
    If a required field is missing or the wrong type, FastAPI
    returns a 422 error with a clear description — you write zero validation code.

    Field(...) means required.
    Field(..., ge=0.0, le=1.0) means required AND must be between 0 and 1.
    """
    trade_id:                           str
    asset_class:                        str
    product_type:                       str
    counterparty_id:                    str
    counterparty_risk_score:            float = Field(..., ge=0.0, le=1.0)
    trade_date:                         str
    settlement_date:                    str
    settlement_cycle:                   str
    currency:                           str
    notional_amount:                    float = Field(..., gt=0)
    region:                             str
    booking_system:                     str
    confirmation_status:                str
    matching_status:                    str
    ssi_status:                         str
    exception_type:                     str
    exception_age_hours:                float = Field(..., ge=0.0)
    ops_queue:                          str
    previous_counterparty_failure_rate: float = Field(..., ge=0.0, le=1.0)
    market_volatility_score:            float = Field(..., ge=0.0, le=1.0)
    sla_deadline_hours:                 float = Field(..., gt=0)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """
    Simple health check endpoint.
    Docker uses this to know if the API is running and ready.
    Always returns 200 OK if the app is up.
    """
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict/settlement-risk")
def predict_settlement_risk(
    trade: TradeInput,
    db: Session = Depends(get_db)   # FastAPI injects a DB session automatically
):
    """
    Predicts the probability that this trade will fail to settle.
    Also returns a SHAP explanation of the top risk factors.

    trade: validated TradeInput (FastAPI auto-validates the request body)
    db:    database session (FastAPI auto-injects this via get_db)
    """
    # Convert the Pydantic model to a dict for our ML pipeline
    trade_dict = trade.model_dump()

    # Build a one-row DataFrame with only the feature columns
    # (excludes trade_date, settlement_date, trade_id — not used as features)
    X = pd.DataFrame([trade_dict])[ALL_FEATURE_COLS]

    # Encode the features using the saved preprocessor
    X_enc = models["settlement_pre"].transform(X)

    # Get the probability of failure (column 1 = class 1 = failure)
    proba = float(models["settlement_xgb"].predict_proba(X_enc)[0][1])
    level = risk_level(proba)

    # Get SHAP explanation — which features drove this prediction?
    try:
        explanation = explain_trade(trade_dict, task="settlement", top_n=8)
    except Exception as e:
        # Don't let SHAP errors break the prediction endpoint
        explanation = {"error": str(e), "top_factors": []}

    # Log this prediction to the database
    log_entry = PredictionLog(
        trade_id=trade.trade_id,
        model_type="settlement",
        prediction_proba=proba,
        is_flagged=(level in ("HIGH", "MEDIUM")),
        risk_level=level,
        # json.dumps converts the dict to a JSON string for storage
        request_payload=json.dumps(trade_dict),
    )
    db.add(log_entry)
    db.commit()   # Saves to database

    return {
        "trade_id":                       trade.trade_id,
        "settlement_failure_probability": round(proba, 4),
        "risk_level":                     level,
        "explanation":                    explanation,
        "timestamp":                      datetime.utcnow().isoformat(),
    }


@app.post("/predict/sla-breach")
def predict_sla_breach(
    trade: TradeInput,
    db: Session = Depends(get_db)
):
    """
    Predicts the probability that this trade's exception will breach its SLA.
    """
    trade_dict = trade.model_dump()
    X     = pd.DataFrame([trade_dict])[ALL_FEATURE_COLS]
    X_enc = models["sla_pre"].transform(X)
    proba = float(models["sla_rf"].predict_proba(X_enc)[0][1])
    level = risk_level(proba)

    try:
        explanation = explain_trade(trade_dict, task="sla", top_n=8)
    except Exception as e:
        explanation = {"error": str(e), "top_factors": []}

    log_entry = PredictionLog(
        trade_id=trade.trade_id,
        model_type="sla",
        prediction_proba=proba,
        is_flagged=(level in ("HIGH", "MEDIUM")),
        risk_level=level,
        request_payload=json.dumps(trade_dict),
    )
    db.add(log_entry)
    db.commit()

    return {
        "trade_id":                 trade.trade_id,
        "sla_breach_probability":   round(proba, 4),
        "risk_level":               level,
        "explanation":              explanation,
        "timestamp":                datetime.utcnow().isoformat(),
    }


@app.post("/detect/anomaly")
def detect_anomaly(
    trade: TradeInput,
    db: Session = Depends(get_db)
):
    """
    Scores a trade for operational anomaly.
    Returns an anomaly score (lower = more anomalous) and a flag.
    """
    trade_dict = trade.model_dump()
    X     = pd.DataFrame([trade_dict])[ALL_FEATURE_COLS]
    X_enc = models["anomaly_pre"].transform(X)

    # decision_function returns the anomaly score
    score = float(models["anomaly"].decision_function(X_enc)[0])

    # predict() returns -1 for anomaly, +1 for normal
    pred       = int(models["anomaly"].predict(X_enc)[0])
    is_anomaly = pred == -1

    log_entry = PredictionLog(
        trade_id=trade.trade_id,
        model_type="anomaly",
        prediction_proba=None,      # No probability for anomaly detection
        is_flagged=is_anomaly,
        anomaly_score=score,
        risk_level="HIGH" if is_anomaly else "NORMAL",
        request_payload=json.dumps(trade_dict),
    )
    db.add(log_entry)
    db.commit()

    return {
        "trade_id":     trade.trade_id,
        "anomaly_score": round(score, 6),
        "is_anomaly":    is_anomaly,
        # The more negative the score, the more unusual the trade
        "interpretation": "Anomalous — investigate" if is_anomaly else "Normal trade pattern",
        "timestamp":      datetime.utcnow().isoformat(),
    }


@app.get("/exceptions")
def get_exceptions(
    limit: int = 50,
    flagged_only: bool = True,
    db: Session = Depends(get_db)
):
    """
    Returns recent predictions from the database.
    Useful for the dashboard's exception queue view.

    limit: how many records to return
    flagged_only: if True, only return trades that were flagged as risky
    """
    # Build the database query
    query = db.query(PredictionLog)

    if flagged_only:
        # .filter() is like SQL WHERE clause
        query = query.filter(PredictionLog.is_flagged == True)

    # .order_by() sorts results
    # .desc() means newest first
    # .limit() caps the number of results
    records = (
        query
        .order_by(PredictionLog.timestamp.desc())
        .limit(limit)
        .all()
    )

    # Convert SQLAlchemy objects to plain dicts for JSON serialisation
    return [
        {
            "id":               r.id,
            "trade_id":         r.trade_id,
            "model_type":       r.model_type,
            "prediction_proba": r.prediction_proba,
            "is_flagged":       r.is_flagged,
            "risk_level":       r.risk_level,
            "anomaly_score":    r.anomaly_score,
            "timestamp":        r.timestamp.isoformat() if r.timestamp else None,
        }
        for r in records
    ]


@app.get("/trade/{trade_id}")
def get_trade_history(
    trade_id: str,   # FastAPI extracts this from the URL path automatically
    db: Session = Depends(get_db)
):
    """
    Returns the full prediction history for a specific trade ID.
    Useful when an ops analyst asks "what happened with TRD-0003421?"
    """
    records = (
        db.query(PredictionLog)
        .filter(PredictionLog.trade_id == trade_id)
        .order_by(PredictionLog.timestamp.desc())
        .all()
    )

    # If no records found, return 404 Not Found
    if not records:
        raise HTTPException(
            status_code=404,
            detail=f"No predictions found for trade_id: {trade_id}"
        )

    return {
        "trade_id": trade_id,
        "n_predictions": len(records),
        "predictions": [
            {
                "model_type":       r.model_type,
                "prediction_proba": r.prediction_proba,
                "risk_level":       r.risk_level,
                "is_flagged":       r.is_flagged,
                "timestamp":        r.timestamp.isoformat() if r.timestamp else None,
            }
            for r in records
        ],
    }


@app.get("/model/metrics")
def get_model_metrics():
    """
    Returns the saved model evaluation report.
    The dashboard uses this to display the model performance page.
    """
    metrics_path = "reports/model_evaluation_summary.json"

    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=404,
            detail="Metrics report not found. Run src/evaluate.py first."
        )

    with open(metrics_path) as f:
        return json.load(f)