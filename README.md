# MarketOps Exception Risk Engine

ML-powered operational risk system for CIB Market Operations.  
Predicts settlement failures, SLA breaches, and anomalous trades —  
with per-prediction SHAP explanations so ops analysts understand every flag.

---

## The Problem

Operations teams manually triage thousands of trade exceptions every day.  
Settlement failures and SLA breaches are caught reactively — after they have  
already cost the desk time and money.

This system predicts risk **before** failures occur, so ops teams can  
prioritise the highest-risk exceptions and act early.

---

## Architecture

```
Data Generator
  └── data/trade_operations.csv
        ├── src/train_settlement_model.py  →  XGBoost (settlement failure)
        ├── src/train_sla_model.py         →  Random Forest (SLA breach)
        └── src/anomaly_detector.py        →  Isolation Forest (anomalies)
                      │
                src/explain.py (SHAP)
                      │
              api/main.py  (FastAPI :8000)
              ├── POST /predict/settlement-risk
              ├── POST /predict/sla-breach
              ├── POST /detect/anomaly
              ├── GET  /exceptions
              ├── GET  /trade/{trade_id}
              └── GET  /model/metrics
                      │
          ┌───────────┴───────────┐
    SQLite DB               Streamlit Dashboard
    (audit log)             dashboard/app.py :8501
```

---

## Model Performance

Evaluated on 2,000 held-out test trades (20% of 10,000 generated records).

| Model | Task | ROC-AUC | Avg Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | Settlement Failure | 0.9783 | 0.9144 | 0.9360 | 0.7960 |
| XGBoost | Settlement Failure | 0.9883 | 0.9455 | 0.9070 | 0.8536 |
| Logistic Regression | SLA Breach | 0.9769 | 0.8937 | 0.9442 | 0.8705 |
| Random Forest | SLA Breach | 0.9817 | 0.9456 | 0.9463 | 0.8724 |
| Isolation Forest | Anomaly Detection | — | — | 5.00% flagged | — |

---

## Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Data | pandas, numpy | Standard structured data tools |
| ML | scikit-learn, XGBoost | Industry standard for tabular data |
| Explainability | SHAP | Per-prediction explanations for regulated environments |
| API | FastAPI | Async, auto-validates inputs, generates Swagger docs |
| Dashboard | Streamlit | Rapid ops dashboard without frontend overhead |
| Database | SQLite + SQLAlchemy | Audit log, easy PostgreSQL migration path |
| Infra | Docker, docker-compose | Reproducible deployment |

---

## Quickstart — Local

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/marketops-exception-risk-engine
cd marketops-exception-risk-engine

# 2. Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Generate data and train models
python src/data_generator.py
python src/train_settlement_model.py
python src/train_sla_model.py
python src/anomaly_detector.py
python src/evaluate.py

# 4. Start API (Terminal 1)
uvicorn api.main:app --reload --port 8000

# 5. Start dashboard (Terminal 2)
streamlit run dashboard/app.py
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501

---

## Quickstart — Docker

```bash
# Train models first (Docker needs the .pkl files)
python src/data_generator.py
python src/train_settlement_model.py
python src/train_sla_model.py
python src/anomaly_detector.py

# Build and run both services
docker-compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

---

## API Reference

**POST /predict/settlement-risk**
```json
{
  "trade_id": "TRD-0000001",
  "settlement_failure_probability": 0.73,
  "risk_level": "HIGH",
  "explanation": {
    "top_factors": [
      {"feature": "ssi_status_MISSING", "shap_value": 0.31, "direction": "increases_risk"}
    ]
  }
}
```

**POST /predict/sla-breach**
```json
{
  "trade_id": "TRD-0000001",
  "sla_breach_probability": 0.61,
  "risk_level": "MEDIUM",
  "explanation": { "top_factors": [...] }
}
```

**POST /detect/anomaly**
```json
{
  "trade_id": "TRD-0000001",
  "anomaly_score": -0.312,
  "is_anomaly": true,
  "interpretation": "Anomalous — investigate"
}
```

**GET /exceptions?limit=50&flagged_only=true**
Returns recent flagged trades from the prediction log.

**GET /trade/{trade_id}**
Returns full prediction history for a specific trade.

**GET /model/metrics**
Returns the saved model evaluation report.

---

## Project Structure

```
marketops-exception-risk-engine/
├── README.md
├── requirements.txt
├── Dockerfile
├── Dockerfile.dashboard
├── docker-compose.yml
├── data/                          ← git-ignored
├── models/                        ← git-ignored
├── reports/
├── src/
│   ├── data_generator.py
│   ├── feature_engineering.py
│   ├── train_settlement_model.py
│   ├── train_sla_model.py
│   ├── anomaly_detector.py
│   ├── evaluate.py
│   └── explain.py
├── api/
│   ├── main.py
│   └── database.py
├── dashboard/
│   └── app.py
└── docs/
    ├── architecture.md
    └── model_card.md
```

---

## Business Context

In a desk processing 5,000 trades/day with a ~17% exception rate (~850 daily
exceptions), the settlement failure model (XGBoost, ROC-AUC 0.9883) enables
ops teams to prioritise the top highest-risk exceptions. This shifts exception
management from reactive to proactive.

Failed settlements at major banks typically incur penalties of $500–$5,000 per
break plus regulatory reporting costs. Early-stage prediction reduces manual
investigation time and allows intervention before settlement deadlines pass.

---

## Known Limitations

- Trained on synthetic data — real-world performance requires separate validation
- No real-time data feed — batch scoring only in current form
- Anomaly contamination threshold (5%) is a prior estimate, not empirically tuned
- Models do not account for intraday market events

---

## Author

[Your Name] | Applied AI/ML — CIB Market Operations