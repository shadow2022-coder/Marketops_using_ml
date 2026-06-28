"""
dashboard/app.py

Streamlit dashboard for MarketOps Exception Risk Engine.

Three pages:
  1. Exception Queue  — overview of current exceptions and risk levels
  2. Trade Risk Check — score a single trade and see SHAP explanation
  3. Model Performance — show model evaluation metrics

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import httpx
import json
from datetime import datetime

# The URL of your FastAPI — this is where all data comes from
# When running locally, the API is on port 8000
# When running in Docker, this will be overridden by an environment variable
import os
API_BASE = os.getenv("API_BASE", "http://localhost:8000")


# ── Page Configuration ────────────────────────────────────────────────────────

# Must be the FIRST Streamlit command in the script
st.set_page_config(
    page_title="MarketOps Risk Engine",
    page_icon="🏦",
    layout="wide",           # Use full browser width
    initial_sidebar_state="expanded",
)


# ── Helper Functions ──────────────────────────────────────────────────────────

def call_api_post(endpoint: str, payload: dict) -> dict:
    """
    Makes a POST request to the FastAPI.
    Returns the JSON response as a dict, or an empty dict on error.
    """
    try:
        # timeout=30 means give up if no response in 30 seconds
        response = httpx.post(f"{API_BASE}{endpoint}", json=payload, timeout=30)
        response.raise_for_status()   # Raises an error for 4xx/5xx responses
        return response.json()
    except httpx.HTTPStatusError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
        return {}
    except httpx.ConnectError:
        st.error("Cannot connect to API. Is it running? `uvicorn api.main:app --reload --port 8000`")
        return {}


def call_api_get(endpoint: str, params: dict = None) -> dict | list:
    """
    Makes a GET request to the FastAPI.
    """
    try:
        response = httpx.get(f"{API_BASE}{endpoint}", params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
        return {}
    except httpx.ConnectError:
        st.error("Cannot connect to API. Is it running?")
        return {}


def risk_badge(level: str) -> str:
    """Returns coloured HTML badge for risk level display."""
    colours = {
        "HIGH":   "background:#dc2626;color:white;padding:3px 10px;border-radius:12px;font-weight:bold",
        "MEDIUM": "background:#d97706;color:white;padding:3px 10px;border-radius:12px;font-weight:bold",
        "LOW":    "background:#16a34a;color:white;padding:3px 10px;border-radius:12px;font-weight:bold",
        "NORMAL": "background:#2563eb;color:white;padding:3px 10px;border-radius:12px;font-weight:bold",
    }
    style = colours.get(level, "")
    return f'<span style="{style}">{level}</span>'


def shap_bar_chart(factors: list, title: str) -> go.Figure:
    """
    Creates a horizontal bar chart of SHAP values.
    Red bars = features that INCREASE risk
    Green bars = features that DECREASE risk

    This is the standard way SHAP explanations are visualised.
    """
    if not factors:
        return go.Figure()

    features   = [f["feature"].replace("_", " ") for f in factors]
    values     = [f["shap_value"] for f in factors]
    # Red for positive SHAP (increases risk), green for negative (decreases risk)
    bar_colors = ["#dc2626" if v > 0 else "#16a34a" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",            # Horizontal bars
        marker_color=bar_colors,
        text=[f"{v:+.3f}" for v in values],   # Show value on each bar
        textposition="outside",
    ))

    fig.update_layout(
        title=title,
        xaxis_title="SHAP Value — impact on risk prediction",
        yaxis=dict(autorange="reversed"),   # Highest impact at top
        height=max(300, len(factors) * 45),
        margin=dict(l=10, r=60, t=40, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ── Sidebar Navigation ────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🏦 MarketOps")
    st.caption("Exception Risk Engine v1.0")
    st.divider()

    # Radio button navigation — selecting a page reruns the whole script
    page = st.radio(
        "Navigate",
        ["📋 Exception Queue", "🔍 Trade Risk Check", "📊 Model Performance"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(f"API: `{API_BASE}`")

    # Quick health check
    if st.button("Check API Status"):
        result = call_api_get("/health")
        if result.get("status") == "ok":
            st.success("API is running ✓")
        else:
            st.error("API unreachable ✗")


# ── Page 1: Exception Queue ───────────────────────────────────────────────────

if page == "📋 Exception Queue":
    st.title("📋 Exception Queue Overview")
    st.caption("Live view of flagged trades from the prediction log")

    # Controls
    col1, col2 = st.columns([2, 1])
    with col1:
        limit = st.slider("Number of records to show", 10, 200, 50)
    with col2:
        flagged_only = st.checkbox("Flagged trades only", value=True)

    # Fetch data from API
    records = call_api_get("/exceptions", params={"limit": limit, "flagged_only": flagged_only})

    if not records:
        st.info("No predictions logged yet. Use the Trade Risk Check page to score some trades.")
    else:
        # Convert to DataFrame for display
        df = pd.DataFrame(records)

        # ── KPI Cards ────────────────────────────────────────────────────────
        st.subheader("Summary")
        k1, k2, k3, k4 = st.columns(4)

        total     = len(df)
        high_risk = len(df[df["risk_level"] == "HIGH"]) if "risk_level" in df.columns else 0
        medium    = len(df[df["risk_level"] == "MEDIUM"]) if "risk_level" in df.columns else 0
        anomalies = len(df[df["model_type"] == "anomaly"]) if "model_type" in df.columns else 0

        # st.metric shows a bold number with an optional delta arrow
        k1.metric("Total Flagged", total)
        k2.metric("🔴 High Risk", high_risk)
        k3.metric("🟡 Medium Risk", medium)
        k4.metric("⚠️ Anomalies", anomalies)

        st.divider()

        # ── Charts ────────────────────────────────────────────────────────────
        if len(df) > 0:
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                if "model_type" in df.columns:
                    model_counts = df["model_type"].value_counts().reset_index()
                    model_counts.columns = ["Model", "Count"]
                    fig = px.bar(
                        model_counts, x="Model", y="Count",
                        title="Predictions by Model Type",
                        color="Model",
                        color_discrete_map={
                            "settlement": "#3b82f6",
                            "sla":        "#f59e0b",
                            "anomaly":    "#ef4444",
                        }
                    )
                    fig.update_layout(showlegend=False, height=300)
                    st.plotly_chart(fig, use_container_width=True)

            with chart_col2:
                if "risk_level" in df.columns:
                    risk_counts = df["risk_level"].value_counts().reset_index()
                    risk_counts.columns = ["Risk Level", "Count"]
                    fig2 = px.pie(
                        risk_counts, names="Risk Level", values="Count",
                        title="Risk Level Distribution",
                        color="Risk Level",
                        color_discrete_map={
                            "HIGH":   "#dc2626",
                            "MEDIUM": "#d97706",
                            "LOW":    "#16a34a",
                            "NORMAL": "#2563eb",
                        }
                    )
                    fig2.update_layout(height=300)
                    st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # ── Data Table ────────────────────────────────────────────────────────
        st.subheader("Flagged Trades")

        # Format the table for display
        display_df = df[[
            "trade_id", "model_type", "risk_level",
            "prediction_proba", "timestamp"
        ]].copy() if all(c in df.columns for c in ["trade_id", "model_type", "risk_level", "prediction_proba", "timestamp"]) else df

        if "prediction_proba" in display_df.columns:
            # Format probability as percentage
            display_df["prediction_proba"] = display_df["prediction_proba"].apply(
                lambda x: f"{x:.1%}" if x is not None else "N/A"
            )

        # st.dataframe renders an interactive sortable table
        st.dataframe(display_df, use_container_width=True, height=400)


# ── Page 2: Trade Risk Check ──────────────────────────────────────────────────

elif page == "🔍 Trade Risk Check":
    st.title("🔍 Trade Risk Check")
    st.caption("Score an individual trade across all risk models")

    # ── Input Form ────────────────────────────────────────────────────────────
    # st.expander collapses a section — keeps the UI clean
    with st.expander("📝 Enter Trade Details", expanded=True):

        # We use columns to organise the form into groups
        st.subheader("Trade Identification")
        id_col1, id_col2, id_col3 = st.columns(3)

        with id_col1:
            trade_id = st.text_input("Trade ID", value="TRD-0000001")
        with id_col2:
            asset_class = st.selectbox(
                "Asset Class",
                ["Equity", "Fixed Income", "FX", "Rates", "Credit", "Commodity"]
            )
        with id_col3:
            # Product types depend on asset class
            product_map = {
                "Equity":       ["Cash Equity", "Equity Swap", "CFD"],
                "Fixed Income": ["Government Bond", "Corporate Bond", "Repo", "Reverse Repo"],
                "FX":           ["FX Spot", "FX Forward", "FX Swap", "NDF"],
                "Rates":        ["IRS", "OIS", "Swaption", "CCS"],
                "Credit":       ["CDS", "CLO Tranche", "TRS"],
                "Commodity":    ["Commodity Swap", "Commodity Forward"],
            }
            product_type = st.selectbox("Product Type", product_map[asset_class])

        st.subheader("Counterparty")
        cp_col1, cp_col2, cp_col3 = st.columns(3)

        with cp_col1:
            counterparty_id = st.text_input("Counterparty ID", value="CP_0042")
        with cp_col2:
            counterparty_risk_score = st.slider(
                "Counterparty Risk Score", 0.0, 1.0, 0.45, step=0.01,
                help="0 = very safe, 1 = very risky"
            )
        with cp_col3:
            previous_counterparty_failure_rate = st.slider(
                "Historical Failure Rate", 0.0, 1.0, 0.05, step=0.01,
                help="What % of this counterparty's trades have failed before"
            )

        st.subheader("Settlement Details")
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)

        with s_col1:
            trade_date      = st.date_input("Trade Date")
            settlement_date = st.date_input("Settlement Date")
        with s_col2:
            settlement_cycle = st.selectbox("Settlement Cycle", ["T+1", "T+2", "T+3"])
            currency         = st.selectbox("Currency", ["USD", "EUR", "GBP", "JPY", "CHF", "SGD", "HKD", "AUD"])
        with s_col3:
            notional_amount = st.number_input(
                "Notional Amount", min_value=1000.0, max_value=500_000_000.0,
                value=1_000_000.0, step=10_000.0, format="%.0f"
            )
            region = st.selectbox("Region", ["AMRS", "EMEA", "APAC"])
        with s_col4:
            booking_system = st.selectbox("Booking System", ["Murex", "Summit", "Calypso", "Traiana", "FIS"])

        st.subheader("Operational Status")
        op_col1, op_col2, op_col3 = st.columns(3)

        with op_col1:
            confirmation_status = st.selectbox(
                "Confirmation Status",
                ["CONFIRMED", "UNCONFIRMED", "DISPUTED", "PENDING"]
            )
            matching_status = st.selectbox(
                "Matching Status",
                ["MATCHED", "UNMATCHED", "PARTIAL_MATCH", "NOT_REQUIRED"]
            )
        with op_col2:
            ssi_status = st.selectbox(
                "SSI Status",
                ["VALID", "MISSING", "EXPIRED", "INCORRECT"]
            )
            exception_type = st.selectbox(
                "Exception Type",
                ["NONE", "SSI_MISSING", "CONFIRMATION_DELAY", "MATCHING_BREAK",
                 "NOSTRO_BREAK", "COUNTERPARTY_DISPUTE"]
            )
        with op_col3:
            ops_queue = st.selectbox(
                "Ops Queue",
                ["Settlement_Ops", "Confirmation_Desk", "Exception_Management",
                 "Nostro_Reconciliation", "Client_Services"]
            )
            exception_age_hours = st.number_input(
                "Exception Age (hours)", min_value=0.0, max_value=500.0, value=0.0
            )

        st.subheader("Risk Context")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            market_volatility_score = st.slider(
                "Market Volatility Score", 0.0, 1.0, 0.30, step=0.01
            )
        with r_col2:
            sla_deadline_hours = st.selectbox(
                "SLA Deadline (hours)", [4.0, 8.0, 12.0, 24.0, 48.0], index=2
            )

    # ── Score Button ──────────────────────────────────────────────────────────
    if st.button("🚀 Score This Trade", type="primary", use_container_width=True):

        # Build the payload matching the TradeInput schema
        payload = {
            "trade_id":                           trade_id,
            "asset_class":                        asset_class,
            "product_type":                       product_type,
            "counterparty_id":                    counterparty_id,
            "counterparty_risk_score":            counterparty_risk_score,
            "trade_date":                         str(trade_date),
            "settlement_date":                    str(settlement_date),
            "settlement_cycle":                   settlement_cycle,
            "currency":                           currency,
            "notional_amount":                    notional_amount,
            "region":                             region,
            "booking_system":                     booking_system,
            "confirmation_status":                confirmation_status,
            "matching_status":                    matching_status,
            "ssi_status":                         ssi_status,
            "exception_type":                     exception_type,
            "exception_age_hours":                exception_age_hours,
            "ops_queue":                          ops_queue,
            "previous_counterparty_failure_rate": previous_counterparty_failure_rate,
            "market_volatility_score":            market_volatility_score,
            "sla_deadline_hours":                 sla_deadline_hours,
        }

        # Call all three endpoints simultaneously using Streamlit columns
        with st.spinner("Scoring trade across all models..."):
            sf_result  = call_api_post("/predict/settlement-risk", payload)
            sla_result = call_api_post("/predict/sla-breach", payload)
            anom_result = call_api_post("/detect/anomaly", payload)

        if sf_result and sla_result:
            st.divider()
            st.subheader("📊 Risk Assessment Results")

            # ── Risk Level Summary ────────────────────────────────────────────
            res_col1, res_col2, res_col3 = st.columns(3)

            with res_col1:
                st.markdown("**Settlement Failure Risk**")
                proba = sf_result.get("settlement_failure_probability", 0)
                level = sf_result.get("risk_level", "UNKNOWN")
                st.markdown(risk_badge(level), unsafe_allow_html=True)
                st.metric("Probability", f"{proba:.1%}")

            with res_col2:
                st.markdown("**SLA Breach Risk**")
                proba2 = sla_result.get("sla_breach_probability", 0)
                level2 = sla_result.get("risk_level", "UNKNOWN")
                st.markdown(risk_badge(level2), unsafe_allow_html=True)
                st.metric("Probability", f"{proba2:.1%}")

            with res_col3:
                st.markdown("**Anomaly Detection**")
                is_anom = anom_result.get("is_anomaly", False)
                anom_score = anom_result.get("anomaly_score", 0)
                label = "HIGH" if is_anom else "NORMAL"
                st.markdown(risk_badge(label), unsafe_allow_html=True)
                st.metric("Anomaly Score", f"{anom_score:.4f}")

            st.divider()

            # ── SHAP Explanations ─────────────────────────────────────────────
            st.subheader("🔍 Why was this trade flagged?")

            exp_col1, exp_col2 = st.columns(2)

            with exp_col1:
                sf_factors = sf_result.get("explanation", {}).get("top_factors", [])
                if sf_factors:
                    base = sf_result.get("explanation", {}).get("base_value", 0)
                    st.caption(f"Settlement model base rate: {base:.1%}")
                    fig = shap_bar_chart(sf_factors, "Settlement Failure — Top Risk Factors")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("🔴 Red = increases failure risk | 🟢 Green = decreases failure risk")

            with exp_col2:
                sla_factors = sla_result.get("explanation", {}).get("top_factors", [])
                if sla_factors:
                    base2 = sla_result.get("explanation", {}).get("base_value", 0)
                    st.caption(f"SLA model base rate: {base2:.1%}")
                    fig2 = shap_bar_chart(sla_factors, "SLA Breach — Top Risk Factors")
                    st.plotly_chart(fig2, use_container_width=True)
                    st.caption("🔴 Red = increases breach risk | 🟢 Green = decreases breach risk")


# ── Page 3: Model Performance ─────────────────────────────────────────────────

elif page == "📊 Model Performance":
    st.title("📊 Model Performance")
    st.caption("Evaluation metrics from the last training run")

    # @st.cache_data means this result is cached
    # The API won't be called again until the cache expires (ttl=300 = 5 minutes)
    # Without caching, every Streamlit interaction re-fetches this
    @st.cache_data(ttl=300)
    def fetch_metrics():
        return call_api_get("/model/metrics")

    metrics = fetch_metrics()

    if not metrics:
        st.warning("No metrics available. Run `python src/evaluate.py` first.")
    else:
        # ── Settlement Models ─────────────────────────────────────────────────
        st.subheader("Settlement Failure Models")

        sf_models = metrics.get("settlement", [])
        if sf_models:
            sf_df = pd.DataFrame(sf_models)
            st.dataframe(sf_df, use_container_width=True)

            # Bar chart comparing AUC across models
            fig = px.bar(
                sf_df, x="model", y="roc_auc",
                title="Settlement Models — ROC-AUC Comparison",
                text="roc_auc", color="model",
                range_y=[0, 1],
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ── SLA Models ────────────────────────────────────────────────────────
        st.subheader("SLA Breach Models")

        sla_models = metrics.get("sla", [])
        if sla_models:
            sla_df = pd.DataFrame(sla_models)
            st.dataframe(sla_df, use_container_width=True)

            fig2 = px.bar(
                sla_df, x="model", y="roc_auc",
                title="SLA Models — ROC-AUC Comparison",
                text="roc_auc", color="model",
                range_y=[0, 1],
            )
            fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig2.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # ── Anomaly Detection ─────────────────────────────────────────────────
        st.subheader("Anomaly Detection")
        anom = metrics.get("anomaly", {})
        if anom:
            a1, a2, a3 = st.columns(3)
            a1.metric("Total Records", f"{anom.get('n_records', 0):,}")
            a2.metric("Anomalies Flagged", f"{anom.get('n_anomalies', 0):,}")
            a3.metric("Anomaly Rate", f"{anom.get('anomaly_rate', 0):.2%}")

        # ── Metric Explanations ───────────────────────────────────────────────
        with st.expander("📖 What do these metrics mean?"):
            st.markdown("""
            | Metric | What it means |
            |---|---|
            | **ROC-AUC** | How well the model separates failures from non-failures. 0.5 = random, 1.0 = perfect |
            | **Avg Precision** | Precision averaged across all thresholds. Better for imbalanced classes |
            | **Recall (class 1)** | Of all actual failures/breaches, what % did we catch? |
            | **Precision (class 1)** | Of everything we flagged, what % was actually a failure/breach? |
            | **F1 (class 1)** | Harmonic mean of precision and recall |

            **In ops, recall matters more than precision.**
            Missing a settlement failure is more costly than a false alarm.
            """)