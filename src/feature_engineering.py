"""
feature_engineering.py

Shared preprocessing pipeline.
Both training scripts and the API import this file.
This guarantees training and inference apply identical transforms.
"""

import pandas as pd
import numpy as np

# Pipeline chains multiple steps so they always run in order
from sklearn.pipeline import Pipeline

# ColumnTransformer applies different transforms to different columns
from sklearn.compose import ColumnTransformer

# OneHotEncoder converts text categories to numbers
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# SimpleImputer fills in missing values
from sklearn.impute import SimpleImputer


# ── Column lists ──────────────────────────────────────────────────────────────
# These are the columns we feed into the model as features (inputs)
# Notice: trade_id, trade_date, settlement_date are NOT here
# trade_id is just a label — not predictive
# dates need special handling — skip for now

CAT_COLS = [
    "asset_class",
    "product_type",
    "currency",
    "region",
    "booking_system",
    "confirmation_status",
    "matching_status",
    "ssi_status",
    "exception_type",
    "ops_queue",
    "settlement_cycle",
]

NUM_COLS = [
    "counterparty_risk_score",
    "notional_amount",
    "exception_age_hours",
    "previous_counterparty_failure_rate",
    "market_volatility_score",
    "sla_deadline_hours",
]

# All feature columns combined — used everywhere
ALL_FEATURE_COLS = CAT_COLS + NUM_COLS


def build_preprocessor() -> ColumnTransformer:
    """
    Returns an UNFITTED preprocessor.
    You call .fit_transform(X_train) on it during training.
    You call .transform(X_test) or .transform(X_api) at inference.

    Never fit on test data or production data — only on training data.
    """

    # Pipeline for text/category columns
    # Step 1: If a value is missing, fill it with "UNKNOWN"
    # Step 2: One-hot encode all categories
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe",     OneHotEncoder(
            handle_unknown="ignore",  # If a new category appears at inference, don't crash
            sparse_output=False       # Return a regular numpy array, not a sparse matrix
        )),
    ])

    # Pipeline for number columns
    # Step 1: If a value is missing, fill it with the median of that column
    # Step 2: Scale to mean=0, std=1 (needed for Logistic Regression)
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    # ColumnTransformer applies each pipeline to its assigned columns
    # remainder="drop" means any column not in CAT_COLS or NUM_COLS is ignored
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, CAT_COLS),
            ("num", num_pipeline, NUM_COLS),
        ],
        remainder="drop",
    )

    return preprocessor


def load_and_validate(csv_path: str) -> pd.DataFrame:
    """
    Loads the CSV and checks all expected columns are present.
    Always validate your data before training — never assume it's correct.
    """
    df = pd.read_csv(csv_path)

    # set() finds unique items. This checks if any expected column is missing.
    missing = set(ALL_FEATURE_COLS) - set(df.columns)
    if missing:
        # If columns are missing, stop immediately with a clear error
        raise ValueError(f"Missing columns in dataset: {missing}")

    print(f"[DataLoad] Loaded {len(df):,} records from {csv_path}")
    return df


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """
    After fitting the preprocessor, extract the full list of feature names.
    This is needed for SHAP explanations — we need to know what each column is called.

    After OHE, "confirmation_status" becomes multiple columns like:
      confirmation_status_CONFIRMED
      confirmation_status_DISPUTED
      confirmation_status_PENDING
      confirmation_status_UNCONFIRMED
    """
    # Get the OHE feature names from the categorical pipeline
    cat_features = (
        preprocessor
        .named_transformers_["cat"]   # Get the cat pipeline
        .named_steps["ohe"]           # Get the OHE step within it
        .get_feature_names_out(CAT_COLS)  # Get all generated column names
        .tolist()
    )

    # Numeric features keep their original names
    num_features = NUM_COLS

    # Combine: categorical features come first (matching ColumnTransformer order)
    return cat_features + num_features