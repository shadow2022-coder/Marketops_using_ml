import numpy as np # for random number generation
import pandas as pd # for working with data tables
from datetime import datetime, timedelta # for working with date and time
import random # python inbuilts randomness
import os # os helps us to interact with the file system(create folders, check paths)

SEED = 42 #Setting seed value so the random numbers generated will be the same everytiime
np.random.seed(SEED)
random.seed(SEED)

#Let's add some basic bank details in a list and then add the values to them using dictionary
ASSET_CLASSES = ["Equity", "Fixed Income", "FX", "Rates", "Credit", "Commodity"]

# Now we add the dictionary i mean to make them as dictionary and add values
PRODUCT_TYPES = {
    "Equity":        ["Cash Equity", "Equity Swap", "CFD"],
    "Fixed Income":  ["Government Bond", "Corporate Bond", "Repo", "Reverse Repo"],
    "FX":            ["FX Spot", "FX Forward", "FX Swap", "NDF"],
    "Rates":         ["IRS", "OIS", "Swaption", "CCS"],
    "Credit":        ["CDS", "CLO Tranche", "TRS"],
    "Commodity":     ["Commodity Swap", "Commodity Forward"],
}

# Now lets add counter parties
COUNTERPARTIES = [f"CP_{str(i).zfill(4)}" for i in range(1, 201)]

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CHF", "SGD", "HKD", "AUD"]

# The three global regions used in banking operations
REGIONS = ["AMRS", "EMEA", "APAC"]

# Real trade booking systems used at banks
BOOKING_SYSTEMS = ["Murex", "Summit", "Calypso", "Traiana", "FIS"]

# Types of exceptions that appear in an ops exception queue
EXCEPTION_TYPES = [
    "SSI_MISSING",          # No settlement instructions on file
    "CONFIRMATION_DELAY",   # Counterparty hasn't confirmed the trade
    "MATCHING_BREAK",       # Both sides disagree on trade details
    "NOSTRO_BREAK",         # Cash account reconciliation issue
    "COUNTERPARTY_DISPUTE", # Counterparty disputes the trade
    "NONE",                 # No exception — this is a normal trade
]

# The internal ops teams that handle exceptions
OPS_QUEUES = [
    "Settlement_Ops",
    "Confirmation_Desk",
    "Exception_Management",
    "Nostro_Reconciliation",
    "Client_Services",
]

# Has the counterparty confirmed the trade?
CONFIRMATION_STATUSES = ["CONFIRMED", "UNCONFIRMED", "DISPUTED", "PENDING"]

# Do both sides agree on trade details?
MATCHING_STATUSES = ["MATCHED", "UNMATCHED", "PARTIAL_MATCH", "NOT_REQUIRED"]

# Are settlement instructions valid?
SSI_STATUSES = ["VALID", "MISSING", "EXPIRED", "INCORRECT"]

# Settlement cycles: how many days after trade date does settlement happen?
SETTLEMENT_CYCLES = {"T+1": 1, "T+2": 2, "T+3": 3}

# Now let's create a function for generating the random date
def _random_date(start: datetime, end: datetime) -> datetime:
    # This function generates random date and time from start to end
    delta = end - start
    return start + timedelta(seconds=random.randint(0, int(delta.total_seconds())))

# Now let's create a function for settlement cycle
def _assign_settlement_cycle(asset_class: str) -> str:
    mapping = {
        "Equity":       "T+2",
        "Fixed Income": "T+2",
        "FX":           "T+2",
        "Rates":        "T+2",
        "Credit":       "T+3",
        "Commodity":    "T+3",
    }
    # .get() returns the value for the key, or "T+2" if key not found
    return mapping.get(asset_class, "T+2")

#Now a function for computer_settllement_failure
def _compute_settlement_failure(row: pd.Series, noise: float) -> int:
    # Start with zero risk
    score = 0.0

    # SSI problems are the #1 cause of settlement failure
    if row["ssi_status"] == "MISSING":    score += 0.40
    if row["ssi_status"] == "INCORRECT":  score += 0.30
    if row["ssi_status"] == "EXPIRED":    score += 0.25

    # If trade details don't match, settlement cannot proceed
    if row["matching_status"] == "UNMATCHED": score += 0.25

    # If counterparty hasn't confirmed or is disputing, high risk
    if row["confirmation_status"] in ("UNCONFIRMED", "DISPUTED"): score += 0.20

    # High-risk counterparties fail more often
    if row["counterparty_risk_score"] > 0.70: score += 0.20

    # If this counterparty has failed before, likely to fail again
    if row["previous_counterparty_failure_rate"] > 0.15: score += 0.15

    # These exception types strongly correlate with settlement failure
    if row["exception_type"] in ("MATCHING_BREAK", "NOSTRO_BREAK"): score += 0.20

    # Market stress increases failure probability
    if row["market_volatility_score"] > 0.75: score += 0.10

    # Very large trades have slightly more operational complexity
    if row["notional_amount"] > 50_000_000: score += 0.05

    # Add random noise — real data is never perfectly deterministic
    score += noise

    # If score crosses this threshold, label as failed
    # int() converts True/False to 1/0
    return int(score >= 0.55)
def _compute_sla_breach(row: pd.Series, noise: float) -> int:
    score = 0.0

    # This is the most important feature: age vs deadline ratio
    # If exception_age is 22 hours and deadline is 24 hours, ratio = 0.917
    ratio = row["exception_age_hours"] / max(row["sla_deadline_hours"], 1)

    if ratio > 0.85:   score += 0.45   # Nearly out of time
    elif ratio > 0.60: score += 0.20   # Getting close

    # Confirmation issues slow down resolution
    if row["confirmation_status"] in ("UNCONFIRMED", "DISPUTED"): score += 0.20

    # Trades already in the escalation queue are more likely to breach
    if row["ops_queue"] == "Exception_Management": score += 0.10

    # Any active exception increases breach risk
    if row["exception_type"] != "NONE": score += 0.10

    # High-risk counterparties are slower to resolve
    if row["counterparty_risk_score"] > 0.70: score += 0.10

    score += noise
    return int(score >= 0.50)


def generate_trade_data(n_records: int = 10_000) -> pd.DataFrame:
    # We'll build a list of dictionaries, then convert to DataFrame at the end
    # This is faster than appending to a DataFrame row by row
    records = []

    # Date range for our trades: Jan 2023 to Jun 2024
    start_dt = datetime(2023, 1, 1)
    end_dt   = datetime(2024, 6, 30)

    # Generate one record at a time
    for i in range(n_records):

        # Unique trade ID: TRD-0000001, TRD-0000002, etc.
        # zfill(7) pads with zeros to 7 digits
        trade_id = f"TRD-{str(i + 1).zfill(7)}"

        # Pick a random asset class
        asset_class = random.choice(ASSET_CLASSES)

        # Pick a product that belongs to that asset class
        product = random.choice(PRODUCT_TYPES[asset_class])

        # Pick a random counterparty
        cp_id = random.choice(COUNTERPARTIES)

        # Make some counterparties consistently riskier than others
        # int() extracts the number from "CP_0042" → 42
        cp_seed = int(cp_id.split("_")[1])
        # beta distribution gives values between 0 and 1, skewed low
        # We add a small amount based on cp_seed so some CPs are always riskier
        cp_risk = round(
            np.clip(np.random.beta(2, 5) + (cp_seed % 10) * 0.03, 0.0, 1.0),
            4
        )

        # Random trade date within our range
        trade_date = _random_date(start_dt, end_dt)

        # Settlement date = trade date + cycle days (1, 2, or 3)
        cycle_label = _assign_settlement_cycle(asset_class)
        cycle_days  = SETTLEMENT_CYCLES[cycle_label]
        settle_date = trade_date + timedelta(days=cycle_days)

        # Random currency
        currency = random.choice(CURRENCIES)

        # Log-normal distribution for notional amounts
        # Most trades are small, but a few are very large (realistic for banking)
        # mean=13.5 means the typical trade is around e^13.5 ≈ £730,000
        notional = round(np.random.lognormal(mean=13.5, sigma=2.0), 2)

        region  = random.choice(REGIONS)
        booking = random.choice(BOOKING_SYSTEMS)

        # np.random.choice with p= lets you set probabilities for each option
        # p must sum to 1.0
        # Most trades are confirmed (65%), some are not (18%), few are disputed (10%)
        conf_status = np.random.choice(
            CONFIRMATION_STATUSES,
            p=[0.65, 0.18, 0.10, 0.07]
        )

        match_status = np.random.choice(
            MATCHING_STATUSES,
            p=[0.68, 0.17, 0.10, 0.05]
        )

        ssi_status = np.random.choice(
            SSI_STATUSES,
            p=[0.72, 0.12, 0.08, 0.08]
        )

        # Pick exception type — 45% of trades have no exception (NONE)
        exc_type = np.random.choice(
            EXCEPTION_TYPES,
            p=[0.10, 0.12, 0.10, 0.08, 0.05, 0.55]
        )

        # If unconfirmed but no exception flagged yet, make it a confirmation delay
        # This adds realistic correlation between fields
        if conf_status in ("UNCONFIRMED", "DISPUTED") and exc_type == "NONE":
            exc_type = "CONFIRMATION_DELAY"

        # Exception age: how long has this been in the queue?
        # Trades with exceptions have been open longer on average
        if exc_type != "NONE":
            # exponential distribution: most exceptions are caught early,
            # but some linger for a long time
            exc_age_hrs = round(np.random.exponential(scale=12), 1)
        else:
            # Normal trades have minimal exception age
            exc_age_hrs = round(np.random.uniform(0, 4), 1)

        # Which ops team is handling this?
        ops_queue = np.random.choice(
            OPS_QUEUES,
            p=[0.30, 0.25, 0.25, 0.12, 0.08]
        )

        # Historical failure rate for this counterparty
        # Beta distribution skewed right — most CPs rarely fail
        prev_fail_rate = round(np.random.beta(1.5, 8), 4)

        # Market volatility score for the trade date
        vol_score = round(np.random.beta(2, 3), 4)

        # SLA deadline in hours — how long does ops have to resolve this?
        sla_deadline = float(
            np.random.choice([4, 8, 12, 24, 48], p=[0.10, 0.25, 0.30, 0.25, 0.10])
        )

        # Add this trade's data as a dictionary to our list
        records.append({
            "trade_id":                           trade_id,
            "asset_class":                        asset_class,
            "product_type":                       product,
            "counterparty_id":                    cp_id,
            "counterparty_risk_score":            cp_risk,
            "trade_date":                         trade_date.strftime("%Y-%m-%d"),
            "settlement_date":                    settle_date.strftime("%Y-%m-%d"),
            "settlement_cycle":                   cycle_label,
            "currency":                           currency,
            "notional_amount":                    notional,
            "region":                             region,
            "booking_system":                     booking,
            "confirmation_status":                conf_status,
            "matching_status":                    match_status,
            "ssi_status":                         ssi_status,
            "exception_type":                     exc_type,
            "exception_age_hours":                exc_age_hrs,
            "ops_queue":                          ops_queue,
            "previous_counterparty_failure_rate": prev_fail_rate,
            "market_volatility_score":            vol_score,
            "sla_deadline_hours":                 sla_deadline,
        })

    # Convert list of dicts to a DataFrame — this is the standard pattern
    df = pd.DataFrame(records)

    # ── Generate labels ───────────────────────────────────────────────────────
    # Labels are what we want to predict: did this trade fail? did it breach SLA?

    # Generate random noise for each row — between -0.10 and +0.10
    # This makes labels slightly imperfect, like real data
    noise_sf  = np.random.uniform(-0.10, 0.10, size=len(df))
    noise_sla = np.random.uniform(-0.10, 0.10, size=len(df))

    # Apply the label functions to every row
    # iterrows() loops through rows — slow but readable for now
    sf_labels  = []
    sla_labels = []

    for i, row in df.iterrows():
        sf_labels.append(_compute_settlement_failure(row, noise_sf[i]))
        sla_labels.append(_compute_sla_breach(row, noise_sla[i]))

    df["is_settlement_failed"] = sf_labels
    df["is_sla_breached"]      = sla_labels

    # Print a summary so you can sanity-check the output
    print(f"[DataGen] Generated {len(df):,} records")
    print(f"[DataGen] Settlement failure rate : {df['is_settlement_failed'].mean():.2%}")
    print(f"[DataGen] SLA breach rate         : {df['is_sla_breached'].mean():.2%}")

    return df


# This block only runs when you execute this file directly
# It does NOT run when another file imports this module
if __name__ == "__main__":
    # Make sure the data folder exists
    os.makedirs("data", exist_ok=True)

    # Generate the data
    df = generate_trade_data(n_records=10_000)

    # Save to CSV
    df.to_csv("data/trade_operations.csv", index=False)
    print("[DataGen] Saved → data/trade_operations.csv")