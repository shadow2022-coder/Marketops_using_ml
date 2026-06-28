"""
api/database.py

Database setup and models for logging predictions.

We use SQLite for simplicity — it stores everything in a single file
called marketops.db in your project folder.

In a real bank this would be PostgreSQL, but the code is almost identical.
Changing from SQLite to PostgreSQL is a one-line config change with SQLAlchemy.
"""

# Column types for defining table structure
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    Text,
)

# declarative_base lets you define database tables as Python classes
from sqlalchemy.orm import declarative_base, sessionmaker

# datetime is used to automatically record when each prediction was made
from datetime import datetime


# The database file will be created as marketops.db in your project root
# sqlite:/// means "use SQLite, file at this path"
DATABASE_URL = "sqlite:///./marketops.db"

# create_engine is the connection to the database
# check_same_thread=False is required for SQLite when used with FastAPI
# (FastAPI handles multiple requests on different threads)
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

# Base is the parent class for all our database table definitions
Base = declarative_base()

# SessionLocal is a factory for creating database sessions
# A session is a temporary connection where you read/write data
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ── Table Definitions ─────────────────────────────────────────────────────────

class PredictionLog(Base):
    """
    Every prediction the API makes gets logged here.
    One row = one API call.
    """
    # The name of the table in the database
    __tablename__ = "predictions_log"

    # Primary key: unique ID for each row, auto-increments (1, 2, 3, ...)
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Which trade was scored?
    trade_id = Column(String, nullable=False)

    # Which model made the prediction? ('settlement', 'sla', 'anomaly')
    model_type = Column(String, nullable=False)

    # The probability output (0.0 to 1.0)
    # nullable=True because anomaly detection returns a score, not a probability
    prediction_proba = Column(Float, nullable=True)

    # Was this trade flagged as risky? (True/False)
    is_flagged = Column(Boolean, nullable=False)

    # The anomaly score from Isolation Forest
    # Only populated for anomaly detection calls, null for others
    anomaly_score = Column(Float, nullable=True)

    # Risk level string: 'HIGH', 'MEDIUM', or 'LOW'
    risk_level = Column(String, nullable=True)

    # Automatically set to the current UTC time when the row is created
    # default= runs this function at insert time, not at class definition time
    timestamp = Column(DateTime, default=datetime.utcnow)

    # Store the full request as a JSON string
    # This lets you replay any prediction or debug issues later
    # Text can hold any length string (unlike String which has a limit)
    request_payload = Column(Text, nullable=True)


def create_tables():
    """
    Creates all tables defined above if they don't already exist.
    Safe to call multiple times — won't wipe existing data.
    """
    Base.metadata.create_all(bind=engine)


def get_db():
    """
    Dependency function for FastAPI.

    FastAPI calls this automatically to give each endpoint a database session.
    The 'yield' pattern means:
      - Code before yield runs before the endpoint
      - Code after yield (finally block) runs after the endpoint finishes
    This guarantees the session is always closed, even if an error occurs.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()