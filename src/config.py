"""Central config, loaded from environment (.env in local dev, real env vars in containers)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://uplift:uplift_dev_password@localhost:5432/uplift_engine",
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "uplift_engine_champion")

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Business assumptions used consistently across profit simulation — see docs/problem_brief.md
EMAIL_SEND_COST = float(os.getenv("EMAIL_SEND_COST", "0.08"))
CONVERSION_MARGIN_RATE = float(os.getenv("CONVERSION_MARGIN_RATE", "0.40"))

RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"

RANDOM_SEED = 42

TREATMENT_COLUMN = "is_treated"
OUTCOME_COLUMN = "converted"
SPEND_COLUMN = "spend"

FEATURE_COLUMNS = [
    "recency",
    "history",
    "history_quartile",
    "purchased_mens_history",
    "purchased_womens_history",
    "is_newbie",
    "bought_both_categories",
    "is_multichannel",
    "new_and_recent",
    "zip_code",
    "channel",
    "recency_bucket",
]

CATEGORICAL_FEATURES = ["zip_code", "channel", "recency_bucket"]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
