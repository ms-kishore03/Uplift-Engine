"""Postgres connection + query helpers, and the raw-CSV -> raw-table loader.

All feature engineering lives in SQL (sql/staging, sql/marts); this module's only job is moving
bytes between the CSV, the database, and pandas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import DATABASE_URL, PROJECT_ROOT, RAW_CSV_PATH

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL)
    return _engine


def run_sql_file(path: Path) -> None:
    sql = path.read_text()
    with get_engine().begin() as conn:
        conn.execute(text(sql))


def build_schema() -> None:
    """Run raw DDL, then staging views, then marts views, in order."""
    sql_dir = PROJECT_ROOT / "sql"
    run_sql_file(sql_dir / "raw" / "01_load_raw.sql")
    load_raw_csv()
    run_sql_file(sql_dir / "staging" / "stg_email_experiment.sql")
    run_sql_file(sql_dir / "marts" / "fct_customer_campaign.sql")


def load_raw_csv(csv_path: Path = RAW_CSV_PATH) -> int:
    """Load the Hillstrom CSV into raw.email_experiment. Assumes the table already exists
    (created by sql/raw/01_load_raw.sql) and is empty."""
    df = pd.read_csv(csv_path)
    df.to_sql(
        "email_experiment",
        get_engine(),
        schema="raw",
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )
    return len(df)


def query_df(sql: str) -> pd.DataFrame:
    return pd.read_sql(sql, get_engine())


def get_customer_campaign_df() -> pd.DataFrame:
    # ORDER BY row_id: without it, Postgres gives no row-order guarantee across queries, which
    # would make index-based train/test splits (train_test_split on X.index) non-reproducible
    # across notebook runs even with a fixed random_state.
    return query_df("SELECT * FROM marts.fct_customer_campaign ORDER BY row_id")
