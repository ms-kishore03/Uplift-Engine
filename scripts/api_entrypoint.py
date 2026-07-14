"""Container entrypoint for the API service: makes `docker compose up` a genuine one-command
bring-up (project spec Phase 8.4) by bootstrapping the SQL layer and the registered model on first
run, then handing off to uvicorn. Idempotent — safe to run on every container start.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from sqlalchemy.exc import OperationalError, ProgrammingError


def _wait_for_postgres(max_wait_seconds: int = 60):
    from src.data.load import get_engine
    from sqlalchemy import text

    deadline = time.time() + max_wait_seconds
    while time.time() < deadline:
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except OperationalError:
            time.sleep(2)
    raise RuntimeError("Postgres did not become reachable in time")


def _ensure_schema_and_data():
    from src.data.load import build_schema, query_df

    try:
        query_df("SELECT 1 FROM marts.fct_customer_campaign LIMIT 1")
        print("Schema + data already present.")
        return
    except (ProgrammingError, OperationalError):
        pass

    print("Marts table missing — downloading data and building SQL schema...")
    from data.download_data import download

    download()
    build_schema()
    print("Schema + data ready.")


def _ensure_model_registered():
    from src.serving.model_loader import get_model_metadata

    try:
        metadata = get_model_metadata()
        print(f"Champion model already registered: {metadata}")
        return
    except Exception:
        pass

    print("No champion model registered — training now (this can take a few minutes)...")
    import src.train as train

    train.main()


if __name__ == "__main__":
    _wait_for_postgres()
    _ensure_schema_and_data()
    _ensure_model_registered()

    port = os.getenv("API_PORT", "8000")
    os.execvp("uvicorn", ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", port])
