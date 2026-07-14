"""Loads the production model from the MLflow Model Registry — never a hardcoded file path
(see project spec Phase 8 / pitfall list). `src/train.py` sets the `champion` alias on whichever
model version won the most recent training run."""

from __future__ import annotations

from functools import lru_cache

import mlflow.pyfunc
from mlflow import MlflowClient

from src.config import MLFLOW_MODEL_NAME, MLFLOW_TRACKING_URI


@lru_cache(maxsize=1)
def load_production_model():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MLFLOW_MODEL_NAME}@champion"
    return mlflow.pyfunc.load_model(model_uri)


def get_underlying_wrapper(pyfunc_model):
    """Reach through the MLflow pyfunc wrapper to our UpliftPyfuncModel, to access
    feature_columns / history_quartile_bounds / avg_conversion_value directly."""
    return pyfunc_model.unwrap_python_model()


@lru_cache(maxsize=1)
def get_model_metadata() -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    version = client.get_model_version_by_alias(MLFLOW_MODEL_NAME, "champion")
    run = client.get_run(version.run_id)
    return {
        "model_name": MLFLOW_MODEL_NAME,
        "model_version": str(version.version),
        "model_learner": run.data.params.get("learner", "unknown"),
    }
