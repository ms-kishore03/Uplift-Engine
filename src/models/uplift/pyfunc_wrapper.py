"""Wraps any UpliftModel as an MLflow pyfunc so it can be logged to, and served from, the MLflow
Model Registry (Phase 8). Carries everything inference needs alongside the fitted model itself:
the exact training-time feature column order (sklearn/econml estimators require the same columns
in the same order at predict time) and the historical spend-per-conversion figure used to convert a
CATE (a probability delta) into a targeting recommendation against EMAIL_SEND_COST /
CONVERSION_MARGIN_RATE (see src/serving/api.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import mlflow.pyfunc

from src.models.uplift.base import UpliftModel


class UpliftPyfuncModel(mlflow.pyfunc.PythonModel):
    def __init__(
        self,
        uplift_model: UpliftModel,
        feature_columns: list[str],
        history_quartile_bounds: list[float],
        avg_conversion_value: float,
    ):
        self.uplift_model = uplift_model
        self.feature_columns = feature_columns
        self.history_quartile_bounds = history_quartile_bounds
        self.avg_conversion_value = avg_conversion_value

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = model_input.reindex(columns=self.feature_columns, fill_value=0)
        cate = self.uplift_model.predict_cate(X)

        interval = self.uplift_model.predict_cate_interval(X)
        if interval is not None:
            lower, upper = interval
        else:
            lower = np.full_like(cate, np.nan, dtype=float)
            upper = np.full_like(cate, np.nan, dtype=float)

        return pd.DataFrame({"cate": cate, "ci_lower": lower, "ci_upper": upper})
