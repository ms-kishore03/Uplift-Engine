"""Phase 3 baseline: a standard "predict conversion" classifier, ignoring the causal structure.

This exists to be shown as the wrong tool for a targeting decision, not as a real deliverable
(see docs/problem_brief.md). It ranks customers by P(convert | X) — which conflates persuadables
with sure things, since a sure thing has high P(convert) whether or not they're treated. The
notebook that uses this module explicitly cross-tabulates the baseline's top decile against the
uplift model's top decile to show the mis-ranking.

Treatment (`is_treated`) must never be passed into this model's features — that would leak the
randomized assignment into what's framed as a pure behavioral-prediction task.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED


class BaselineConversionModel:
    def __init__(self, kind: str = "gbm"):
        if kind == "logistic":
            self.model = LogisticRegression(max_iter=1000)
        elif kind == "gbm":
            self.model = GradientBoostingClassifier(random_state=RANDOM_SEED)
        else:
            raise ValueError(f"Unknown kind: {kind}")
        self.kind = kind

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaselineConversionModel":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
