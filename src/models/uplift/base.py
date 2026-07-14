"""Shared interface every uplift meta-learner implements.

CATE = Conditional Average Treatment Effect. For a binary outcome (conversion), this is
P(convert | X, treated) - P(convert | X, control) for a given customer — the individual-level
uplift score. This is the actual deliverable of Phase 4, not a single population-average number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class UpliftModel(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, treatment: pd.Series, outcome: pd.Series) -> "UpliftModel":
        """Fit the model. treatment and outcome are 0/1 int series aligned with X's index."""
        raise NotImplementedError

    @abstractmethod
    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        """Return one CATE estimate per row of X."""
        raise NotImplementedError

    def predict_cate_interval(self, X: pd.DataFrame, alpha: float = 0.05):
        """Optional: (lower, upper) confidence bounds per row. Only CausalForestUplift implements
        this natively; other learners fall back to None."""
        return None
