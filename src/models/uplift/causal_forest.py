"""Causal Forest via econml's CausalForestDML (Generalized Random Forest lineage).

Unlike the meta-learners above, this directly estimates heterogeneous treatment effects using
"honest" splitting: each tree uses disjoint subsamples to (a) decide split points and (b) estimate
the effect within each leaf, which avoids the overfitting bias a single-sample tree would have.
It also produces valid confidence intervals per prediction via effect_interval() — that interval is
what lets the API return "target / do not target ± uncertainty" instead of a bare point estimate.

Double-ML mechanism: model_y and model_t predict outcome and treatment from X first; the forest
then explains the *residuals* of Y against the *residuals* of T, which removes confounding by X
before estimating the effect. Since treatment here is genuinely randomized (RCT), there's no real
confounding to remove — the double-ML step still helps by reducing variance from features that
predict outcome regardless of treatment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from src.config import RANDOM_SEED
from src.models.uplift.base import UpliftModel


class CausalForestUplift(UpliftModel):
    name = "causal_forest"

    def __init__(self, n_estimators: int = 500, min_samples_leaf: int = 50):
        self.model = CausalForestDML(
            model_y=GradientBoostingRegressor(random_state=RANDOM_SEED, max_depth=3),
            model_t=GradientBoostingClassifier(random_state=RANDOM_SEED, max_depth=3),
            discrete_treatment=True,
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_SEED,
            cv=3,
        )

    def fit(self, X: pd.DataFrame, treatment: pd.Series, outcome: pd.Series) -> "CausalForestUplift":
        self.model.fit(Y=outcome.values, T=treatment.values, X=X.values)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.effect(X.values)

    def predict_cate_interval(self, X: pd.DataFrame, alpha: float = 0.05):
        lower, upper = self.model.effect_interval(X.values, alpha=alpha)
        return lower, upper
