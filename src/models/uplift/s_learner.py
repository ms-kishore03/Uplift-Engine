"""S-Learner: a single model with treatment as an extra feature.

CATE(x) = P(Y=1 | X=x, T=1) - P(Y=1 | X=x, T=0), both read off the *same* fitted model.

Weakest of the four learners: gradient-boosted trees routinely under-split on the treatment
indicator when it's just one feature among many, especially if the treatment effect is small
relative to the main effects of X — the model can end up nearly ignoring treatment altogether,
collapsing CATE estimates toward zero. Included specifically to show that limitation, not as a
competitive candidate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from src.config import RANDOM_SEED
from src.models.uplift.base import UpliftModel


class SLearner(UpliftModel):
    name = "s_learner"

    def __init__(self, base_estimator=None):
        self.model = base_estimator or GradientBoostingClassifier(random_state=RANDOM_SEED)

    def fit(self, X: pd.DataFrame, treatment: pd.Series, outcome: pd.Series) -> "SLearner":
        X_aug = X.copy()
        X_aug["__treatment__"] = treatment.values
        self.model.fit(X_aug, outcome)
        self._columns = X_aug.columns
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        X1 = X.copy()
        X1["__treatment__"] = 1
        X0 = X.copy()
        X0["__treatment__"] = 0
        p1 = self.model.predict_proba(X1[self._columns])[:, 1]
        p0 = self.model.predict_proba(X0[self._columns])[:, 1]
        return p1 - p0
