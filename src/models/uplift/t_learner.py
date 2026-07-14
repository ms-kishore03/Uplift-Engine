"""T-Learner: two independent models, one per arm.

mu1(x) fit on the treated group only, mu0(x) fit on the control group only.
CATE(x) = mu1(x) - mu0(x).

Simple and often a strong baseline, but degrades when the two groups are very different sizes
(the model fit on the smaller group overfits) — that's the specific gap the X-learner patches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier

from src.config import RANDOM_SEED
from src.models.uplift.base import UpliftModel


class TLearner(UpliftModel):
    name = "t_learner"

    def __init__(self, base_estimator=None):
        template = base_estimator or GradientBoostingClassifier(random_state=RANDOM_SEED)
        self.mu0 = clone(template)
        self.mu1 = clone(template)

    def fit(self, X: pd.DataFrame, treatment: pd.Series, outcome: pd.Series) -> "TLearner":
        treated_mask = treatment == 1
        self.mu1.fit(X[treated_mask], outcome[treated_mask])
        self.mu0.fit(X[~treated_mask], outcome[~treated_mask])
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.mu1.predict_proba(X)[:, 1]
        p0 = self.mu0.predict_proba(X)[:, 1]
        return p1 - p0
