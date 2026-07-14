"""X-Learner (Kunzel et al. 2019): fixes the T-learner's group-imbalance weakness.

Stage 1 — same as T-learner: mu1(x) on treated, mu0(x) on control.
Stage 2 — impute individual treatment effects using the *other* arm's model as a counterfactual:
    D1_i = Y1_i - mu0(X1_i)   for treated units   (actual outcome minus predicted control outcome)
    D0_i = mu1(X0_i) - Y0_i   for control units    (predicted treated outcome minus actual outcome)
  then regress tau1(x) on (X1, D1) and tau0(x) on (X0, D0).
Stage 3 — combine with a propensity model g(x) = P(T=1 | X):
    CATE(x) = g(x) * tau0(x) + (1 - g(x)) * tau1(x)

The propensity weighting means each region of X gets more weight from whichever tau model was fit
on more data there — this is what makes X-learner outperform T-learner under arm-size imbalance.
Relevant here because the Hillstrom "No E-Mail" control group is compared against a single email
arm of a different size once we split by treatment_arm (see src/data/features.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED
from src.models.uplift.base import UpliftModel


class XLearner(UpliftModel):
    name = "x_learner"

    def __init__(self, outcome_estimator=None, effect_estimator=None, propensity_estimator=None):
        outcome_template = outcome_estimator or GradientBoostingClassifier(random_state=RANDOM_SEED)
        self.mu0 = clone(outcome_template)
        self.mu1 = clone(outcome_template)

        effect_template = effect_estimator or GradientBoostingRegressor(random_state=RANDOM_SEED)
        self.tau0 = clone(effect_template)
        self.tau1 = clone(effect_template)

        self.propensity_model = propensity_estimator or LogisticRegression(max_iter=1000)

    def fit(self, X: pd.DataFrame, treatment: pd.Series, outcome: pd.Series) -> "XLearner":
        treated_mask = (treatment == 1).values
        X1, y1 = X[treated_mask], outcome[treated_mask]
        X0, y0 = X[~treated_mask], outcome[~treated_mask]

        # Stage 1: outcome models per arm
        self.mu1.fit(X1, y1)
        self.mu0.fit(X0, y0)

        # Stage 2: imputed treatment effects, using the other arm's model as counterfactual
        D1 = y1.values - self.mu0.predict_proba(X1)[:, 1]
        D0 = self.mu1.predict_proba(X0)[:, 1] - y0.values
        self.tau1.fit(X1, D1)
        self.tau0.fit(X0, D0)

        # Stage 3: propensity model for the final weighted combination
        self.propensity_model.fit(X, treatment)

        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        g = self.propensity_model.predict_proba(X)[:, 1]
        tau0_pred = self.tau0.predict(X)
        tau1_pred = self.tau1.predict(X)
        return g * tau0_pred + (1 - g) * tau1_pred
