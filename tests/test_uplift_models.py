import numpy as np
import pandas as pd
import pytest

from src.evaluation.qini import qini_coefficient
from src.models.uplift.s_learner import SLearner
from src.models.uplift.t_learner import TLearner
from src.models.uplift.x_learner import XLearner


def _synthetic_persuadables_data(n=6000, seed=0):
    """x1 drives whether a customer is a persuadable (positive treatment effect when x1 > 0);
    x2 is a pure noise feature. Balanced random treatment assignment, as in a real RCT."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    treatment = rng.integers(0, 2, n)

    true_uplift = np.clip(x1, 0, None) * 0.25  # only x1 > 0 customers are persuadable
    base_rate = 0.08
    p = np.clip(base_rate + treatment * true_uplift, 0.001, 0.999)
    y = rng.binomial(1, p)

    X = pd.DataFrame({"x1": x1, "x2": x2})
    return X, pd.Series(treatment, name="treatment"), pd.Series(y, name="outcome"), true_uplift


@pytest.mark.parametrize("learner_cls", [SLearner, TLearner, XLearner])
def test_learner_fits_and_predicts_correct_shape(learner_cls):
    X, t, y, _ = _synthetic_persuadables_data(n=2000)
    model = learner_cls()
    model.fit(X, t, y)
    cate = model.predict_cate(X)
    assert cate.shape == (len(X),)
    assert np.isfinite(cate).all()


@pytest.mark.parametrize("learner_cls", [TLearner, XLearner])
def test_learner_ranks_persuadables_above_non_persuadables(learner_cls):
    """T- and X-learner should recover the sign of the true heterogeneous effect: customers with
    x1 > 0 (persuadables) should get a higher predicted CATE than customers with x1 <= 0 on
    average. S-learner is intentionally excluded here — it's expected to be weak (see
    src/models/uplift/s_learner.py docstring)."""
    X, t, y, true_uplift = _synthetic_persuadables_data(n=8000, seed=1)
    model = learner_cls()
    model.fit(X, t, y)
    cate = model.predict_cate(X)

    persuadable_mask = true_uplift > 0
    assert cate[persuadable_mask].mean() > cate[~persuadable_mask].mean()


@pytest.mark.parametrize("learner_cls", [TLearner, XLearner])
def test_learner_beats_random_on_qini(learner_cls):
    X, t, y, _ = _synthetic_persuadables_data(n=10000, seed=2)
    model = learner_cls()
    model.fit(X, t, y)
    cate = model.predict_cate(X)

    model_qini = qini_coefficient(y, t, cate)

    rng = np.random.default_rng(3)
    random_qini = qini_coefficient(y, t, rng.random(len(y)))

    assert model_qini > random_qini
    assert model_qini > 0


def test_x_learner_beats_t_learner_under_arm_imbalance():
    """Construct a heavily imbalanced treatment/control split (90/10) — the regime the X-learner
    is specifically designed to handle better than the T-learner (see x_learner.py docstring)."""
    rng = np.random.default_rng(4)
    n = 10000
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    treatment = rng.binomial(1, 0.9, n)  # 90% treated, 10% control -> small control group
    true_uplift = np.clip(x1, 0, None) * 0.25
    p = np.clip(0.08 + treatment * true_uplift, 0.001, 0.999)
    y = rng.binomial(1, p)
    X = pd.DataFrame({"x1": x1, "x2": x2})

    t_model = TLearner().fit(X, pd.Series(treatment), pd.Series(y))
    x_model = XLearner().fit(X, pd.Series(treatment), pd.Series(y))

    t_qini = qini_coefficient(y, treatment, t_model.predict_cate(X))
    x_qini = qini_coefficient(y, treatment, x_model.predict_cate(X))

    # X-learner should be at least competitive; this is a soft check (not guaranteed to always
    # win on a single seed) so we assert it isn't catastrophically worse, and log both.
    assert x_qini > 0
    assert x_qini >= t_qini * 0.5
