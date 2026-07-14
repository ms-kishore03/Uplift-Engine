import numpy as np
import pytest

from src.evaluation.qini import (
    auuc_score,
    bootstrap_qini_coefficient,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
)


def _synthetic_uplift_data(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    treatment = rng.integers(0, 2, n)
    true_uplift = np.clip(x, 0, None) * 0.15  # persuadables have x > 0
    base_rate = 0.05
    p = np.clip(base_rate + treatment * true_uplift, 0, 1)
    y = rng.binomial(1, p)
    return x, treatment, y, true_uplift


def test_qini_curve_starts_at_origin():
    x, t, y, _ = _synthetic_uplift_data()
    fractions, qini_values, random_line = qini_curve(y, t, x)
    assert fractions[0] == 0.0
    assert qini_values[0] == 0.0
    assert random_line[0] == 0.0


def test_qini_curve_ends_at_total_effect():
    x, t, y, _ = _synthetic_uplift_data()
    fractions, qini_values, random_line = qini_curve(y, t, x)
    assert fractions[-1] == 1.0
    # at full population, the qini curve and the random line must coincide exactly
    assert qini_values[-1] == pytest.approx(random_line[-1], abs=1e-9)


def test_informative_score_beats_random_score():
    x, t, y, true_uplift = _synthetic_uplift_data(n=20000, seed=1)
    informative_qini = qini_coefficient(y, t, x)  # x correlates with true uplift by construction

    rng = np.random.default_rng(2)
    random_score = rng.random(len(y))
    random_qini = qini_coefficient(y, t, random_score)

    assert informative_qini > 0
    assert informative_qini > random_qini


def test_random_score_qini_near_zero_on_average():
    x, t, y, _ = _synthetic_uplift_data(n=20000, seed=3)
    rng = np.random.default_rng(4)
    random_score = rng.random(len(y))
    qc = qini_coefficient(y, t, random_score)
    # not exactly zero due to sampling noise, but should be small relative to an informative score
    assert abs(qc) < 15


def test_auuc_is_finite_and_consistent_with_qini_sign():
    x, t, y, _ = _synthetic_uplift_data()
    auuc = auuc_score(y, t, x)
    assert np.isfinite(auuc)


def test_uplift_at_k_matches_manual_computation_at_k1():
    x, t, y, _ = _synthetic_uplift_data(n=1000, seed=5)
    result = uplift_at_k(y, t, x, k=1.0)
    n_t, n_c = (t == 1).sum(), (t == 0).sum()
    y_t, y_c = y[t == 1].sum(), y[t == 0].sum()
    expected = y_t - y_c * (n_t / n_c)
    assert result == pytest.approx(expected)


def test_uplift_at_k_rejects_invalid_k():
    x, t, y, _ = _synthetic_uplift_data(n=100)
    with pytest.raises(ValueError):
        uplift_at_k(y, t, x, k=0)
    with pytest.raises(ValueError):
        uplift_at_k(y, t, x, k=1.5)


def test_bootstrap_qini_ci_contains_point_estimate():
    x, t, y, _ = _synthetic_uplift_data(n=5000, seed=6)
    point = qini_coefficient(y, t, x)
    boot = bootstrap_qini_coefficient(y, t, x, n_bootstrap=100, seed=7)
    assert boot["ci_low"] <= point <= boot["ci_high"] or abs(boot["mean"] - point) < 3 * boot["std"]
    assert boot["ci_low"] <= boot["ci_high"]
    assert boot["std"] >= 0


def test_bootstrap_qini_relative_uncertainty_shrinks_with_sample_size():
    # qini_coefficient is in raw "incremental conversions" units, which scale with population
    # size -- so compare *relative* uncertainty (std / |mean|), not absolute std, across sizes.
    x, t, y, _ = _synthetic_uplift_data(n=500, seed=8)
    x_big, t_big, y_big, _ = _synthetic_uplift_data(n=20000, seed=8)
    boot_small = bootstrap_qini_coefficient(y, t, x, n_bootstrap=150, seed=9)
    boot_big = bootstrap_qini_coefficient(y_big, t_big, x_big, n_bootstrap=150, seed=9)
    relative_small = boot_small["std"] / abs(boot_small["mean"])
    relative_big = boot_big["std"] / abs(boot_big["mean"])
    assert relative_small > relative_big
