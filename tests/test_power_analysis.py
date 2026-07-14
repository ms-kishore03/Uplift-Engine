import pytest
from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail

from src.experiment_design.power_analysis import (
    achieved_power,
    check_historical_experiment_power,
    minimum_detectable_effect,
    required_sample_size_per_arm,
)


@pytest.mark.parametrize(
    "baseline_rate,mde",
    [
        (0.20, 0.05),
        (0.01, 0.005),
        (0.10, 0.02),
        (0.50, 0.10),
    ],
)
def test_matches_statsmodels_reference_within_one_percent(baseline_rate, mde):
    """Cross-check our from-scratch closed-form formula against statsmodels' independently
    implemented two-proportion sample size function (spec 9: 'matches known reference values')."""
    reference = samplesize_proportions_2indep_onetail(
        diff=mde, prop2=baseline_rate, power=0.8, alpha=0.05, alternative="two-sided"
    )
    ours = required_sample_size_per_arm(baseline_rate, mde, alpha=0.05, power=0.8)
    assert ours == pytest.approx(reference, rel=0.01)


def test_larger_mde_requires_smaller_sample():
    n_small_effect = required_sample_size_per_arm(0.10, mde=0.01)
    n_large_effect = required_sample_size_per_arm(0.10, mde=0.05)
    assert n_large_effect < n_small_effect


def test_higher_power_requires_larger_sample():
    n_80 = required_sample_size_per_arm(0.10, mde=0.02, power=0.80)
    n_95 = required_sample_size_per_arm(0.10, mde=0.02, power=0.95)
    assert n_95 > n_80


def test_tighter_alpha_requires_larger_sample():
    n_alpha_05 = required_sample_size_per_arm(0.10, mde=0.02, alpha=0.05)
    n_alpha_01 = required_sample_size_per_arm(0.10, mde=0.02, alpha=0.01)
    assert n_alpha_01 > n_alpha_05


def test_required_sample_size_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        required_sample_size_per_arm(1.5, mde=0.05)
    with pytest.raises(ValueError):
        required_sample_size_per_arm(0.5, mde=-0.01)
    with pytest.raises(ValueError):
        required_sample_size_per_arm(0.99, mde=0.05)  # p2 would exceed 1


def test_achieved_power_is_inverse_of_required_sample_size():
    n = required_sample_size_per_arm(0.10, mde=0.02, power=0.80)
    power = achieved_power(0.10, mde=0.02, n_per_arm=n)
    assert power == pytest.approx(0.80, abs=0.01)


def test_minimum_detectable_effect_is_consistent_with_required_sample_size():
    n = required_sample_size_per_arm(0.10, mde=0.03, power=0.80)
    mde_back = minimum_detectable_effect(0.10, n_per_arm=n, power=0.80)
    assert mde_back == pytest.approx(0.03, abs=0.002)


def test_check_historical_experiment_power_flags_underpowered_small_effect():
    # Small effect, small sample -> should not be adequately powered
    result = check_historical_experiment_power(
        control_n=500, control_conversions=25, treatment_n=500, treatment_conversions=30
    )
    assert result.was_adequately_powered is False


def test_check_historical_experiment_power_flags_well_powered_large_sample():
    # Same effect size, but huge sample -> should be adequately powered
    result = check_historical_experiment_power(
        control_n=50000, control_conversions=2500, treatment_n=50000, treatment_conversions=3000
    )
    assert result.was_adequately_powered is True
