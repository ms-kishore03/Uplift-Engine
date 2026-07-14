"""Power analysis for two-proportion A/B tests, implemented from the closed-form formula (not
just a library call) so it can be defended and derived in an interview.

Given baseline conversion rate p1, a minimum detectable effect (MDE, absolute), significance level
alpha, and desired power (1 - beta), the required sample size per arm for a two-sided two-proportion
z-test is:

    n = (z_(alpha/2) + z_beta)^2 * [p1(1-p1) + p2(1-p2)] / (p1 - p2)^2

where p2 = p1 + MDE. This is the standard formula (e.g. Fleiss, Levin & Paik 2003); it assumes
equal allocation between arms and a normal approximation to the binomial, which is accurate for the
sample sizes typical of marketing experiments (thousands+).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm


def required_sample_size_per_arm(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """Minimum sample size per arm to detect an absolute effect of size `mde` on a baseline
    conversion rate of `baseline_rate`, at the given significance level and power."""
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be in (0, 1)")
    if mde <= 0:
        raise ValueError("mde must be positive")
    p1 = baseline_rate
    p2 = baseline_rate + mde
    if not 0 < p2 < 1:
        raise ValueError("baseline_rate + mde must be in (0, 1)")

    z_alpha = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)
    z_beta = norm.ppf(power)

    numerator = (z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))
    denominator = (p2 - p1) ** 2
    n = numerator / denominator
    return math.ceil(n)


def achieved_power(
    baseline_rate: float,
    mde: float,
    n_per_arm: int,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Given a fixed sample size per arm, what power does the test actually have to detect `mde`?
    Inverse of required_sample_size_per_arm — used to check whether a *past* experiment (like the
    original Hillstrom run) was adequately powered for the effect size it ended up finding."""
    p1 = baseline_rate
    p2 = baseline_rate + mde
    z_alpha = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)

    se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_arm)
    z_beta = abs(p2 - p1) / se - z_alpha
    return float(norm.cdf(z_beta))


def minimum_detectable_effect(
    baseline_rate: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> float:
    """Inverse in the other direction: given a fixed sample size, what's the smallest effect you
    could reliably (at the given power) detect? Solved by bisection since p2 appears on both sides
    of the closed-form equation (variance depends on p2)."""
    lo, hi = 1e-6, 1 - baseline_rate - 1e-6
    for _ in range(100):
        mid = (lo + hi) / 2
        n_needed = required_sample_size_per_arm(baseline_rate, mid, alpha, power, two_sided)
        if n_needed > n_per_arm:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass
class PowerCheckResult:
    baseline_rate: float
    observed_effect: float
    n_per_arm: int
    alpha: float
    achieved_power: float
    required_n_for_80pct_power: int
    was_adequately_powered: bool


def check_historical_experiment_power(
    control_n: int,
    control_conversions: int,
    treatment_n: int,
    treatment_conversions: int,
    alpha: float = 0.05,
    power_threshold: float = 0.80,
) -> PowerCheckResult:
    """Was a historical experiment (e.g. the original Hillstrom run) adequately powered to detect
    the effect it actually found? Uses the smaller of the two arm sizes as `n_per_arm` (the
    binding constraint under equal-allocation power formulas)."""
    baseline_rate = control_conversions / control_n
    treatment_rate = treatment_conversions / treatment_n
    observed_effect = treatment_rate - baseline_rate
    n_per_arm = min(control_n, treatment_n)

    power = achieved_power(baseline_rate, abs(observed_effect), n_per_arm, alpha)
    required_n = required_sample_size_per_arm(baseline_rate, abs(observed_effect), alpha, power_threshold)

    return PowerCheckResult(
        baseline_rate=baseline_rate,
        observed_effect=observed_effect,
        n_per_arm=n_per_arm,
        alpha=alpha,
        achieved_power=power,
        required_n_for_80pct_power=required_n,
        was_adequately_powered=power >= power_threshold,
    )
