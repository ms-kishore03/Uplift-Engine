"""Sequential testing / alpha-spending — guards against the "peeking" mistake.

If you check a fixed-alpha=0.05 significance test every day of a running experiment and stop as
soon as p < 0.05, your true false-positive rate is far higher than 5% (it can exceed 30% with
enough looks) — you're implicitly running many correlated tests and taking the best one. The fix is
an alpha-spending function: allocate the total error budget (alpha) across looks so that the
*cumulative* false-positive probability across all looks stays at alpha, no matter how many times
you peek.

This implements the O'Brien-Fleming spending function (Lan & DeMets 1983 formulation), which is
conservative early (very hard to stop early on noise) and spends most of its alpha budget near the
planned end of the experiment — a common industry default because it rarely gives up a
would-have-been-significant final result to an early false alarm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def obrien_fleming_alpha_spent(information_fraction: float, alpha: float = 0.05) -> float:
    """Cumulative alpha spent by information fraction t in (0, 1]. t = fraction of the planned
    total sample size collected so far (e.g. 0.5 = halfway through the experiment)."""
    if not 0 < information_fraction <= 1:
        raise ValueError("information_fraction must be in (0, 1]")
    z_alpha_half = norm.ppf(1 - alpha / 2)
    return float(2 - 2 * norm.cdf(z_alpha_half / np.sqrt(information_fraction)))


def obrien_fleming_boundary(information_fraction: float, alpha: float = 0.05) -> float:
    """Critical |z| value the cumulative test statistic must exceed at this look to be called
    significant, given the O'Brien-Fleming spending function. Early looks need very large z;
    the boundary relaxes toward the fixed-sample z_(alpha/2) as information_fraction -> 1."""
    alpha_spent = obrien_fleming_alpha_spent(information_fraction, alpha)
    return float(norm.ppf(1 - alpha_spent / 2))


@dataclass
class SequentialLookResult:
    look_number: int
    information_fraction: float
    z_statistic: float
    boundary: float
    significant: bool


def evaluate_sequential_looks(
    z_statistics: list[float],
    information_fractions: list[float],
    alpha: float = 0.05,
) -> list[SequentialLookResult]:
    """Given a series of interim two-proportion z-statistics (recomputed from cumulative data at
    each look) and the information fraction at each look, returns per-look significance decisions
    under O'Brien-Fleming spending. Once any look is significant, later looks should not occur in
    a real experiment (stop the test) — this function evaluates all looks for illustration."""
    if len(z_statistics) != len(information_fractions):
        raise ValueError("z_statistics and information_fractions must be the same length")

    results = []
    for i, (z, t) in enumerate(zip(z_statistics, information_fractions), start=1):
        boundary = obrien_fleming_boundary(t, alpha)
        results.append(
            SequentialLookResult(
                look_number=i,
                information_fraction=t,
                z_statistic=z,
                boundary=boundary,
                significant=abs(z) >= boundary,
            )
        )
    return results


def naive_repeated_testing_false_positive_rate(n_looks: int, alpha: float = 0.05, n_sims: int = 20000, seed: int = 42) -> float:
    """Monte Carlo: simulate a true-null A/B test (no real effect), peek at n_looks evenly-spaced
    checkpoints with a naive fixed alpha=0.05 z-test at each, and measure how often *any* look
    falsely triggers 'significant.' Demonstrates the pitfall this module's spending function fixes.
    """
    rng = np.random.default_rng(seed)
    z_alpha = norm.ppf(1 - alpha / 2)
    false_positives = 0
    for _ in range(n_sims):
        # simulate a cumulative random walk of z-statistics under the null across looks
        increments = rng.normal(0, 1, n_looks)
        cumulative_z = np.cumsum(increments) / np.sqrt(np.arange(1, n_looks + 1))
        if np.any(np.abs(cumulative_z) >= z_alpha):
            false_positives += 1
    return false_positives / n_sims
