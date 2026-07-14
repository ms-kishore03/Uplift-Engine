"""Qini curve, Qini coefficient, AUUC, and uplift-at-k.

Why not accuracy / F1 / AUC: those metrics need a ground-truth label per prediction. There is no
ground-truth *individual* treatment effect to check an uplift score against — a single customer is
observed either treated or control, never both (the fundamental problem of causal inference). What
we *can* observe, in aggregate, is the gap between treated and control outcomes within a group. The
Qini curve exploits exactly that: sort customers by predicted uplift, walk down the ranked list, and
at each cutoff compare the (population-size-adjusted) outcome gap between the treated and control
customers seen so far. A model with real ranking signal front-loads the persuadables, so the curve
rises well above the diagonal (= random targeting); a model with no signal sits on the diagonal.

Reference: Radcliffe (2007), "Using control groups to target on predicted lift"; Devriendt et al.
(2018) survey of uplift evaluation metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sort_by_score_desc(y: np.ndarray, t: np.ndarray, score: np.ndarray):
    order = np.argsort(-score, kind="mergesort")
    return y[order], t[order]


def qini_curve(y_true, treatment, uplift_score, n_points: int = 100):
    """Returns (fractions, qini_values, random_line_values).

    fractions: population fraction targeted, from 0 to 1, length n_points+1.
    qini_values[i]: g(k) = Y_t(k) - Y_c(k) * (N_t(k) / N_c(k)), the incremental number of
        conversions among the top-k targeted customers, rescaled so treated/control group sizes
        within the slice are comparable. This is *not* normalized to [0,1] — it's in units of
        "incremental conversions," which is what Phase 6/7 need.
    random_line_values: the values a model with zero ranking skill would produce (straight line
        from 0 to the overall ATE-implied total at k=1).
    """
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    score = np.asarray(uplift_score, dtype=float)
    n = len(y)

    y_sorted, t_sorted = _sort_by_score_desc(y, t, score)

    cum_y_t = np.cumsum(np.where(t_sorted == 1, y_sorted, 0.0))
    cum_y_c = np.cumsum(np.where(t_sorted == 0, y_sorted, 0.0))
    cum_n_t = np.cumsum(t_sorted == 1)
    cum_n_c = np.cumsum(t_sorted == 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cum_n_c > 0, cum_n_t / np.maximum(cum_n_c, 1), 0.0)
    qini_full = cum_y_t - cum_y_c * ratio

    # sample n_points evenly across the ranked population (plus the origin)
    idx = np.linspace(0, n - 1, n_points).astype(int)
    fractions = np.concatenate([[0.0], (idx + 1) / n])
    qini_values = np.concatenate([[0.0], qini_full[idx]])

    total_effect = qini_full[-1]
    random_line_values = fractions * total_effect

    return fractions, qini_values, random_line_values


def qini_coefficient(y_true, treatment, uplift_score) -> float:
    """Area between the Qini curve and the random-targeting diagonal, via the trapezoid rule.
    Positive and large = the model successfully front-loads persuadables. Zero = no better than
    random. Negative = actively anti-ranks (extremely rare, would mean features are miscoded)."""
    fractions, qini_values, random_line_values = qini_curve(y_true, treatment, uplift_score)
    area_model = np.trapezoid(qini_values, fractions)
    area_random = np.trapezoid(random_line_values, fractions)
    return float(area_model - area_random)


def auuc_score(y_true, treatment, uplift_score) -> float:
    """Area Under the Uplift Curve: raw area under the Qini curve (not diagonal-adjusted).
    Use qini_coefficient for model comparison; use this if you want the absolute area."""
    fractions, qini_values, _ = qini_curve(y_true, treatment, uplift_score)
    return float(np.trapezoid(qini_values, fractions))


def uplift_at_k(y_true, treatment, uplift_score, k: float = 0.2) -> float:
    """Expected incremental conversions if you target the top-k fraction of customers ranked by
    predicted uplift. This is the number that converts directly into a business metric in Phase 7:
    'targeting the top 20% yields ~N incremental conversions vs. sending to nobody in that slice.'
    """
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    score = np.asarray(uplift_score, dtype=float)
    n = len(y)
    n_k = max(int(round(n * k)), 1)

    order = np.argsort(-score, kind="mergesort")[:n_k]
    y_k, t_k = y[order], t[order]

    n_t = (t_k == 1).sum()
    n_c = (t_k == 0).sum()
    y_t = y_k[t_k == 1].sum()
    y_c = y_k[t_k == 0].sum()

    if n_c == 0:
        return float("nan")
    return float(y_t - y_c * (n_t / n_c))


def bootstrap_qini_coefficient(
    y_true, treatment, uplift_score, n_bootstrap: int = 300, seed: int = 42
) -> dict:
    """Bootstrap the Qini coefficient by resampling the test set with replacement. A single point
    estimate of Qini can be noisy when the outcome is rare (as here: ~0.5-1% conversion) and the
    treatment effect is small — two models can have very different point-estimate Qini purely from
    sampling variance in which few converters happened to land where in the ranking. This gives a
    mean, std, and 95% interval so model selection can account for that instead of chasing noise.
    """
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=float)
    score = np.asarray(uplift_score, dtype=float)
    n = len(y)

    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        samples[i] = qini_coefficient(y[idx], t[idx], score[idx])

    return {
        "mean": float(samples.mean()),
        "std": float(samples.std()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "samples": samples,
    }


def qini_table(models: dict, y_true, treatment) -> pd.DataFrame:
    """Convenience: given {model_name: uplift_score_array}, tabulate qini coefficient, AUUC, and
    uplift@10%/20%/30% for every model side by side. Used by notebooks/03 and 04."""
    rows = []
    for model_name, scores in models.items():
        rows.append(
            {
                "model": model_name,
                "qini_coefficient": qini_coefficient(y_true, treatment, scores),
                "auuc": auuc_score(y_true, treatment, scores),
                "uplift_at_10pct": uplift_at_k(y_true, treatment, scores, 0.10),
                "uplift_at_20pct": uplift_at_k(y_true, treatment, scores, 0.20),
                "uplift_at_30pct": uplift_at_k(y_true, treatment, scores, 0.30),
            }
        )
    return pd.DataFrame(rows).sort_values("qini_coefficient", ascending=False).reset_index(drop=True)
