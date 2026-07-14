"""Converts uplift scores into a dollar figure — Phase 7, the headline resume number.

Method: for a given ranking (uplift model, baseline model, or random), targeting the top-k fraction
of customers, the *incremental revenue* attributable to the email is estimated the same way the
Qini curve does — the treated-vs-control outcome gap within that slice, extrapolated to comparable
group sizes (src/evaluation/qini.py::qini_curve, using `spend` as the outcome instead of binary
conversion, since spend captures order-value variation that a flat per-conversion margin would
throw away). That incremental revenue is converted to profit via CONVERSION_MARGIN_RATE, and
weighed against EMAIL_SEND_COST for every customer actually sent to at that fraction.

profit(k) = qini_curve(spend)(k) * CONVERSION_MARGIN_RATE  -  (n * k) * EMAIL_SEND_COST

Four strategies are compared at every k: send-to-everyone, random targeting, targeting by the
Phase 3 baseline conversion model, and targeting by the winning uplift model. Assumptions
(cost/margin) are parameters, not hardcoded, so this is trivially re-run under different numbers —
see docs/problem_brief.md for why $0.08 / 40% were chosen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONVERSION_MARGIN_RATE, EMAIL_SEND_COST
from src.evaluation.qini import qini_curve


def _incremental_revenue_curve(spend, treatment, score, n_points: int = 100):
    fractions, revenue_gap, _ = qini_curve(spend, treatment, score, n_points=n_points)
    return fractions, revenue_gap


def profit_for_ranking(
    spend,
    treatment,
    score,
    send_cost: float = EMAIL_SEND_COST,
    margin_rate: float = CONVERSION_MARGIN_RATE,
    n_points: int = 100,
) -> pd.DataFrame:
    """Profit curve for a single ranking. Returns a DataFrame with columns:
    fraction_targeted, n_targeted, incremental_revenue, profit."""
    n = len(np.asarray(spend))
    fractions, revenue_gap = _incremental_revenue_curve(spend, treatment, score, n_points)
    n_targeted = np.round(fractions * n).astype(int)
    profit = revenue_gap * margin_rate - n_targeted * send_cost
    return pd.DataFrame(
        {
            "fraction_targeted": fractions,
            "n_targeted": n_targeted,
            "incremental_revenue": revenue_gap,
            "profit": profit,
        }
    )


def compare_strategies(
    spend,
    treatment,
    uplift_score,
    baseline_score,
    send_cost: float = EMAIL_SEND_COST,
    margin_rate: float = CONVERSION_MARGIN_RATE,
    random_seed: int = 42,
    n_points: int = 100,
) -> pd.DataFrame:
    """Side-by-side profit curves for: uplift-model targeting, baseline-model targeting, random
    targeting, and send-to-everyone. All four are directly comparable at every fraction targeted."""
    rng = np.random.default_rng(random_seed)
    random_score = rng.random(len(np.asarray(spend)))
    blanket_score = np.ones(len(np.asarray(spend)))  # constant score = "send to everyone" ranking

    curves = {
        "uplift_model": profit_for_ranking(spend, treatment, uplift_score, send_cost, margin_rate, n_points),
        "baseline_model": profit_for_ranking(spend, treatment, baseline_score, send_cost, margin_rate, n_points),
        "random": profit_for_ranking(spend, treatment, random_score, send_cost, margin_rate, n_points),
        "send_to_everyone": profit_for_ranking(spend, treatment, blanket_score, send_cost, margin_rate, n_points),
    }

    frames = []
    for strategy, df in curves.items():
        df = df.copy()
        df["strategy"] = strategy
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def optimal_targeting_summary(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """For each strategy, find the profit-maximizing fraction targeted, and the profit uplift vs.
    'send to everyone' at fraction=1.0. This is the single most important resume number."""
    blanket_profit = comparison_df.loc[
        (comparison_df["strategy"] == "send_to_everyone") & np.isclose(comparison_df["fraction_targeted"], 1.0),
        "profit",
    ].iloc[0]

    rows = []
    for strategy, group in comparison_df.groupby("strategy"):
        best = group.loc[group["profit"].idxmax()]
        rows.append(
            {
                "strategy": strategy,
                "optimal_fraction_targeted": best["fraction_targeted"],
                "optimal_n_targeted": int(best["n_targeted"]),
                "max_profit": best["profit"],
                "profit_uplift_vs_blanket_send": best["profit"] - blanket_profit,
                "profit_uplift_pct_vs_blanket_send": (
                    (best["profit"] - blanket_profit) / abs(blanket_profit) * 100
                    if blanket_profit != 0
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("max_profit", ascending=False).reset_index(drop=True)
