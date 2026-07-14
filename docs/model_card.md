# Model Card — Uplift Engine

Generated from `notebooks/04_uplift_evaluation_qini.ipynb`.

## Held-out evaluation (n=19200, 189 converters, 0.984% base rate)

### Point estimates

| model         |   qini_coefficient |    auuc |   uplift_at_10pct |   uplift_at_20pct |   uplift_at_30pct |
|:--------------|-------------------:|--------:|------------------:|------------------:|------------------:|
| s_learner     |           3.9394   | 23.3455 |           8.24961 |          10.6     |          23.5132  |
| causal_forest |           1.2799   | 20.686  |          -2.99673 |          -1.9298  |          12.2642  |
| x_learner     |           0.248197 | 19.6543 |           1.45113 |           1.08434 |           2.60123 |
| t_learner     |          -3.94403  | 15.4621 |          -6.43128 |           2.88019 |           8.76947 |

### Bootstrap stability (300 resamples of the held-out set)

| model         |   point_estimate |   bootstrap_mean |   bootstrap_std |   ci_low_2.5pct |   ci_high_97.5pct |   pct_bootstrap_draws_positive |
|:--------------|-----------------:|-----------------:|----------------:|----------------:|------------------:|-------------------------------:|
| s_learner     |         3.9394   |        4.32298   |         5.74257 |        -7.79396 |          16.1533  |                       0.796667 |
| x_learner     |         0.248197 |       -0.0899229 |         4.79354 |        -8.15951 |          10.0899  |                       0.476667 |
| causal_forest |         1.2799   |        1.34077   |         5.32145 |        -8.93637 |          11.5218  |                       0.6      |
| t_learner     |        -3.94403  |       -3.51338   |         5.48873 |       -12.9065  |           7.41263 |                       0.273333 |

## Winning model: `s_learner`

Selected by **highest bootstrap 2.5th-percentile Qini coefficient** (best defensible worst case),
not by the raw point estimate — see notebook 04 for why a point estimate alone is unreliable at
this outcome's conversion rate (well under 1.5% in every arm). `docs/problem_brief.md` explains why
Qini/AUUC/uplift@k are the only valid evaluation metrics for this problem in the first place (no
ground-truth individual treatment effect exists).

This model is what `src/train.py` retrains on the full dataset and registers to MLflow for the
FastAPI serving layer (Phase 8).
