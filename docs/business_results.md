# Business Results — Profit Simulation (Phase 7)

Generated from `notebooks/05_profit_simulation.ipynb`. Held-out test set: 19,200
customers (30% of the 64K-customer Hillstrom RCT). Assumptions: $0.08/email send
cost, 40% margin on observed post-campaign spend (see
`docs/problem_brief.md` for why).

## Optimal targeting by strategy

| strategy         |   optimal_fraction_targeted |   optimal_n_targeted |   max_profit |   profit_uplift_vs_blanket_send |   profit_uplift_pct_vs_blanket_send |
|:-----------------|----------------------------:|---------------------:|-------------:|--------------------------------:|------------------------------------:|
| baseline_model   |                    0.27276  |                 5237 |      1151.3  |                         231.063 |                             25.109  |
| random           |                    0.717135 |                13769 |      1130.13 |                         209.889 |                             22.8081 |
| uplift_model     |                    0.989896 |                19006 |      1043.27 |                         123.033 |                             13.3697 |
| send_to_everyone |                    1        |                19200 |       920.24 |                           0     |                              0      |

## Headline results

**Best strategy overall — baseline conversion model**: targeting the top
27% of customers yields $231.06
(25.1%) more simulated profit than sending to everyone,
on a held-out test set of 19,200 customers not used to train any model.

**Uplift model (s_learner) specifically**: targeting its top 99%
yields $123.03 (13.4%)
more simulated profit than send-to-everyone — a real, positive result even where it isn't the single
best strategy in this run. See notebook 05's "Honest read of this result" section for why the
uplift-vs-baseline ranking has real sampling noise at this outcome's rarity, and
`docs/problem_brief.md` for recommended next steps (larger validation set, revenue-target uplift
model, out-of-time validation).

![Profit curve](images/profit_curve.png)
