# A/B Test Pre-Registration — Confirming Uplift-Model Targeting (Phase 6)

Generated using `src/experiment_design/power_analysis.py` and `src/experiment_design/sequential_testing.py`, against real numbers from the Hillstrom dataset (Part 1) and the held-out uplift-model evaluation (Part 2). Written in the pre-registration format a real experimentation team would file before launching a confirmatory test — hypothesis, primary metric, MDE, and sample size committed in advance, not derived after seeing results.

## Part 1 — Was the original Hillstrom experiment adequately powered?

Before trusting the model built on it, we checked whether the *original* 2008 experiment had enough
sample to reliably detect the effect it actually found.

| | Control (No E-Mail) | Treatment (any e-mail) |
|---|---|---|
| n | 21,306 | 42,694 |
| conversions | 122 | 456 |
| conversion rate | 0.573% | 1.068% |

- Observed absolute lift: **+0.495 percentage points**
- Sample size actually used (smaller arm, control): **21,306**
- Sample size that would have been *required* for 80% power to detect this effect: **5,199**
- Achieved power at the actual sample size: **>99.9%**

**Finding: the original experiment was not just adequately powered — it was substantially
overpowered for the effect size it found** (~4x the required sample). This is unusual; most
real-world experiments are underpowered. It means the Hillstrom effect estimate is unusually
trustworthy as a training signal, which partly justifies treating it as reliable ground truth for
this whole project. (Computed by `check_historical_experiment_power()`, cross-checked against
`statsmodels.stats.proportion.samplesize_proportions_2indep_onetail` in `tests/test_power_analysis.py`.)

## Part 2 — Follow-up experiment: does model-based targeting beat random targeting?

**Business question**: if we deploy the uplift model and only e-mail the top 20% of customers by
predicted uplift, does that group convert at a meaningfully higher rate than a randomly-selected
20% that also receives the e-mail? This is the test that would need to pass before the model
replaces blanket or random sending in production.

### Hypothesis

- H0: conversion rate among e-mailed customers selected by the uplift model's top-20% ranking
  equals the conversion rate among e-mailed customers selected at random.
- H1: the model-selected group converts at a higher rate.
- One-sided (we only care whether the model *beats* random, not whether it's merely different).

### Primary metric

Conversion rate (binary `converted`) within the two weeks following the campaign, measured
identically to the original Hillstrom outcome definition.

### Effect size used for power calculation

Estimated directly from the held-out evaluation set in `notebooks/04_uplift_evaluation_qini.ipynb`
/ `05_profit_simulation.ipynb` (winning model: **s_learner**, n = 19,200 held-out customers):

| | Conversion rate |
|---|---|
| All treated customers (population baseline) | 1.085% |
| Treated customers in the model's top-20%-by-predicted-uplift slice | 1.405% |
| **Minimum detectable effect (absolute)** | **+0.320 percentage points** |

### Sample size

- Baseline rate: 1.085% (random-targeting arm)
- MDE: +0.320 percentage points
- alpha = 0.05 (two-sided, conservative — even though H1 above is directional, we size for the
  stricter two-sided test), power = 0.80
- **Required sample size: 18,860 customers per arm** (37,720 total), via
  `required_sample_size_per_arm()`.

This is a large number relative to the original experiment's per-arm control size (21,306) — a
direct consequence of how small marketing-email effect sizes typically are. It should be read as a
real constraint on this project's "next steps," not a rounding error: confirming the model's edge
over random targeting in production would need a campaign roughly this size, or a longer
measurement window to accumulate more conversions per customer segment.

### Guardrail metrics

Not present in the Hillstrom dataset (which only tracks visit/conversion/spend over 2 weeks), but
would be required in a real deployment before shipping model-based targeting:
- **Unsubscribe / opt-out rate** — the "sleeping dogs" segment in `docs/problem_brief.md` means a
  targeting policy that ignores this could look profitable on conversion alone while quietly
  eroding the list.
- **Send volume vs. budget** — the model should not be allowed to recommend targeting more
  customers than the campaign budget (`EMAIL_SEND_COST`-driven) allows.
- **Spend per targeted customer** — confirm the *revenue* effect direction matches the *conversion*
  effect direction (see `notebooks/05_profit_simulation.ipynb`'s "Honest read of this result" — in
  this project's own held-out run, the two didn't fully agree, which is exactly why this guardrail
  matters in production).

### Stopping rule

Fixed horizon at the pre-registered sample size above — **no interim peeking with a naive
significance test**. See Part 3.

## Part 3 — Sequential testing: the "peeking" pitfall, quantified

If an experimenter instead checks a naive fixed-alpha=0.05 test at 10 evenly-spaced points during
the same experiment and stops as soon as any check is "significant," `src/experiment_design/sequential_testing.py::naive_repeated_testing_false_positive_rate()` shows (20,000-simulation
Monte Carlo, true null effect, 10 looks): the real false-positive rate is **19.7%**, not 5% — nearly
4x the nominal rate.

The O'Brien-Fleming alpha-spending boundary (`obrien_fleming_boundary()`) fixes this by demanding
much stronger evidence at early looks:

| Information fraction | Required \|z\| to stop (O'Brien-Fleming) | Required \|z\| (naive, fixed) |
|---|---|---|
| 10% through the experiment | 6.20 | 1.96 |
| 25% | 3.92 | 1.96 |
| 50% | 2.77 | 1.96 |
| 75% | 2.26 | 1.96 |
| 100% (planned end) | 1.96 | 1.96 |

The boundary converges to the standard fixed-sample z-critical value (1.96) exactly at the planned
end of the experiment, and is unreachable-by-noise at early looks — which is what keeps the
cumulative false-positive rate at the intended 5% however many times you check.

**Recommendation for the Part 2 confirmatory test**: if interim monitoring is needed (e.g. to catch
a badly broken deployment early), use the O'Brien-Fleming boundaries above rather than a fixed
p<0.05 check at every look.
