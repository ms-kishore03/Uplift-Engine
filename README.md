<div align="center">

# Uplift Engine

**Causal targeting for email marketing — who should receive the email to maximize incremental profit, not raw conversion.**

Built on a real 64,000-customer randomized controlled trial. Not a simulation, not Titanic, not a Kaggle leaderboard dataset.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![MLflow](https://img.shields.io/badge/MLflow-Model%20Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Tests](https://img.shields.io/badge/tests-37%20passing-2ea44f)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![Uplift Engine dashboard](docs/images/dashboard_screenshot.png)

</div>

---

## Table of contents

- [The business problem](#the-business-problem)
- [The data](#the-data)
- [Why a conversion classifier gets this wrong](#why-a-conversion-classifier-gets-this-wrong)
- [Method: four uplift meta-learners](#method-four-uplift-meta-learners)
- [Evaluation: Qini, not accuracy](#evaluation-qini-not-accuracy)
- [Experiment design](#experiment-design-power-analysis--the-peeking-pitfall)
- [Business result](#business-result-turning-cate-into-dollars)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Codebase structure](#codebase-structure)
- [Quick start](#quick-start)
- [Limitations and next steps](#limitations-and-next-steps)
- [Resume bullets this project supports](#resume-bullets-this-project-supports)
- [License](#license)

---

## The business problem

A retailer runs email campaigns. Every send costs money and carries unsubscribe risk. Not every
customer who converts after receiving an email converted *because of* it:

| Segment | Converts without email? | Converts with email? | Effect of email |
|---|---|---|---|
| Persuadables | No | Yes | **Positive — the only group worth targeting** |
| Sure things | Yes | Yes | Zero (wasted send) |
| Lost causes | No | No | Zero (wasted send) |
| Sleeping dogs | Yes | No | **Negative — actively harmful to send** |

The question that matters is **who to target to maximize incremental profit**, not who is most
likely to convert. That reframes a tutorial-tier classification problem into a causal targeting
problem — the same structure used in real retention, pricing, and marketing-spend decisions.

## The data

[Kevin Hillstrom's MineThatData E-Mail Analytics dataset](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv) —
a genuine three-arm RCT, ~64,000 customers randomly assigned to no email / men's email / women's
email, with visit/conversion/spend tracked for two weeks after. Because assignment is randomized,
the treated-vs-control outcome gap is causally interpretable, not just correlational — which means
an uplift model here can be validated against real incremental effects, not a simulation.

- 21,306 control / 21,307 mens-email / 21,387 womens-email
- **Randomization balance check passed**: none of recency, historical spend, zip code, channel,
  newbie flag, or prior category purchases show a significant association with treatment arm
  (all p > 0.45, one-way ANOVA / chi-square — see `notebooks/01_eda_and_balance_check.ipynb`)
- Raw treatment effect: **1.068% (treated) vs. 0.573% (control)**, absolute lift +0.495pp,
  95% CI [0.355%, 0.636%], p < 0.000001

## Why a conversion classifier gets this wrong

`notebooks/02_baseline_conversion_model.ipynb` builds a standard gradient-boosted "predict
conversion" classifier — deliberately, to show why it's the wrong tool. Ranking the held-out test
set by the baseline's predicted probability and looking at its top decile:

| | Population | Baseline's top decile |
|---|---|---|
| Treated-vs-control conversion gap | **+0.514pp** | **−0.058pp** |

The baseline's top decile isn't just unhelpful — its incremental gap is *negative*. It's finding
sure things (both arms convert at ~1.5% in that slice), not persuadables. A model that has never
seen the treatment indicator cannot separate "would have converted anyway" from "converts because
of the email," because it never observes the counterfactual.

<img src="docs/images/baseline_top_decile_misranking.png" alt="Baseline top-decile misranking" width="520">

## Method: four uplift meta-learners

`notebooks/03_uplift_modeling_comparison.ipynb` fits four approaches on the same train split
(binary treatment: any email vs. none), each producing a per-customer Conditional Average
Treatment Effect (CATE) — the actual deliverable, not a population-average number:

| Learner | Idea | Known weakness |
|---|---|---|
| **S-Learner** | Single model, treatment as a feature | Under-uses the treatment feature; weakest by construction |
| **T-Learner** | Two independent models, one per arm | Degrades when arm sizes / event counts are small |
| **X-Learner** ([Künzel et al. 2019](https://arxiv.org/abs/1706.03461)) | Propensity-weighted combination of imputed effects | Best-suited for arm-size imbalance |
| **Causal Forest** (`econml`'s `CausalForestDML`) | Honest-split GRF, double-ML residualization | Higher variance per leaf at small sample |

All four implement a shared `fit(X, treatment, outcome)` / `predict_cate(X)` interface
(`src/models/uplift/base.py`).

## Evaluation: Qini, not accuracy

You cannot evaluate an uplift model with accuracy/F1/AUC — there's no ground-truth individual
treatment effect to check a prediction against (a customer is observed treated *or* control, never
both). `notebooks/04_uplift_evaluation_qini.ipynb` uses the Qini curve, Qini coefficient, AUUC, and
uplift-at-k instead (`src/evaluation/qini.py`), sorting customers by predicted uplift and comparing
the treated-vs-control outcome gap against random targeting.

<img src="docs/images/qini_curves.png" alt="Qini curves" width="520">

**On this held-out set (19,200 customers, 189 converters — a genuinely rare outcome), point-estimate
Qini is noisy.** Rather than pick the highest number, every model's Qini coefficient was bootstrapped
(300 resamples) and the winner selected by the best worst-case (highest 2.5th-percentile), which is
the more defensible call at this event rate:

<img src="docs/images/qini_bootstrap_stability.png" alt="Qini bootstrap stability" width="520">

| model | point estimate | bootstrap mean | 95% CI |
|---|---|---|---|
| **s_learner (winner)** | 3.94 | 4.32 | [−7.79, 16.15] |
| causal_forest | 1.28 | 1.34 | [−8.94, 11.52] |
| x_learner | 0.25 | −0.09 | [−8.16, 10.09] |
| t_learner | −3.94 | −3.51 | [−12.91, 7.41] |

Every interval crosses zero — an honest reflection of how little signal a ~1% conversion rate
leaves in 19K held-out customers, not a result to paper over. T-learner's instability matches its
known failure mode: two fully independent models each trained on a few hundred rare-outcome rows.

## Experiment design: power analysis + the peeking pitfall

`src/experiment_design/power_analysis.py` implements the two-proportion sample-size formula from
scratch (cross-checked against `statsmodels` in `tests/test_power_analysis.py`, within 1%). Applied
to the Hillstrom data itself: the original experiment was **overpowered** for the effect it found
(99.99% achieved power against a requirement of 80% — it used ~4x the necessary sample). Applied
forward: confirming the winning model's targeting beats random targeting in a follow-up experiment
would need **18,860 customers per arm**, given the +0.32pp effect measured on the held-out top-20%
slice. Full pre-registration doc: [`docs/ab_test_pre_registration.md`](docs/ab_test_pre_registration.md).

`src/experiment_design/sequential_testing.py` also quantifies the classic "peeking" mistake: naively
checking p<0.05 at 10 points during an experiment inflates the true false-positive rate to **19.7%**
(20,000-simulation Monte Carlo), vs. the O'Brien-Fleming alpha-spending boundary that keeps it at
the intended 5%.

## Business result: turning CATE into dollars

`notebooks/05_profit_simulation.ipynb` converts rankings into simulated profit
(`src/evaluation/profit_curve.py`), using explicit cost/margin assumptions
([`docs/problem_brief.md`](docs/problem_brief.md)): **$0.08/email**, **40% margin on observed spend**.

<img src="docs/images/profit_curve.png" alt="Profit curve" width="560">

| strategy | optimal % targeted | profit uplift vs. blanket send |
|---|---|---|
| Baseline conversion model | 27% | **+$231.06 (+25.1%)** |
| Random targeting | 72% | +$209.89 (+22.8%) |
| Uplift model (s_learner) | 99% | +$123.03 (+13.4%) |
| Send to everyone | 100% | — |

**Honest read**: every targeted strategy beats blanket send by a wide margin — that part is robust.
The baseline model narrowly *outperforms* the uplift model in this specific run, which is not the
result the project set out to produce, and is reported as-is rather than reframed. The most likely
cause: this simulation ranks by conversion-probability CATE but evaluates against zero-inflated
`spend`, and with only 189 converters in the held-out set both rankings carry real sampling noise
(same phenomenon as the Qini bootstrap above). See [`docs/business_results.md`](docs/business_results.md)
for the full discussion and recommended next steps (larger validation set, a revenue-target uplift
model, out-of-time validation) — named explicitly rather than hidden, because that's what a
rigorous evaluation is supposed to surface.

## Architecture

```
Hillstrom CSV ──▶ PostgreSQL (raw → staging → marts, SQL feature engineering)
                        │
                        ▼
              src/data/features.py (one-hot encode, train/test split)
                        │
        ┌───────────────┼────────────────────┐
        ▼               ▼                    ▼
  baseline model   4 uplift learners   power analysis /
  (Phase 3)        (Phase 4)           sequential testing (Phase 6)
        │               │
        └───────┬───────┘
                ▼
     Qini / AUUC / bootstrap evaluation (Phase 5)
                ▼
     profit curve simulation (Phase 7)
                ▼
     MLflow Model Registry (champion alias)
                ▼
        ┌───────┴────────┐
        ▼                ▼
  FastAPI  (/score)   React dashboard
        └────────┬────────┘
           Docker Compose (one command)
```

## Technology stack

| Layer | Tools |
|---|---|
| Data storage | PostgreSQL (Docker) |
| Transformation | Raw SQL — `raw` → `staging` → `marts` views |
| Core ML | scikit-learn, XGBoost |
| Causal ML | `econml` (`CausalForestDML`) |
| Stats | `scipy.stats`, `statsmodels` |
| Experiment tracking | MLflow (tracking + model registry) |
| API | FastAPI + pydantic |
| Dashboard | React + Vite + Recharts |
| Containerization | Docker + Docker Compose |
| CI | GitHub Actions (lint, test, build) |
| Testing | pytest (37 tests) |

## Codebase structure

```
sql/                    raw → staging → marts SQL, data dictionary
src/data/               Postgres connection, feature engineering, train/test split
src/models/              baseline classifier, 4 uplift learners, shared interface
src/evaluation/          Qini/AUUC/bootstrap, profit curve
src/experiment_design/   power analysis, sequential testing
src/serving/             FastAPI app, pydantic schemas, MLflow model loader
src/train.py             model selection + registration to MLflow
notebooks/               01 EDA/balance check → 05 profit simulation (all executed, real outputs)
dashboard/                React targeting explorer + evaluation gallery
docs/                    problem brief, data dictionary, model card, business results, A/B pre-reg
tests/                   37 tests: Qini math, power analysis, uplift learners, API
```

## Quick start

**Fastest path — one command, Docker only:**

```bash
git clone <this-repo-url> uplift-engine && cd uplift-engine
cp .env.example .env
docker compose up -d
```

The API container downloads the dataset, builds the SQL schema, trains and registers the
production model, and starts serving — all on first boot (`scripts/api_entrypoint.py`). First boot
takes a few minutes (model training); subsequent starts are instant.

| Service | URL |
|---|---|
| API docs (Swagger) | http://localhost:8000/docs |
| Dashboard | http://localhost:5173 |
| Health check | http://localhost:8000/health |

**Local development (notebooks, retraining, no Docker for the app layer):**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d postgres
python -c "from src.data.load import build_schema; build_schema()"
python -m src.train

uvicorn src.serving.api:app --reload          # terminal 1
cd dashboard && npm install && npm run dev    # terminal 2

pytest tests/ -v                              # 37 tests
ruff check src/ tests/                        # lint
```

**Cloud deployment**: `render.yaml` and `fly.toml` / `fly.dashboard.toml` are prepared and mirror
the local Docker topology — see comments in each file for the exact deploy commands.

## Limitations and next steps

Named explicitly, not hidden — this is what separates a rigorous evaluation from a triumphant one:

- **Single historical experiment.** No long-term retention effect is measured (outcomes are a
  2-week window); no interference/network effects between customers are modeled.
- **Rare outcome, modest held-out set.** ~1% conversion rate and 19,200 held-out customers means
  both the Qini bootstrap and the profit simulation carry real sampling noise — every model's Qini
  95% CI crosses zero, and the baseline model edges out the uplift model in this specific
  profit-simulation run (see `docs/business_results.md`).
- **Conversion-CATE vs. revenue-CATE mismatch.** The uplift models rank by predicted conversion
  probability; the profit simulation evaluates against zero-inflated spend. A model trained to
  predict incremental *revenue* directly would be a more consistent next step.
- **Binary treatment collapse.** Mens vs. womens email are collapsed into "any email" for the core
  models; a multi-treatment-arm uplift model is a natural extension.
- **No live cloud deployment.** `render.yaml` / `fly.toml` are prepared and match the local Docker
  topology, but were not deployed in this session (no cloud credentials in scope) — provisioning is
  the next step for a public demo link.

## Resume bullets this project supports

- Built a causal uplift-modeling engine (S-/T-/X-learner, causal forest via `econml`) on a
  64K-customer randomized email experiment, with a bootstrapped Qini evaluation framework to select
  models where standard classification metrics don't apply.
- Built a SQL-based feature pipeline (PostgreSQL, raw → staging → marts) and deployed the winning
  model behind a FastAPI service with MLflow model registry versioning, containerized with Docker
  Compose and served via a live React targeting dashboard.
- Implemented a from-scratch statistical power-analysis module (validated against `statsmodels` to
  within 1%) and a pre-registered follow-up A/B test design, including a Monte Carlo demonstration
  that naive interim peeking inflates false-positive rate from 5% to 19.7%.
- Ran a profit simulation translating model rankings into a dollar figure against explicit cost/
  margin assumptions, and reported an honest result — including where the simpler baseline model
  outperformed the causal model on this specific held-out run — rather than the cleaner story.

## License

[MIT](LICENSE) — free to use, modify, and build on.

---

<div align="center">

Built on the Hillstrom MineThatData E-Mail Analytics RCT (~64,000 customers).

</div>
