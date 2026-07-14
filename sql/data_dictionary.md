# Data Dictionary

Source: Hillstrom MineThatData E-Mail Analytics Challenge, ~64,000 rows, one row per customer.
Grain across all three layers: **one row per customer**.

## `raw.email_experiment`

1:1 with the source CSV.

| Column | Type | Description |
|---|---|---|
| `row_id` | serial | Surrogate key, load order |
| `recency` | int | Months since last purchase |
| `history_segment` | text | Binned historical spend label, e.g. `"2) $100 - $200"` |
| `history` | numeric | Actual historical spend, dollars |
| `mens` | smallint | 1 if customer purchased mens merchandise historically |
| `womens` | smallint | 1 if customer purchased womens merchandise historically |
| `zip_code` | text | `Urban` / `Suburban` / `Rural` |
| `newbie` | smallint | 1 if customer is new in the last 12 months |
| `channel` | text | `Phone` / `Web` / `Multichannel` |
| `segment` | text | Treatment arm: `Mens E-Mail` / `Womens E-Mail` / `No E-Mail` |
| `visit` | smallint | 1 if customer visited the site in the 2 weeks post-campaign |
| `conversion` | smallint | 1 if customer purchased in the 2 weeks post-campaign |
| `spend` | numeric | Dollars spent in the 2 weeks post-campaign (zero-inflated — most customers spend $0) |

## `staging.stg_email_experiment`

Cleaned types (booleans instead of 0/1 flags), explicit treatment-arm decomposition. No feature
engineering.

Adds: `purchased_mens_history`, `purchased_womens_history`, `is_newbie` (booleans),
`treatment_group` (raw label), `is_treated` (any email vs. none), `is_mens_email`, `is_womens_email`,
`visited`, `converted` (booleans).

## `marts.fct_customer_campaign`

Analysis-ready fact table. This is the table `src/data/features.py` queries — no feature
engineering happens in pandas beyond what this view already computes.

| Column | Description |
|---|---|
| `recency_bucket` | `very_recent` (≤2mo) / `recent` (≤6mo) / `lapsing` (≤9mo) / `lapsed` (>9mo) |
| `history_quartile` | 1–4, `NTILE(4)` over historical spend |
| `bought_both_categories` | Interaction: purchased mens AND womens historically |
| `is_multichannel` | Interaction: channel = Multichannel |
| `new_and_recent` | Interaction: newbie AND recency ≤ 2 months |
| `treatment_group` / `is_treated` / `is_mens_email` / `is_womens_email` | Treatment assignment (randomized) |
| `visited` / `converted` / `spend` | Outcomes (2-week post-campaign window) |

**Important causal-inference note**: `is_treated`, `is_mens_email`, `is_womens_email` are the
randomized treatment assignment, not a feature to condition a baseline classifier on without
acknowledging it. Phase 3's baseline model excludes these by design; Phase 4's uplift models use
them as the treatment indicator, never as a plain predictive feature. See `docs/problem_brief.md`.
