-- Marts layer: analysis-ready, one row per customer, feature engineering done in SQL
-- (not pandas) so it is reproducible/testable independent of the Python layer.

CREATE SCHEMA IF NOT EXISTS marts;

CREATE OR REPLACE VIEW marts.fct_customer_campaign AS
WITH history_quartiles AS (
    SELECT
        row_id,
        NTILE(4) OVER (ORDER BY history) AS history_quartile
    FROM staging.stg_email_experiment
)
SELECT
    s.row_id,

    -- raw numeric features
    s.recency,
    s.history,

    -- recency buckets (months since last purchase)
    CASE
        WHEN s.recency <= 2  THEN 'very_recent'
        WHEN s.recency <= 6  THEN 'recent'
        WHEN s.recency <= 9  THEN 'lapsing'
        ELSE 'lapsed'
    END AS recency_bucket,

    -- historical spend quartile (SQL window function, not pandas.qcut)
    hq.history_quartile,
    s.history_segment,

    -- categorical / boolean features
    s.purchased_mens_history,
    s.purchased_womens_history,
    s.zip_code,
    s.is_newbie,
    s.channel,

    -- interaction terms
    (s.purchased_mens_history AND s.purchased_womens_history) AS bought_both_categories,
    (s.channel = 'Multichannel')                              AS is_multichannel,
    (s.is_newbie AND s.recency <= 2)                           AS new_and_recent,

    -- treatment
    s.treatment_group,
    s.is_treated,
    s.is_mens_email,
    s.is_womens_email,

    -- outcomes
    s.visited,
    s.converted,
    s.spend

FROM staging.stg_email_experiment s
JOIN history_quartiles hq USING (row_id);

COMMENT ON VIEW marts.fct_customer_campaign IS
    'Analysis-ready customer x campaign fact table: engineered features + treatment + outcomes, one row per customer.';
