-- Staging layer: cleaned types, treatment-arm decomposition, no feature engineering yet.
-- One row per customer, same grain as raw.

CREATE SCHEMA IF NOT EXISTS staging;

CREATE OR REPLACE VIEW staging.stg_email_experiment AS
SELECT
    row_id,
    recency,
    history_segment,
    history,
    (mens = 1)      AS purchased_mens_history,
    (womens = 1)    AS purchased_womens_history,
    zip_code,
    (newbie = 1)    AS is_newbie,
    channel,

    -- treatment arm, explicit and unambiguous
    segment AS treatment_group,
    (segment <> 'No E-Mail')      AS is_treated,
    (segment = 'Mens E-Mail')     AS is_mens_email,
    (segment = 'Womens E-Mail')   AS is_womens_email,

    -- outcomes
    (visit = 1)      AS visited,
    (conversion = 1) AS converted,
    spend

FROM raw.email_experiment;

COMMENT ON VIEW staging.stg_email_experiment IS
    'Cleaned Hillstrom RCT data: booleans instead of 0/1 flags, explicit treatment-arm decomposition.';
