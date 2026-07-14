-- Raw layer: 1:1 with the Hillstrom CSV, minimal typing, no business logic.
-- Loaded by src/data/load.py (pandas -> to_sql), which uses this DDL as source of truth.

CREATE SCHEMA IF NOT EXISTS raw;

DROP TABLE IF EXISTS raw.email_experiment;

CREATE TABLE raw.email_experiment (
    row_id            SERIAL PRIMARY KEY,
    recency           INTEGER NOT NULL,        -- months since last purchase
    history_segment   TEXT NOT NULL,            -- binned historical spend, e.g. "2) $100 - $200"
    history           NUMERIC(10, 2) NOT NULL,  -- actual historical spend, dollars
    mens              SMALLINT NOT NULL,        -- 1 = purchased mens merchandise historically
    womens            SMALLINT NOT NULL,        -- 1 = purchased womens merchandise historically
    zip_code          TEXT NOT NULL,            -- Urban / Suburban / Rural
    newbie            SMALLINT NOT NULL,        -- 1 = new customer in last 12 months
    channel           TEXT NOT NULL,            -- Phone / Web / Multichannel
    segment           TEXT NOT NULL,            -- treatment arm: "Mens E-Mail" / "Womens E-Mail" / "No E-Mail"
    visit             SMALLINT NOT NULL,        -- outcome: visited site in 2 weeks post-campaign
    conversion        SMALLINT NOT NULL,        -- outcome: purchased in 2 weeks post-campaign
    spend             NUMERIC(10, 2) NOT NULL   -- outcome: dollars spent in 2 weeks post-campaign
);

COMMENT ON TABLE raw.email_experiment IS
    'Hillstrom MineThatData E-Mail Analytics RCT, ~64K rows, loaded verbatim from CSV.';
