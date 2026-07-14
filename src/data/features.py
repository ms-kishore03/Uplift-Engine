"""Turns marts.fct_customer_campaign into model-ready arrays.

All feature *engineering* (buckets, quartiles, interaction terms) already happened in SQL
(sql/marts/fct_customer_campaign.sql). This module only does what SQL views can't: one-hot
encoding for sklearn/econml, and splitting into (X, treatment, outcome, spend).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    OUTCOME_COLUMN,
    RANDOM_SEED,
    SPEND_COLUMN,
    TREATMENT_COLUMN,
)
from src.data.load import get_customer_campaign_df


def build_design_matrix(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One-hot encode categoricals, return numeric feature matrix only (no treatment/outcome)."""
    if df is None:
        df = get_customer_campaign_df()

    X_numeric = df[NUMERIC_FEATURES].astype(float)
    X_categorical = pd.get_dummies(df[CATEGORICAL_FEATURES], drop_first=True)
    X = pd.concat([X_numeric, X_categorical], axis=1)
    return X


def load_modeling_frame(
    df: pd.DataFrame | None = None,
    treatment_arm: str | None = None,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Returns X, treatment (0/1), outcome (0/1 conversion), and spend, aligned by index.

    treatment_arm: None keeps all rows (any-email vs none). Pass "Mens E-Mail" or
    "Womens E-Mail" to restrict to a single-arm-vs-control comparison (avoids conflating the
    two treatment types, which is the honest way to do binary uplift on a 3-arm RCT).
    """
    if df is None:
        df = get_customer_campaign_df()

    if treatment_arm is not None:
        df = df[df["treatment_group"].isin([treatment_arm, "No E-Mail"])].reset_index(drop=True)

    X = build_design_matrix(df)
    treatment = df[TREATMENT_COLUMN].astype(int).rename("treatment")
    outcome = df[OUTCOME_COLUMN].astype(int).rename("outcome")
    spend = df[SPEND_COLUMN].astype(float).rename("spend")

    return {"X": X, "treatment": treatment, "outcome": outcome, "spend": spend, "raw": df}


def train_test_split_indices(
    raw_df: pd.DataFrame,
    test_size: float = 0.30,
    seed: int = RANDOM_SEED,
):
    """Stratified split by treatment_group, so every arm is proportionally represented in both
    train and test. Deterministic given the same input frame and seed — used by notebooks 03/04/05
    so uplift models are trained once (03) and evaluated/profit-simulated (04/05) on the exact same
    held-out set without re-deriving it by hand in every notebook."""
    return train_test_split(
        raw_df.index, test_size=test_size, random_state=seed, stratify=raw_df["treatment_group"]
    )


def fit_history_quartile_bounds(history: pd.Series) -> list[float]:
    """Quartile bin edges for `history` (historical spend), fit on the training population.
    `sql/marts/fct_customer_campaign.sql` computes this per-row with NTILE(4) over the *whole*
    table — that's not something a single new customer at inference time can reproduce on their
    own, so the bounds are fit once here and shipped alongside the model (see
    src/models/uplift/pyfunc_wrapper.py) for src/serving/api.py to apply consistently."""
    _, bounds = pd.qcut(history, 4, retbins=True, duplicates="drop")
    return [float(b) for b in bounds]


def assign_history_quartile(history_value: float, bounds: list[float]) -> int:
    """Maps a single historical-spend value to a 1-4 quartile using previously-fit bounds."""
    inner_edges = bounds[1:-1]
    quartile = int(np.digitize([history_value], inner_edges)[0]) + 1
    return min(max(quartile, 1), 4)


def compute_recency_bucket(recency: int) -> str:
    if recency <= 2:
        return "very_recent"
    elif recency <= 6:
        return "recent"
    elif recency <= 9:
        return "lapsing"
    return "lapsed"


def build_inference_row(
    customer: dict, history_quartile_bounds: list[float], feature_columns: list[str]
) -> pd.DataFrame:
    """End-to-end: raw customer dict -> engineered row -> one-hot encoded -> reindexed to the
    exact training-time column set/order. MLflow's pyfunc schema enforcement validates the input
    *before* UpliftPyfuncModel.predict() ever runs, so this alignment has to happen here, at the
    API layer, not inside the model wrapper."""
    engineered = engineer_raw_customer(customer, history_quartile_bounds)
    X = build_design_matrix(engineered)
    X = X.reindex(columns=feature_columns, fill_value=0)

    # reindex's fill_value upcasts the one-hot (bool) columns it had to create to int64; restore
    # dtypes to match what the model was trained on (float for numeric, bool for one-hot dummies).
    numeric_cols = [c for c in feature_columns if c in NUMERIC_FEATURES]
    dummy_cols = [c for c in feature_columns if c not in NUMERIC_FEATURES]
    X[numeric_cols] = X[numeric_cols].astype(float)
    X[dummy_cols] = X[dummy_cols].astype(bool)
    return X


def engineer_raw_customer(customer: dict, history_quartile_bounds: list[float]) -> pd.DataFrame:
    """Python re-implementation of sql/marts/fct_customer_campaign.sql's feature engineering, for
    a single new customer at inference time (the SQL view only ever runs against the full table).
    `customer` keys match the raw Hillstrom schema: recency, history, mens, womens, zip_code,
    newbie, channel."""
    recency = customer["recency"]
    history = customer["history"]
    mens = bool(customer["mens"])
    womens = bool(customer["womens"])
    newbie = bool(customer["newbie"])
    channel = customer["channel"]

    row = {
        "recency": recency,
        "history": history,
        "history_quartile": assign_history_quartile(history, history_quartile_bounds),
        "purchased_mens_history": mens,
        "purchased_womens_history": womens,
        "is_newbie": newbie,
        "bought_both_categories": mens and womens,
        "is_multichannel": channel == "Multichannel",
        "new_and_recent": newbie and recency <= 2,
        "zip_code": customer["zip_code"],
        "channel": channel,
        "recency_bucket": compute_recency_bucket(recency),
    }
    return pd.DataFrame([row])


FEATURE_COLUMN_NAMES = FEATURE_COLUMNS  # re-exported for convenience
