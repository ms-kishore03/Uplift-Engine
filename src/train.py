"""Trains the production model and registers it to the MLflow Model Registry.

Model selection mirrors notebooks 03/04: fit all four learners on a train split, pick the winner
by highest bootstrap 2.5th-percentile Qini coefficient on the held-out split (not the raw point
estimate — see notebook 04 for why that matters at this outcome's rarity). The winning learner
class is then refit on the *full* dataset (all 64K customers) for production, wrapped with the
feature-column order and history-quartile bounds it needs for inference on brand-new customers
(see src/data/features.py::engineer_raw_customer), and registered under the `champion` alias.

Run: `python -m src.train` (with the Postgres container up and the marts view built).
"""

from __future__ import annotations

import mlflow
import mlflow.pyfunc
from mlflow import MlflowClient

from src.config import MLFLOW_MODEL_NAME, MLFLOW_TRACKING_URI, RANDOM_SEED
from src.data.features import (
    fit_history_quartile_bounds,
    load_modeling_frame,
    train_test_split_indices,
)
from src.evaluation.qini import bootstrap_qini_coefficient
from src.models.uplift import CausalForestUplift, SLearner, TLearner, XLearner
from src.models.uplift.pyfunc_wrapper import UpliftPyfuncModel

LEARNER_REGISTRY = {
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "causal_forest": lambda: CausalForestUplift(n_estimators=500, min_samples_leaf=50),
}


def select_winner(X, treatment, outcome, raw) -> str:
    train_idx, test_idx = train_test_split_indices(raw, test_size=0.30, seed=RANDOM_SEED)
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    t_train, t_test = treatment.loc[train_idx], treatment.loc[test_idx]
    y_train, y_test = outcome.loc[train_idx], outcome.loc[test_idx]

    boot_ci_low = {}
    for name, ctor in LEARNER_REGISTRY.items():
        model = ctor()
        model.fit(X_train, t_train, y_train)
        cate = model.predict_cate(X_test)
        boot = bootstrap_qini_coefficient(y_test.values, t_test.values, cate, n_bootstrap=300, seed=42)
        boot_ci_low[name] = boot["ci_low"]
        print(f"  {name}: bootstrap ci_low={boot['ci_low']:.3f}")

    winner = max(boot_ci_low, key=boot_ci_low.get)
    return winner


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("uplift-engine")

    print("Loading data and selecting winning learner (train/test split, bootstrap Qini)...")
    frame = load_modeling_frame()
    X, treatment, outcome, raw = frame["X"], frame["treatment"], frame["outcome"], frame["raw"]

    winner_name = select_winner(X, treatment, outcome, raw)
    print(f"Winner: {winner_name}")

    print("Refitting winner on the full dataset for production...")
    winner_model = LEARNER_REGISTRY[winner_name]()
    winner_model.fit(X, treatment, outcome)

    history_quartile_bounds = fit_history_quartile_bounds(raw["history"])
    converters = raw[raw["converted"]]
    avg_conversion_value = float(converters["spend"].mean()) if len(converters) else 0.0

    pyfunc_model = UpliftPyfuncModel(
        uplift_model=winner_model,
        feature_columns=list(X.columns),
        history_quartile_bounds=history_quartile_bounds,
        avg_conversion_value=avg_conversion_value,
    )

    with mlflow.start_run(run_name=f"production_{winner_name}") as run:
        mlflow.log_param("learner", winner_name)
        mlflow.log_param("training_rows", len(X))
        mlflow.log_param("avg_conversion_value", avg_conversion_value)
        mlflow.pyfunc.log_model(
            name="model",
            python_model=pyfunc_model,
            input_example=X.head(3),
            registered_model_name=MLFLOW_MODEL_NAME,
        )
        run_id = run.info.run_id

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
    latest_version = max(int(v.version) for v in versions if v.run_id == run_id)
    client.set_registered_model_alias(MLFLOW_MODEL_NAME, "champion", latest_version)

    print(f"Registered {MLFLOW_MODEL_NAME} v{latest_version} with alias 'champion' (run {run_id})")
    return latest_version


if __name__ == "__main__":
    main()
