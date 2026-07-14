"""API tests use a stub model (no MLflow registry / Postgres dependency), so they run in CI
without a trained model or a database. End-to-end serving against the real registered model is
verified manually (see README's "Run it yourself" section) and by src/train.py's own smoke path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.models.uplift.pyfunc_wrapper import UpliftPyfuncModel


class _StubUpliftModel:
    """Deterministic stand-in for a real UpliftModel: returns a fixed CATE plus a small nudge
    based on recency, so /score's response actually varies with input in tests."""

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        return (0.01 - X["recency"].to_numpy() * 0.001).astype(float)

    def predict_cate_interval(self, X: pd.DataFrame):
        cate = self.predict_cate(X)
        return cate - 0.005, cate + 0.005


@pytest.fixture
def client(monkeypatch):
    from src.data.features import build_design_matrix

    # Build training-time feature columns + quartile bounds from a small synthetic frame, so the
    # stub model's wiring exactly matches what a real trained model would carry.
    synthetic = pd.DataFrame(
        {
            "recency": [1, 5, 10],
            "history": [10.0, 200.0, 500.0],
            "history_quartile": [1, 2, 4],
            "purchased_mens_history": [True, False, True],
            "purchased_womens_history": [False, True, True],
            "is_newbie": [False, False, True],
            "bought_both_categories": [False, False, True],
            "is_multichannel": [False, True, False],
            "new_and_recent": [False, False, True],
            "zip_code": ["Urban", "Rural", "Surburban"],
            "channel": ["Web", "Phone", "Multichannel"],
            "recency_bucket": ["very_recent", "recent", "lapsed"],
        }
    )
    feature_columns = list(build_design_matrix(synthetic).columns)

    wrapper = UpliftPyfuncModel(
        uplift_model=_StubUpliftModel(),
        feature_columns=feature_columns,
        history_quartile_bounds=[0.0, 50.0, 150.0, 400.0, 1000.0],
        avg_conversion_value=100.0,
    )

    class _FakeLoadedPyfuncModel:
        """Mimics the single-argument .predict(X) interface mlflow.pyfunc.load_model() returns,
        which normally supplies `context` internally -- calling UpliftPyfuncModel.predict()
        directly would require passing `context` explicitly, unlike the real loaded model."""

        def predict(self, X):
            return wrapper.predict(None, X)

    fake_model = _FakeLoadedPyfuncModel()

    import src.serving.api as api_module

    monkeypatch.setattr(api_module, "load_production_model", lambda: fake_model)
    monkeypatch.setattr(api_module, "get_underlying_wrapper", lambda m: wrapper)
    monkeypatch.setattr(
        api_module,
        "get_model_metadata",
        lambda: {"model_name": "test_model", "model_version": "1", "model_learner": "stub"},
    )

    return TestClient(api_module.app)


VALID_CUSTOMER = {
    "recency": 2,
    "history": 150.0,
    "mens": True,
    "womens": False,
    "zip_code": "Urban",
    "newbie": False,
    "channel": "Web",
}


def test_health_returns_model_metadata(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "test_model"
    assert body["model_learner"] == "stub"


def test_score_returns_valid_response(client):
    res = client.post("/score", json=VALID_CUSTOMER)
    assert res.status_code == 200
    body = res.json()
    assert isinstance(body["cate"], float)
    assert body["recommendation"] in ("target", "do_not_target")
    assert body["ci_lower"] is not None and body["ci_upper"] is not None
    assert body["ci_lower"] < body["cate"] < body["ci_upper"]


def test_score_recommendation_matches_breakeven_logic(client):
    low_recency = {**VALID_CUSTOMER, "recency": 0}  # highest CATE from the stub
    high_recency = {**VALID_CUSTOMER, "recency": 11}  # lowest / negative CATE from the stub

    res_low = client.post("/score", json=low_recency).json()
    res_high = client.post("/score", json=high_recency).json()

    assert res_low["cate"] > res_high["cate"]
    assert res_low["recommendation"] == "target"
    assert res_high["recommendation"] == "do_not_target"


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("zip_code", "Mars"),
        ("channel", "Carrier Pigeon"),
        ("recency", -1),
        ("history", -50.0),
    ],
)
def test_score_rejects_invalid_input(client, field, bad_value):
    payload = {**VALID_CUSTOMER, field: bad_value}
    res = client.post("/score", json=payload)
    assert res.status_code == 422


def test_score_rejects_missing_field(client):
    payload = {k: v for k, v in VALID_CUSTOMER.items() if k != "channel"}
    res = client.post("/score", json=payload)
    assert res.status_code == 422
