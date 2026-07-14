"""FastAPI inference service — Phase 8.

POST /score: takes raw customer features, returns the production uplift model's predicted CATE,
a target/do-not-target recommendation (against the EMAIL_SEND_COST / CONVERSION_MARGIN_RATE
breakeven point — see docs/problem_brief.md), and a confidence interval where the underlying model
supports one (causal_forest only; other learners return null bounds, see
src/models/uplift/base.py::predict_cate_interval).

The model is always loaded from the MLflow Model Registry's `champion` alias
(src/serving/model_loader.py) — never a hardcoded file path.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import CONVERSION_MARGIN_RATE, EMAIL_SEND_COST
from src.data.features import build_inference_row
from src.serving.model_loader import get_model_metadata, get_underlying_wrapper, load_production_model
from src.serving.schemas import CustomerFeatures, HealthResponse, ScoreResponse

logger = logging.getLogger("uplift_engine.api")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    try:
        load_production_model()
        get_model_metadata()
        logger.info("Production model loaded at startup.")
    except Exception:
        logger.exception(
            "Could not load production model at startup — /score will retry lazily. "
            "Run `python -m src.train` if no model has been registered yet."
        )
    yield


app = FastAPI(
    title="Uplift Engine API",
    description="Causal uplift scoring for email-marketing targeting decisions.",
    version="0.1.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local/demo deployment; tighten to the dashboard's origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        metadata = get_model_metadata()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not available: {exc}") from exc
    return HealthResponse(status="ok", **metadata)


@app.post("/score", response_model=ScoreResponse)
def score(customer: CustomerFeatures):
    try:
        model = load_production_model()
        wrapper = get_underlying_wrapper(model)
        metadata = get_model_metadata()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model not available — run `python -m src.train` first. ({exc})",
        ) from exc

    X = build_inference_row(customer.model_dump(), wrapper.history_quartile_bounds, wrapper.feature_columns)
    prediction = model.predict(X).iloc[0]

    avg_conversion_value = wrapper.avg_conversion_value or 0.0
    breakeven_cate = (
        EMAIL_SEND_COST / (CONVERSION_MARGIN_RATE * avg_conversion_value)
        if avg_conversion_value > 0
        else float("inf")
    )

    cate = float(prediction["cate"])
    ci_lower = float(prediction["ci_lower"]) if pd.notna(prediction["ci_lower"]) else None
    ci_upper = float(prediction["ci_upper"]) if pd.notna(prediction["ci_upper"]) else None

    return ScoreResponse(
        cate=cate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        recommendation="target" if cate >= breakeven_cate else "do_not_target",
        breakeven_cate=breakeven_cate,
        model_name=metadata["model_name"],
        model_version=str(metadata["model_version"]),
    )
