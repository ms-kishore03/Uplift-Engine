from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Raw customer attributes, matching the original Hillstrom CSV schema — not the engineered
    marts-table columns (those are derived server-side, see src/data/features.py)."""

    recency: int = Field(..., ge=0, description="Months since last purchase")
    history: float = Field(..., ge=0, description="Historical spend, dollars")
    mens: bool = Field(..., description="Purchased mens merchandise historically")
    womens: bool = Field(..., description="Purchased womens merchandise historically")
    # "Surburban" (not "Suburban") is the original Hillstrom dataset's spelling — preserved here
    # so raw values validate exactly against what the model was trained on.
    zip_code: Literal["Urban", "Surburban", "Rural"]
    newbie: bool = Field(..., description="New customer in the last 12 months")
    channel: Literal["Phone", "Web", "Multichannel"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "recency": 2,
                "history": 150.0,
                "mens": True,
                "womens": False,
                "zip_code": "Urban",
                "newbie": False,
                "channel": "Web",
            }
        }
    }


class ScoreResponse(BaseModel):
    cate: float = Field(..., description="Predicted CATE: P(convert | treated) - P(convert | control)")
    ci_lower: float | None = Field(None, description="95% CI lower bound (causal_forest model only)")
    ci_upper: float | None = Field(None, description="95% CI upper bound (causal_forest model only)")
    recommendation: Literal["target", "do_not_target"]
    breakeven_cate: float = Field(
        ..., description="Minimum CATE at which targeting is profitable, given EMAIL_SEND_COST / CONVERSION_MARGIN_RATE"
    )
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str
    model_version: str
    model_learner: str
