"""Pydantic request and response schemas (the public API contract)."""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class TokenRequest(BaseModel):
    """Body of ``POST /features``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    token: str = Field(..., min_length=1, description="Cryptocurrency symbol (e.g. BTC, ETH, SOL)", examples=["BTC"])

    @field_validator("token")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


class PredictionRequest(TokenRequest):
    """Body of ``POST /predict``. ``horizon`` is accepted as an alias of ``forecast_horizon``."""

    forecast_horizon: int = Field(
        7,
        validation_alias=AliasChoices("forecast_horizon", "horizon"),
        description="Forecast horizon in days (only 7 is supported)",
        examples=[7],
    )


class PredictionResponse(BaseModel):
    """Successful ``POST /predict`` response."""

    prediction: float = Field(..., description="Predicted Asset Performance Index (0 - 100)")
    forecast_horizon: int = Field(7, description="Forecast horizon in days")
    prediction_date: str = Field(..., description="Date of the latest closed candle used for the forecast (YYYY-MM-DD)")
    model_used: str = "XGBoost Regressor"
    token: str
    data_as_of: str | None = Field(default=None, description="Same as prediction_date, named explicitly (YYYY-MM-DD)")
    forecast_target_date: str | None = Field(
        default=None, description="Date the forecast refers to (data date + 7 days)"
    )
    feature_sources: dict[str, str] | None = Field(
        default=None,
        description="Provenance of each model input: owned, peer API, or resilient local fallback",
    )


class FeaturesResponse(BaseModel):
    """Successful ``POST /features`` response."""

    token: str
    date: str
    features: dict[str, float | None]
    owner: str = "Student A"


class HealthResponse(BaseModel):
    """``GET /health`` response."""

    status: str
    model_loaded: bool
    timestamp: str
    version: str


class ErrorResponse(BaseModel):
    """Top-level error body required by the assignment contract."""

    error: str
    supported_tokens: list[str] | None = None
    supported_forecast_horizons: list[int] | None = None
    details: list[dict] | None = None
