"""FastAPI microservice for Student A: Asset Performance Analytics.

Endpoints
- GET  /               self-documenting API metadata
- GET  /health         liveness and model readiness
- POST /features       Student A's engineered features
- POST /predict        7-day Asset Performance Index forecast (tolerates peer outages)
- GET  /model-metadata target, algorithm, features, importances and evaluation metrics

All errors use the assignment's top-level ``{"error": ...}`` contract. The business logic lives in
``app.services``; this module only wires HTTP concerns (routing, validation errors, middleware).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import (
    GITHUB_URL,
    SERVICE_NAME,
    SERVICE_VERSION,
    SUPPORTED_HORIZONS,
    configure_logging,
    get_settings,
)
from app.schemas import (
    ErrorResponse,
    FeaturesResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    TokenRequest,
)
from app.services import prediction as prediction_service
from app.services.model_store import DEFAULT_TARGET_DESCRIPTION, ModelArtifactError, ModelStore, get_store
from src.data_loader import SUPPORTED_TOKENS
from src.features import STUDENT_A_MODEL_FEATURES

configure_logging()
logger = logging.getLogger("student_a_api")

ENDPOINTS = ["/", "/health", "/features", "/predict", "/model-metadata"]
StoreDep = Annotated[ModelStore, Depends(get_store)]

# Documented error responses (shown in the OpenAPI/Swagger page)
ERROR_DOCS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Unsupported token or forecast horizon"},
    422: {"model": ErrorResponse, "description": "Malformed request body"},
    503: {"model": ErrorResponse, "description": "Market data feed or model temporarily unavailable"},
}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the model at start-up so the first request is fast and /health reflects real readiness."""
    store = get_store()
    if not store.is_ready:
        logger.error("Service started WITHOUT a usable model; /predict will return 503 until it is fixed")
    yield


app = FastAPI(
    title="Student A - Asset Performance Analytics API",
    description="Microservice providing Asset Performance Index (API) forecasts 7 days into the future.",
    version=SERVICE_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=False,  # wildcard origins and credentials cannot be combined safely
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Attach a request id and processing time to every response and log one line per request."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.1f}"
    logger.info(
        "%s %s -> %s in %.1f ms [%s]", request.method, request.url.path, response.status_code, elapsed_ms, request_id
    )
    return response


# ---------------------------------------------------------------------------------------------------------------
# Error handling: every error is a JSON body with a top-level "error" key (no FastAPI "detail" nesting)
# ---------------------------------------------------------------------------------------------------------------
def _unsupported_token() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"error": "Unsupported cryptocurrency", "supported_tokens": SUPPORTED_TOKENS},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    content = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=content)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={"error": "Request validation error", "details": details},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


def _feed_unavailable(exc: Exception) -> HTTPException:
    logger.error("Market data feed unavailable: %s", exc)
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"error": "Market data feed unavailable"}
    )


# ---------------------------------------------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------------------------------------------
@app.get("/", tags=["Self-Documentation"])
def root() -> dict[str, Any]:
    """Project overview, algorithm, repository URL and the list of endpoints."""
    return {
        "project": SERVICE_NAME,
        "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
        "algorithm": "XGBoost Regressor",
        "version": SERVICE_VERSION,
        "student": "Student A",
        "role": "Asset Performance Analytics",
        "github": GITHUB_URL,
        "supported_tokens": SUPPORTED_TOKENS,
        "supported_forecast_horizons": list(SUPPORTED_HORIZONS),
        "endpoints": ENDPOINTS,
        "peer_apis_configured": {feature: bool(url) for feature, url in get_settings().peer_urls.items()},
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"], responses={503: {"model": HealthResponse}})
def health_check(store: StoreDep) -> JSONResponse:
    """Liveness and readiness: 200 when the model is loaded, 503 ("degraded") otherwise."""
    ready = store.is_ready
    body = HealthResponse(
        status="healthy" if ready else "degraded",
        model_loaded=ready,
        timestamp=datetime.now(UTC).isoformat(),
        version=SERVICE_VERSION,
    )
    return JSONResponse(status_code=200 if ready else 503, content=body.model_dump())


@app.post("/features", response_model=FeaturesResponse, tags=["Feature Engineering"], responses=ERROR_DOCS)
def get_features(req: TokenRequest) -> FeaturesResponse:
    """Return the engineered features owned by Student A for the latest closed daily candle."""
    if req.token not in SUPPORTED_TOKENS:
        raise _unsupported_token()
    try:
        return prediction_service.owned_features(req.token)
    except (ConnectionError, ValueError) as exc:
        raise _feed_unavailable(exc) from exc


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"], responses=ERROR_DOCS)
def predict(req: PredictionRequest, store: StoreDep) -> PredictionResponse:
    """Forecast the 7-day Asset Performance Index.

    Peer features (TrendStrength, Volatility20, RelativeVolume) are requested from Students B, C and D
    concurrently; any that cannot be obtained are computed locally, and XGBoost tolerates remaining gaps.
    """
    if req.token not in SUPPORTED_TOKENS:
        raise _unsupported_token()
    if req.forecast_horizon not in SUPPORTED_HORIZONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": f"forecast_horizon must be 7. Received {req.forecast_horizon}.",
                "supported_forecast_horizons": list(SUPPORTED_HORIZONS),
            },
        )
    try:
        return prediction_service.predict(req.token, store)
    except ModelArtifactError as exc:
        logger.error("Model unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"error": "Model unavailable"}
        ) from exc
    except (ConnectionError, ValueError) as exc:
        raise _feed_unavailable(exc) from exc


@app.get("/model-metadata", tags=["Model Governance"])
def model_metadata(store: StoreDep) -> dict[str, Any]:
    """Target description, algorithm, horizon, features, feature importance and evaluation metrics."""
    meta = store.metadata()
    description = meta.get("target_description") or meta.get("description") or DEFAULT_TARGET_DESCRIPTION
    return {
        "target": meta.get("target", "Asset Performance Index"),
        "description": description,
        "target_description": description,
        "target_type": meta.get("target_type", "Regression"),
        "algorithm": meta.get("algorithm", "XGBoost Regressor"),
        "forecast_horizon": meta.get("forecast_horizon", 7),
        "features": meta.get("features", STUDENT_A_MODEL_FEATURES),
        "feature_importance": meta.get("feature_importance", {}),
        "evaluation_metrics": meta.get("evaluation_metrics", {}),
    }
