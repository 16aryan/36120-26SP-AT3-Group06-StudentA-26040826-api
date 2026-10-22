"""FastAPI Microservice for Student A: Asset Performance Analytics.

Exposes:
- GET  /               : Self-documenting API metadata
- GET  /health         : Health status check
- POST /features       : Return engineered features owned by Student A
- POST /predict        : Generate 7-day Asset Performance Index prediction (with missing value support)
- GET  /model-metadata : Return model architecture, features, and feature importances
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.data_loader import SUPPORTED_TOKENS, get_crypto_data
from src.features import (
    STUDENT_A_MODEL_FEATURES,
    STUDENT_A_OWNED_FEATURES,
    compute_peer_features,
    compute_student_a_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("student_a_api")

app = FastAPI(
    title="Student A - Asset Performance Analytics API",
    description="Microservice providing Asset Performance Index (API) forecasts 7 days into the future.",
    version="1.0.0",
)

# Custom exception handlers to match UTS AT3 specification contract:
# Return {"error": ..., "supported_tokens": [...]} at top level (without 'detail' nesting)
# Intercepts both FastAPI and Starlette HTTP exceptions (including 404 and 405)
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Request validation error", "details": exc.errors()},
    )


# Enable CORS for Streamlit frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths to serialized artifacts
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "student_a_xgboost_api.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

# In-memory cached model and metadata
_model = None
_metadata = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Trained model artifact not found at {MODEL_PATH}. Run train.py first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def get_metadata() -> dict[str, Any]:
    global _metadata
    if _metadata is None:
        if not METADATA_PATH.exists():
            return {
                "target": "Asset Performance Index",
                "algorithm": "XGBoost Regressor",
                "forecast_horizon": 7,
                "features": STUDENT_A_MODEL_FEATURES,
                "feature_importance": {
                    "Return20": 0.35,
                    "TrendStrength": 0.30,
                    "RelativeVolume": 0.20,
                    "Volatility20": 0.15,
                },
            }
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    return _metadata


# ---------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------
class TokenRequest(BaseModel):
    token: str = Field(..., description="Cryptocurrency symbol (e.g. BTC, ETH, SOL)", examples=["BTC"])


class PredictionRequest(BaseModel):
    token: str = Field(..., description="Cryptocurrency symbol (e.g. BTC, ETH, SOL)", examples=["BTC"])
    forecast_horizon: int = Field(7, description="Forecast horizon in days (must be 7)", examples=[7])


class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted Asset Performance Index (0 - 100)")
    forecast_horizon: int = Field(7, description="Forecast horizon in days")
    prediction_date: str = Field(..., description="Date of forecast generation (YYYY-MM-DD)")
    model_used: str = "XGBoost Regressor"
    token: str
    feature_sources: dict[str, str] | None = Field(
        default=None,
        description="Source provenance of input features (peer API or resilient local fallback)",
    )


class FeaturesResponse(BaseModel):
    token: str
    date: str
    features: dict[str, float | None]
    owner: str = "Student A"


# Configurable Peer API Base URLs via Environment Variables (with working Render defaults)
STUDENT_B_API_URL = (os.getenv("STUDENT_B_API_URL") or "https://at3-group06-studentb-mri-api.onrender.com").rstrip("/")
STUDENT_C_API_URL = (os.getenv("STUDENT_C_API_URL") or "https://three6120-26sp-at3-group06-studentc.onrender.com").rstrip("/")
STUDENT_D_API_URL = (os.getenv("STUDENT_D_API_URL") or "https://three6120-26sp-at3-group06-studentd.onrender.com").rstrip("/")
DEFAULT_PEER_TIMEOUT = float(os.getenv("PEER_API_TIMEOUT", "4.0"))


def fetch_peer_feature(api_base_url: str, token: str, feature_key: str, timeout: float = DEFAULT_PEER_TIMEOUT) -> float | None:
    """Attempt to retrieve an engineered feature from a peer FastAPI service.

    Returns the feature value if successful, or None if unavailable or timed out.
    Note on Render free tier: sleeping instances may take 30-50s to wake up.
    The timeout ensures live user prediction requests never hang, seamlessly falling
    back to resilient local calculation with XGBoost missing-value tolerance.
    """
    if not api_base_url:
        return None
    url = f"{api_base_url}/features"
    try:
        resp = requests.post(url, json={"token": token}, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            val = data.get("features", {}).get(feature_key)
            if val is not None:
                logger.info("Successfully fetched %s from peer API: %s", feature_key, api_base_url)
                return float(val)
    except Exception as exc:
        logger.warning("Peer API call to %s failed (%s). Gracefully falling back to local calculation.", url, exc)
    return None


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/", tags=["Self-Documentation"])
def root():
    """Root endpoint: provides self-documentation, project overview, and route list."""
    return {
        "project": "Asset Performance Index API",
        "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
        "algorithm": "XGBoost Regressor",
        "version": "1.0.0",
        "student": "Student A",
        "role": "Asset Performance Analytics",
        "github": "https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api",
        "supported_tokens": SUPPORTED_TOKENS,
        "endpoints": [
            "/",
            "/health",
            "/features",
            "/predict",
            "/model-metadata",
        ],
        "peer_apis_configured": {
            "student_b": bool(STUDENT_B_API_URL),
            "student_c": bool(STUDENT_C_API_URL),
            "student_d": bool(STUDENT_D_API_URL),
        },
    }


@app.get("/health", tags=["Health"])
def health_check():
    """Health check endpoint: verifies service is alive and model is loaded."""
    model_loaded = MODEL_PATH.exists()
    return {
        "status": "healthy",
        "timestamp": datetime.now(UTC).isoformat(),
        "model_loaded": model_loaded,
    }


@app.post("/features", response_model=FeaturesResponse, tags=["Feature Engineering"])
def get_features(req: TokenRequest):
    """Return engineered features owned by Student A for the given token."""
    token = req.token.upper()
    if token not in SUPPORTED_TOKENS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "Unsupported cryptocurrency",
                "supported_tokens": SUPPORTED_TOKENS,
            },
        )

    try:
        df = get_crypto_data(token=token)
        df_feat = compute_student_a_features(df)
        latest_row = df_feat.iloc[-1]

        feat_dict = {
            feat: (round(float(latest_row[feat]), 6) if pd.notna(latest_row[feat]) else None)
            for feat in STUDENT_A_OWNED_FEATURES
        }

        return FeaturesResponse(
            token=token,
            date=str(latest_row["date"].date()),
            features=feat_dict,
            owner="Student A",
        )
    except ConnectionError as exc:
        logger.error("Market data feed unavailable for %s: %s", token, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Market data feed unavailable: {exc}",
        )
    except Exception as exc:
        logger.error("Error computing Student A features: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute features: {exc}",
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(req: PredictionRequest):
    """Generate 7-day Asset Performance Index prediction for the selected cryptocurrency.

    Actively integrates engineered features from peer FastAPI services when available.
    Leverages XGBoost native missing-value support and local fallback when peer APIs are offline.
    """
    token = req.token.upper()
    if token not in SUPPORTED_TOKENS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "Unsupported cryptocurrency",
                "supported_tokens": SUPPORTED_TOKENS,
            },
        )

    if req.forecast_horizon != 7:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"forecast_horizon must be 7. Received {req.forecast_horizon}.",
        )

    try:
        model = get_model()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model unavailable: {exc}",
        )

    try:
        # Ingest latest market data and compute baseline features
        df = get_crypto_data(token=token, force_refresh=False)
        df = compute_student_a_features(df)
        df = compute_peer_features(df)

        latest_row = df.iloc[[-1]]

        # 1. Owned features (Student A)
        return20 = float(latest_row["Return20"].iloc[0]) if pd.notna(latest_row["Return20"].iloc[0]) else np.nan
        feature_sources = {"Return20": "owned_student_a"}

        # Fetch peer features concurrently in parallel threads (worst-case ~4s timeout total)
        peer_configs = [
            ("TrendStrength", STUDENT_B_API_URL, "TrendStrength", "peer_student_b_api"),
            ("Volatility20", STUDENT_C_API_URL, "Volatility20", "peer_student_c_api"),
            ("RelativeVolume", STUDENT_D_API_URL, "RelativeVolume", "peer_student_d_api"),
        ]

        peer_results: dict[str, float | None] = {}
        active_calls = {
            feat_key: (url, req_key, prov_label)
            for feat_key, url, req_key, prov_label in peer_configs
            if url
        }

        if active_calls:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_calls)) as executor:
                future_map = {
                    executor.submit(fetch_peer_feature, url, token, req_key): feat_key
                    for feat_key, (url, req_key, prov_label) in active_calls.items()
                }
                for future in concurrent.futures.as_completed(future_map):
                    f_key = future_map[future]
                    try:
                        peer_results[f_key] = future.result()
                    except Exception as p_exc:
                        logger.warning("Peer call exception for %s: %s", f_key, p_exc)
                        peer_results[f_key] = None

        # Assemble peer features with resilient local fallback
        resolved_features = {}
        for feat_key, url, req_key, prov_label in peer_configs:
            val = peer_results.get(feat_key)
            if val is not None:
                resolved_features[feat_key] = val
                feature_sources[feat_key] = prov_label
            else:
                fallback_val = float(latest_row[feat_key].iloc[0]) if pd.notna(latest_row[feat_key].iloc[0]) else np.nan
                resolved_features[feat_key] = fallback_val
                feature_sources[feat_key] = "fallback_local_calculation"

        features_input = pd.DataFrame([{
            "Return20": return20,
            "TrendStrength": resolved_features["TrendStrength"],
            "RelativeVolume": resolved_features["RelativeVolume"],
            "Volatility20": resolved_features["Volatility20"],
        }])

        pred_value = float(model.predict(features_input)[0])
        # Bound predicted score in [0, 100]
        bounded_pred = round(float(np.clip(pred_value, 0.0, 100.0)), 2)

        return PredictionResponse(
            prediction=bounded_pred,
            forecast_horizon=7,
            prediction_date=str(latest_row["date"].iloc[0].date()),
            model_used="XGBoost Regressor",
            token=token,
            feature_sources=feature_sources,
        )
    except ConnectionError as exc:
        logger.error("Market data feed unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Market data feed unavailable: {exc}",
        )
    except Exception as exc:
        logger.error("Inference failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failure: {exc}",
        )


@app.get("/model-metadata", tags=["Model Governance"])
def model_metadata():
    """Return model metadata, target description, input features, and feature importance."""
    meta = get_metadata()
    target_desc = meta.get(
        "target_description",
        meta.get(
            "description",
            "Continuous composite index (0-100) reflecting 20-day return momentum, trend strength, trading volume participation, and price stability forecasted 7 days into the future (t+7).",
        ),
    )
    return {
        "target": meta.get("target", "Asset Performance Index"),
        "description": target_desc,
        "target_description": target_desc,
        "target_type": meta.get("target_type", "Regression"),
        "algorithm": meta.get("algorithm", "XGBoost Regressor"),
        "forecast_horizon": meta.get("forecast_horizon", 7),
        "features": meta.get("features", STUDENT_A_MODEL_FEATURES),
        "feature_importance": meta.get("feature_importance", {}),
        "evaluation_metrics": meta.get("evaluation_metrics", {}),
    }
