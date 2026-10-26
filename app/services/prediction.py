"""Prediction orchestration: market data -> features -> peer features -> model -> response."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from app.schemas import FeaturesResponse, PredictionResponse
from app.services.model_store import ModelStore
from app.services.peers import fetch_all_peer_features
from src.data_loader import get_crypto_data
from src.features import (
    STUDENT_A_MODEL_FEATURES,
    STUDENT_A_OWNED_FEATURES,
    compute_peer_features,
    compute_student_a_features,
)

FORECAST_HORIZON_DAYS = 7


def _to_float(value: object) -> float:
    return float(value) if pd.notna(value) else float("nan")  # type: ignore[arg-type]


def owned_features(token: str) -> FeaturesResponse:
    """Compute Student A's four owned features for the latest closed candle of ``token``."""
    frame = compute_student_a_features(get_crypto_data(token=token))
    latest = frame.iloc[-1]
    values = {
        name: (round(float(latest[name]), 6) if pd.notna(latest[name]) else None) for name in STUDENT_A_OWNED_FEATURES
    }
    return FeaturesResponse(token=token, date=str(latest["date"].date()), features=values)


def predict(token: str, store: ModelStore) -> PredictionResponse:
    """Forecast the Asset Performance Index seven days ahead for ``token``."""
    frame = compute_peer_features(compute_student_a_features(get_crypto_data(token=token)))
    latest = frame.iloc[-1]
    peers = fetch_all_peer_features(token)

    row = {"Return20": _to_float(latest["Return20"])}
    sources = {"Return20": "owned_student_a"}
    for feature in STUDENT_A_MODEL_FEATURES:
        if feature == "Return20":
            continue
        result = peers[feature]
        if result.value is not None:
            row[feature] = result.value
            sources[feature] = result.source
        else:
            row[feature] = _to_float(latest[feature])
            sources[feature] = "fallback_local_calculation"

    raw = store.predict(pd.DataFrame([row]))
    bounded = round(float(np.clip(raw, 0.0, 100.0)), 2)
    data_date = latest["date"].date()
    return PredictionResponse(
        prediction=bounded,
        forecast_horizon=FORECAST_HORIZON_DAYS,
        prediction_date=str(data_date),
        data_as_of=str(data_date),
        forecast_target_date=str(data_date + timedelta(days=FORECAST_HORIZON_DAYS)),
        token=token,
        feature_sources=sources,
    )
