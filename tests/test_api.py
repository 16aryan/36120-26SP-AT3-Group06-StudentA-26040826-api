"""Automated test suite for Student A FastAPI Microservice.

Tests all 5 required endpoints against the assignment specification:
1. GET /
2. GET /health
3. POST /features
4. POST /predict (valid request, unsupported coin, invalid horizon)
5. GET /model-metadata
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    """Verify root endpoint returns status 200 and required documentation fields."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert "algorithm" in data
    assert "endpoints" in data
    assert "/predict" in data["endpoints"]
    assert "/model-metadata" in data["endpoints"]


def test_health_endpoint():
    """Verify health endpoint returns status 200 and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_features_endpoint_valid():
    """Verify POST /features returns Student A owned features."""
    response = client.post("/features", json={"token": "BTC"})
    assert response.status_code == 200
    data = response.json()
    assert data["token"] == "BTC"
    assert data["owner"] == "Student A"
    features = data["features"]
    assert "DailyReturn" in features
    assert "Return5" in features
    assert "Return20" in features
    assert "Momentum" in features


def test_features_endpoint_invalid_token():
    """Verify POST /features rejects unsupported token with 400 and top-level error format."""
    response = client.post("/features", json={"token": "UNKNOWN_COIN"})
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert data["error"] == "Unsupported cryptocurrency"
    assert "supported_tokens" in data


def test_predict_endpoint_valid():
    """Verify POST /predict returns 7-day Asset Performance Index prediction."""
    response = client.post("/predict", json={"token": "BTC", "forecast_horizon": 7})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert 0.0 <= data["prediction"] <= 100.0
    assert data["forecast_horizon"] == 7
    assert data["token"] == "BTC"
    assert "prediction_date" in data
    assert "feature_sources" in data
    assert data["feature_sources"]["Return20"] == "owned_student_a"
    assert "TrendStrength" in data["feature_sources"]


def test_predict_endpoint_invalid_horizon():
    """Verify POST /predict rejects forecast horizon other than 7."""
    response = client.post("/predict", json={"token": "BTC", "forecast_horizon": 14})
    assert response.status_code == 400
    data = response.json()
    assert "error" in data


def test_predict_endpoint_invalid_token():
    """Verify POST /predict rejects unsupported token with top-level error contract."""
    response = client.post("/predict", json={"token": "INVALID", "forecast_horizon": 7})
    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "Unsupported cryptocurrency"
    assert "supported_tokens" in data


def test_model_metadata_endpoint():
    """Verify GET /model-metadata returns required model architecture and target description."""
    response = client.get("/model-metadata")
    assert response.status_code == 200
    data = response.json()
    assert data["target"] == "Asset Performance Index"
    assert "description" in data
    assert "target_description" in data
    assert data["algorithm"] == "XGBoost Regressor"
    assert data["forecast_horizon"] == 7
    assert "features" in data
    assert "feature_importance" in data
    assert "Return20" in data["feature_importance"]
    assert "TrendStrength" in data["feature_importance"]


def test_not_found_404_error_format():
    """Verify 404 errors adhere to top-level error contract (no nested detail)."""
    response = client.get("/nonexistent-endpoint")
    assert response.status_code == 404
    data = response.json()
    assert "error" in data
    assert data["error"] == "Not Found"


def test_method_not_allowed_405_error_format():
    """Verify 405 errors adhere to top-level error contract (no nested detail)."""
    response = client.post("/health")
    assert response.status_code == 405
    data = response.json()
    assert "error" in data
    assert data["error"] == "Method Not Allowed"

