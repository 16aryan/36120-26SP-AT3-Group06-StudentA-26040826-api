"""Contract tests for the five required endpoints and the error contract (no network required)."""

from __future__ import annotations

import pytest

SUPPORTED = ["BTC", "ETH", "XRP", "SOL", "DOGE", "XMR", "XLM", "TRX"]


def test_root_endpoint(client):
    data = client.get("/").json()
    assert data["project"] == "Asset Performance Index API"
    assert data["algorithm"] == "XGBoost Regressor"
    assert data["github"].startswith("https://github.com/")
    assert data["endpoints"] == ["/", "/health", "/features", "/predict", "/model-metadata"]
    assert data["supported_tokens"] == SUPPORTED
    assert data["supported_forecast_horizons"] == [7]


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    data = response.json()
    assert response.status_code == 200
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["version"]


def test_health_degraded_when_model_missing(broken_model_client):
    response = broken_model_client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


def test_features_valid(client):
    data = client.post("/features", json={"token": "BTC"}).json()
    assert data["token"] == "BTC"
    assert data["owner"] == "Student A"
    assert set(data["features"]) == {"DailyReturn", "Return5", "Return20", "Momentum"}
    assert all(isinstance(v, float) for v in data["features"].values())


@pytest.mark.parametrize("token", [" btc ", "Eth", "sol"])
def test_token_is_normalised(client, token):
    response = client.post("/features", json={"token": token})
    assert response.status_code == 200
    assert response.json()["token"] == token.strip().upper()


@pytest.mark.parametrize("path", ["/features", "/predict"])
def test_unsupported_token_uses_contract_error(client, path):
    response = client.post(path, json={"token": "NOPE", "forecast_horizon": 7})
    body = response.json()
    assert response.status_code == 400
    assert body["error"] == "Unsupported cryptocurrency"
    assert body["supported_tokens"] == SUPPORTED


@pytest.mark.parametrize("token", SUPPORTED)
def test_predict_every_supported_token(client, token):
    response = client.post("/predict", json={"token": token, "forecast_horizon": 7})
    data = response.json()
    assert response.status_code == 200
    assert 0.0 <= data["prediction"] <= 100.0
    assert data["forecast_horizon"] == 7
    assert data["token"] == token
    assert data["prediction_date"] == data["data_as_of"]
    assert data["forecast_target_date"] > data["prediction_date"]
    assert data["feature_sources"]["Return20"] == "owned_student_a"


def test_predict_accepts_horizon_alias_and_defaults_to_seven(client):
    assert client.post("/predict", json={"token": "BTC", "horizon": 7}).status_code == 200
    assert client.post("/predict", json={"token": "BTC"}).json()["forecast_horizon"] == 7


@pytest.mark.parametrize("horizon", [1, 14, 0, -7])
def test_predict_rejects_other_horizons(client, horizon):
    response = client.post("/predict", json={"token": "BTC", "forecast_horizon": horizon})
    assert response.status_code == 400
    assert response.json()["supported_forecast_horizons"] == [7]


@pytest.mark.parametrize(
    "payload",
    [{}, {"token": ""}, {"token": 123}, {"token": "BTC", "forecast_horizon": "abc"}, {"token": None}],
)
def test_malformed_body_returns_422_contract(client, payload):
    response = client.post("/predict", json=payload)
    body = response.json()
    assert response.status_code == 422
    assert body["error"] == "Request validation error"
    assert body["details"]
    assert {"field", "message"} <= set(body["details"][0])


def test_invalid_json_returns_422(client):
    response = client.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "error" in response.json()


def test_model_unavailable_returns_503(broken_model_client):
    response = broken_model_client.post("/predict", json={"token": "BTC", "forecast_horizon": 7})
    assert response.status_code == 503
    assert response.json() == {"error": "Model unavailable"}


def test_market_data_outage_returns_503_without_internal_details(client, monkeypatch):
    def _down(*_a, **_k):
        raise ConnectionError("Kraken unreachable at 10.0.0.7")

    monkeypatch.setattr("app.services.prediction.get_crypto_data", _down)
    for path, body in (("/predict", {"token": "BTC"}), ("/features", {"token": "BTC"})):
        response = client.post(path, json=body)
        assert response.status_code == 503
        assert response.json() == {"error": "Market data feed unavailable"}


def test_unexpected_error_is_hidden_from_client(client, monkeypatch):
    def _boom(*_a, **_k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("app.services.prediction.get_crypto_data", _boom)
    response = client.post("/predict", json={"token": "BTC"})
    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error"}


def test_prediction_is_clipped_to_valid_range(client, monkeypatch):
    monkeypatch.setattr("app.services.model_store.ModelStore.predict", lambda self, features: 137.5)
    assert client.post("/predict", json={"token": "BTC"}).json()["prediction"] == 100.0
    monkeypatch.setattr("app.services.model_store.ModelStore.predict", lambda self, features: -12.0)
    assert client.post("/predict", json={"token": "BTC"}).json()["prediction"] == 0.0


def test_model_metadata_contract(client):
    data = client.get("/model-metadata").json()
    assert data["target"] == "Asset Performance Index"
    assert data["algorithm"] == "XGBoost Regressor"
    assert data["forecast_horizon"] == 7
    assert data["features"] == ["Return20", "TrendStrength", "RelativeVolume", "Volatility20"]
    assert data["description"] == data["target_description"]
    assert data["description"]
    assert set(data["feature_importance"]) == set(data["features"])
    assert sum(data["feature_importance"].values()) == pytest.approx(1.0, abs=0.01)
    assert data["evaluation_metrics"]


def test_404_and_405_use_error_contract(client):
    assert client.get("/nope").json() == {"error": "Not Found"}
    assert client.post("/health").json() == {"error": "Method Not Allowed"}


def test_response_headers_include_request_id_and_timing(client):
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"
    assert float(response.headers["X-Process-Time-ms"]) >= 0
    assert client.get("/health").headers["X-Request-ID"]


def test_cors_preflight_allows_streamlit_origin(client):
    response = client.options(
        "/predict",
        headers={"Origin": "https://example.streamlit.app", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in response.headers
