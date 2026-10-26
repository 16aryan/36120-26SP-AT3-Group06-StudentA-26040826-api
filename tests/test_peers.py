"""Peer-service integration: success, failure modes and the local fallback."""

from __future__ import annotations

import math

import pytest
import requests

from app.config import get_settings
from app.services.peers import fetch_all_peer_features, fetch_peer_feature, is_plausible
from tests.conftest import FakeResponse

URL = "https://peer.example"


def _post(responses: dict[str, FakeResponse | Exception]):
    def fake(url: str, json=None, timeout=None):
        outcome = next(v for k, v in responses.items() if k in url)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return fake


def test_successful_peer_value(monkeypatch):
    monkeypatch.setattr(
        "app.services.peers.requests.post", lambda *a, **k: FakeResponse({"features": {"TrendStrength": 0.05}})
    )
    assert fetch_peer_feature(URL, "BTC", "TrendStrength", 1.0) == 0.05


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse({"features": {}}),
        FakeResponse({"features": {"TrendStrength": None}}),
        FakeResponse({}, status_code=503),
        FakeResponse(raises=ValueError("bad json")),
        FakeResponse({"features": {"TrendStrength": "abc"}}),
        FakeResponse({"features": {"TrendStrength": float("nan")}}),
        FakeResponse({"features": {"TrendStrength": 999.0}}),
        FakeResponse(["not", "a", "dict"]),
    ],
)
def test_bad_peer_responses_return_none(monkeypatch, response):
    monkeypatch.setattr("app.services.peers.requests.post", lambda *a, **k: response)
    assert fetch_peer_feature(URL, "BTC", "TrendStrength", 1.0) is None


@pytest.mark.parametrize("error", [requests.Timeout("slow"), requests.ConnectionError("down")])
def test_peer_network_errors_return_none(monkeypatch, error):
    def boom(*_a, **_k):
        raise error

    monkeypatch.setattr("app.services.peers.requests.post", boom)
    assert fetch_peer_feature(URL, "BTC", "TrendStrength", 1.0) is None


def test_blank_url_is_skipped():
    assert fetch_peer_feature("", "BTC", "TrendStrength", 1.0) is None


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("TrendStrength", 0.02, True),
        ("TrendStrength", -2.0, False),
        ("Volatility20", -0.01, False),
        ("Volatility20", 0.03, True),
        ("RelativeVolume", 1.2, True),
        ("RelativeVolume", math.inf, False),
        ("Unknown", 5.0, True),
    ],
)
def test_plausibility_bounds(feature, value, expected):
    assert is_plausible(feature, value) is expected


def test_fetch_all_mixes_peer_and_fallback(monkeypatch):
    monkeypatch.setattr(
        "app.services.peers.requests.post",
        _post(
            {
                "studentb": FakeResponse({"features": {"TrendStrength": 0.04}}),
                "studentc": requests.Timeout("cold start"),
                "studentd": FakeResponse({"features": {"RelativeVolume": 1.3}}),
            }
        ),
    )
    results = fetch_all_peer_features("BTC")
    assert results["TrendStrength"].value == 0.04
    assert results["TrendStrength"].source == "peer_student_b_api"
    assert results["RelativeVolume"].value == 1.3
    assert results["RelativeVolume"].source == "peer_student_d_api"
    assert results["Volatility20"].value is None
    assert results["Volatility20"].source == "fallback_local_calculation"


def test_predict_reports_provenance_for_peer_values(client, monkeypatch):
    monkeypatch.setattr(
        "app.services.peers.requests.post",
        _post(
            {
                "studentb": FakeResponse({"features": {"TrendStrength": 0.04}}),
                "studentc": FakeResponse({"features": {"Volatility20": 0.03}}),
                "studentd": FakeResponse({"features": {"RelativeVolume": 1.1}}),
            }
        ),
    )
    sources = client.post("/predict", json={"token": "BTC"}).json()["feature_sources"]
    assert sources == {
        "Return20": "owned_student_a",
        "TrendStrength": "peer_student_b_api",
        "RelativeVolume": "peer_student_d_api",
        "Volatility20": "peer_student_c_api",
    }


def test_predict_survives_all_peers_down(client):
    response = client.post("/predict", json={"token": "ETH"})
    assert response.status_code == 200
    assert set(response.json()["feature_sources"].values()) == {"owned_student_a", "fallback_local_calculation"}


def test_peer_urls_can_be_overridden_by_environment(monkeypatch):
    monkeypatch.setenv("STUDENT_B_API_URL", "http://localhost:9001/")
    monkeypatch.setenv("PEER_API_TIMEOUT", "1.5")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.peer_urls["TrendStrength"] == "http://localhost:9001"
    assert settings.peer_timeout == 1.5


def test_all_peers_disabled_by_blank_environment(monkeypatch):
    for name in ("STUDENT_B_API_URL", "STUDENT_C_API_URL", "STUDENT_D_API_URL"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    # blank values fall back to the defaults, so peers stay configured (documented behaviour)
    assert all(get_settings().peer_urls.values())
