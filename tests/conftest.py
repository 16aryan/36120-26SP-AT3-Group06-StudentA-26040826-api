"""Shared fixtures: a deterministic market-data frame and an isolated, network-free test client."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.services.model_store import ModelStore, get_store
from src import data_loader


def make_ohlcv(days: int = 120, token: str = "BTC", seed: int = 7) -> pd.DataFrame:
    """Deterministic random-walk OHLCV ending on the most recent closed UTC day."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, days)))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.003, days)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(900, 1100, days),
            "token": token,
        }
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


class FakeResponse:
    """Minimal stand-in for ``requests.Response`` used to simulate peer services."""

    def __init__(self, payload: object = None, status_code: int = 200, raises: Exception | None = None) -> None:
        self._payload = payload
        self.status_code = status_code
        self._raises = raises

    def json(self) -> object:
        if self._raises is not None:
            raise self._raises
        return self._payload


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, ohlcv: pd.DataFrame) -> None:
    """Every test starts with synthetic market data, unreachable peers and empty caches."""
    get_settings.cache_clear()
    data_loader.clear_memory_cache()
    monkeypatch.setattr("app.services.prediction.get_crypto_data", lambda token, **_: ohlcv.assign(token=token))

    def _peer_down(*_args: object, **_kwargs: object) -> FakeResponse:
        raise requests.ConnectionError("peer offline (test)")

    monkeypatch.setattr("app.services.peers.requests.post", _peer_down)


@pytest.fixture
def client() -> TestClient:
    """Client that runs the app lifespan and returns 500 responses instead of raising."""
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def broken_model_client(tmp_path) -> TestClient:
    """Client whose model store points at a missing artefact."""
    app.dependency_overrides[get_store] = lambda: ModelStore(tmp_path / "missing.joblib", tmp_path / "missing.json")
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()
