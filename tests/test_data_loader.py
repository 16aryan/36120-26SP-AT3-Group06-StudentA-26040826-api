"""Data ingestion: candle filtering, caching hierarchy, failure handling and Kraken parsing."""

from __future__ import annotations

import io
import json
import urllib.error

import pandas as pd
import pytest

from src import data_loader as dl
from tests.conftest import make_ohlcv


@pytest.fixture(autouse=True)
def real_loader(monkeypatch):
    """These tests exercise the real loader, so undo the autouse patch of the prediction service."""
    monkeypatch.setattr("time.sleep", lambda *_: None)
    dl.clear_memory_cache()


def kraken_payload(days: int = 40, include_open_candle: bool = True) -> dict:
    frame = make_ohlcv(days)
    rows = [
        [int(ts.timestamp()), str(o), str(h), str(lo), str(c), "0", str(v), 1]
        for ts, o, h, lo, c, v in zip(
            frame["date"], frame["open"], frame["high"], frame["low"], frame["close"], frame["volume"], strict=False
        )
    ]
    if include_open_candle:
        today = pd.Timestamp.now(tz="UTC").normalize()
        rows.append([int(today.timestamp()), "1", "1", "1", "1", "0", "1", 1])
    return {"error": [], "result": {"XXBTZUSD": rows, "last": 0}}


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _urlopen_returning(payload):
    return lambda *_a, **_k: _Resp(json.dumps(payload).encode())


# --- helpers -------------------------------------------------------------------------------------------------
def test_normalise_token():
    assert dl.normalise_token(" btc ") == "BTC"
    with pytest.raises(ValueError, match="not supported"):
        dl.normalise_token("../etc/passwd")


def test_drop_incomplete_candle_removes_today_only():
    now = pd.Timestamp("2026-10-20 12:00", tz="UTC")
    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2026-10-18", "2026-10-19", "2026-10-20"], utc=True), "close": [1, 2, 3]}
    )
    kept = dl.drop_incomplete_candle(frame, now=now)
    assert list(kept["close"]) == [1, 2]


def test_drop_incomplete_candle_handles_naive_dates_and_empty_frames():
    naive = pd.DataFrame({"date": pd.to_datetime(["2026-10-18", "2026-10-20"]), "close": [1, 2]})
    assert len(dl.drop_incomplete_candle(naive, now=pd.Timestamp("2026-10-20 12:00", tz="UTC"))) == 1
    empty = pd.DataFrame(columns=["date"])
    assert dl.drop_incomplete_candle(empty).empty


def test_validate_ohlcv_data_flags_problems():
    frame = make_ohlcv(10)
    frame.loc[3, "volume"] = 0
    frame = pd.concat([frame, frame.iloc[[2]]])  # duplicate date
    frame = frame.drop(index=5)  # gap
    summary = dl.validate_ohlcv_data(frame)
    assert summary["duplicates"] == 1
    assert summary["gaps_in_daily_series"] == 1
    assert summary["zero_or_negative_volumes"] == 1
    assert summary["total_records"] == len(frame)


# --- Kraken parsing ------------------------------------------------------------------------------------------
def test_fetch_kraken_parses_and_drops_open_candle(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _urlopen_returning(kraken_payload(40)))
    frame = dl.fetch_kraken_ohlcv("BTC")
    assert list(frame.columns) == ["date", "open", "high", "low", "close", "volume", "token"]
    assert len(frame) == 40
    assert (frame["token"] == "BTC").all()
    assert frame["date"].max() < pd.Timestamp.now(tz="UTC").normalize()


def test_fetch_kraken_uses_alternative_result_key(monkeypatch):
    payload = kraken_payload(30, include_open_candle=False)
    payload["result"] = {"XBTUSD": payload["result"]["XXBTZUSD"], "last": 0}
    monkeypatch.setattr("urllib.request.urlopen", _urlopen_returning(payload))
    assert len(dl.fetch_kraken_ohlcv("BTC")) == 30


def test_fetch_kraken_api_error_and_empty_result(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen", _urlopen_returning({"error": ["EQuery:Unknown asset pair"], "result": {}})
    )
    with pytest.raises(ConnectionError, match="Kraken reported an error"):
        dl.fetch_kraken_ohlcv("BTC")
    monkeypatch.setattr("urllib.request.urlopen", _urlopen_returning({"error": [], "result": {"last": 1}}))
    with pytest.raises(ValueError, match="no candle data"):
        dl.fetch_kraken_ohlcv("BTC")


def test_fetch_kraken_retries_then_raises(monkeypatch):
    calls = []

    def failing(*_a, **_k):
        calls.append(1)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", failing)
    with pytest.raises(ConnectionError):
        dl.fetch_kraken_ohlcv("BTC")
    assert len(calls) == dl.KRAKEN_ATTEMPTS


def test_fetch_rejects_unsupported_token():
    with pytest.raises(ValueError, match="not supported"):
        dl.fetch_kraken_ohlcv("DOGECOIN")


# --- cache hierarchy -----------------------------------------------------------------------------------------
def _fetch_spy(monkeypatch, frame):
    calls = []

    def fake(symbol, interval_minutes=1440):
        calls.append(symbol)
        return frame.assign(token=symbol)

    monkeypatch.setattr(dl, "fetch_kraken_ohlcv", fake)
    return calls


def test_no_cache_fetches_and_writes_csv(monkeypatch, tmp_path):
    calls = _fetch_spy(monkeypatch, make_ohlcv())
    frame = dl.get_crypto_data("BTC", data_dir=tmp_path)
    assert calls == ["BTC"]
    assert len(frame) == 120
    assert (tmp_path / "btc_daily.csv").exists()
    assert not list(tmp_path.glob("*.tmp"))  # atomic write leaves no temp file behind


def test_fresh_disk_cache_is_served_without_fetching(monkeypatch, tmp_path):
    make_ohlcv().to_csv(tmp_path / "btc_daily.csv", index=False)
    calls = _fetch_spy(monkeypatch, make_ohlcv())
    dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=0)
    assert calls == []


def test_stale_cache_triggers_refresh(monkeypatch, tmp_path):
    stale = make_ohlcv()
    stale["date"] = stale["date"] - pd.Timedelta(days=10)
    stale.to_csv(tmp_path / "btc_daily.csv", index=False)
    calls = _fetch_spy(monkeypatch, make_ohlcv())
    frame = dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=0)
    assert calls == ["BTC"]
    assert frame["date"].max() > stale["date"].max()


def test_stale_cache_is_served_when_kraken_is_down(monkeypatch, tmp_path):
    stale = make_ohlcv()
    stale["date"] = stale["date"] - pd.Timedelta(days=10)
    stale.to_csv(tmp_path / "btc_daily.csv", index=False)

    def down(*_a, **_k):
        raise ConnectionError("offline")

    monkeypatch.setattr(dl, "fetch_kraken_ohlcv", down)
    frame = dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=0)
    assert len(frame) == 120


def test_no_cache_and_kraken_down_raises_connection_error(monkeypatch, tmp_path):
    def down(*_a, **_k):
        raise ConnectionError("offline")

    monkeypatch.setattr(dl, "fetch_kraken_ohlcv", down)
    with pytest.raises(ConnectionError, match="no local cache"):
        dl.get_crypto_data("ETH", data_dir=tmp_path, memory_ttl=0)


def test_corrupt_cache_is_ignored(monkeypatch, tmp_path):
    (tmp_path / "btc_daily.csv").write_text("not,a,valid\nfile")
    calls = _fetch_spy(monkeypatch, make_ohlcv())
    assert len(dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=0)) == 120
    assert calls == ["BTC"]


def test_memory_cache_avoids_repeat_work_and_force_refresh_bypasses_it(monkeypatch, tmp_path):
    calls = _fetch_spy(monkeypatch, make_ohlcv())
    dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=60)
    dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=60)
    assert calls == ["BTC"]
    dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=60, force_refresh=True)
    assert calls == ["BTC", "BTC"]


def test_returned_frame_is_a_copy(monkeypatch, tmp_path):
    _fetch_spy(monkeypatch, make_ohlcv())
    first = dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=60)
    first["close"] = 0.0
    assert (dl.get_crypto_data("BTC", data_dir=tmp_path, memory_ttl=60)["close"] > 0).all()


def test_unsupported_token_never_touches_disk(tmp_path):
    with pytest.raises(ValueError, match="not supported"):
        dl.get_crypto_data("../../evil", data_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.integration
def test_live_kraken_btc():
    """Opt-in smoke test against the real Kraken API: run with ``pytest -m integration``."""
    frame = dl.fetch_kraken_ohlcv("BTC")
    assert len(frame) > 300
    assert frame["close"].gt(0).all()
