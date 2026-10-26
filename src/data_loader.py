"""Dynamic market-data ingestion for the Student A service.

Daily OHLCV candles are fetched from Kraken's public REST API (the brief forbids a static dataset as the
primary source). A small cache makes the service fast and resilient:

1. an in-memory cache with a short time-to-live (avoids hitting Kraken on every request);
2. a CSV cache on disk, used while its latest closed candle is at most one day behind;
3. if Kraken is unreachable, a stale CSV cache is served rather than failing the request.

The candle that is still in progress is always dropped so live inference uses the same closed daily
candles as training.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

KRAKEN_PAIR_MAP: dict[str, str] = {
    "BTC": "XXBTZUSD",
    "ETH": "XETHZUSD",
    "XRP": "XXRPZUSD",
    "SOL": "SOLUSD",
    "DOGE": "XDGUSD",
    "XMR": "XXMRZUSD",
    "XLM": "XXLMZUSD",
    "TRX": "TRXUSD",
}
SUPPORTED_TOKENS = list(KRAKEN_PAIR_MAP.keys())

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEMORY_TTL_SECONDS = float(os.getenv("DATA_CACHE_TTL_SECONDS", "900"))
KRAKEN_TIMEOUT_SECONDS = 10
KRAKEN_ATTEMPTS = 2

_memory_cache: dict[str, tuple[float, pd.DataFrame]] = {}
_memory_lock = threading.Lock()


def clear_memory_cache() -> None:
    """Empty the in-memory cache (used by tests)."""
    with _memory_lock:
        _memory_cache.clear()


def normalise_token(token: str) -> str:
    """Return the upper-case symbol, raising ``ValueError`` for anything that is not a supported coin."""
    symbol = token.strip().upper()
    if symbol not in KRAKEN_PAIR_MAP:
        raise ValueError(f"Token '{symbol}' not supported. Supported tokens: {SUPPORTED_TOKENS}")
    return symbol


def drop_incomplete_candle(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Keep only fully closed UTC daily candles (a candle is closed one day after its open time)."""
    if df.empty or "date" not in df.columns:
        return df
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], utc=True)
    if df["date"].dt.tz is not None:
        now_ts = pd.Timestamp.now(tz="UTC") if now is None else now
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
        if now_ts.tzinfo is not None:
            now_ts = now_ts.tz_localize(None)
    return df[df["date"] + pd.Timedelta(days=1) <= now_ts].reset_index(drop=True)


def _request_kraken(url: str) -> dict[str, Any]:
    """GET a Kraken endpoint with a timeout and a retry; raises ``ConnectionError`` on failure."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (AT3-Financial-Intelligence-Platform/1.0)"}
    )
    last_error: Exception | None = None
    for attempt in range(1, KRAKEN_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=KRAKEN_TIMEOUT_SECONDS) as resp:
                payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return payload
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            logger.warning("Kraken request failed (attempt %d/%d): %s", attempt, KRAKEN_ATTEMPTS, exc)
            if attempt < KRAKEN_ATTEMPTS:
                time.sleep(0.5)
    raise ConnectionError(f"Kraken API request failed: {last_error}") from last_error


def fetch_kraken_ohlcv(token: str = "BTC", interval_minutes: int = 1440) -> pd.DataFrame:
    """Fetch daily OHLCV candles for ``token`` and return closed candles only.

    Columns: ``date`` (UTC), ``open``, ``high``, ``low``, ``close``, ``volume``, ``token``.
    """
    symbol = normalise_token(token)
    pair = KRAKEN_PAIR_MAP[symbol]
    logger.info("Fetching OHLCV for %s from Kraken", symbol)
    data = _request_kraken(f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={interval_minutes}")

    if data.get("error"):
        raise ConnectionError(f"Kraken reported an error: {data['error']}")
    result = data.get("result", {})
    keys = [k for k in result if k != "last"]
    if not keys:
        raise ValueError("Unexpected response structure from Kraken (no candle data)")
    candles = result[pair] if pair in result else result[keys[0]]

    df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["token"] = symbol
    df = df[["date", "open", "high", "low", "close", "volume", "token"]].sort_values("date").reset_index(drop=True)
    df = drop_incomplete_candle(df)
    logger.info("Fetched %d closed daily candles for %s", len(df), symbol)
    return df


def validate_ohlcv_data(df: pd.DataFrame) -> dict[str, Any]:
    """Data-quality summary: duplicates, gaps in the daily series, missing values and non-positive volumes."""
    ordered = df.sort_values("date")
    gaps = int((ordered["date"].diff().dropna() > pd.Timedelta(days=1, hours=1)).sum())
    summary = {
        "total_records": len(df),
        "start_date": str(df["date"].min()),
        "end_date": str(df["date"].max()),
        "duplicates": int(df.duplicated(subset=["date"]).sum()),
        "gaps_in_daily_series": gaps,
        "missing_values": df[["open", "high", "low", "close", "volume"]].isna().sum().to_dict(),
        "zero_or_negative_volumes": int((df["volume"] <= 0).sum()),
    }
    logger.info("Data quality summary: %s", summary)
    return summary


def _read_disk_cache(csv_path: Path, now: pd.Timestamp) -> tuple[pd.DataFrame | None, bool]:
    """Return (closed-candle cache or None, is_fresh)."""
    if not csv_path.exists():
        return None, False
    try:
        cached = pd.read_csv(csv_path)
        cached["date"] = pd.to_datetime(cached["date"], utc=True)
        cached = drop_incomplete_candle(cached, now=now)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        logger.warning("Could not read cached CSV at %s: %s", csv_path, exc)
        return None, False
    if cached.empty:
        return None, False
    age = now - cached["date"].max()
    return cached, age <= pd.Timedelta(days=2)  # latest closed candle is at most one day behind


def _write_disk_cache(df: pd.DataFrame, csv_path: Path) -> None:
    """Write atomically (temp file then rename) so a concurrent reader never sees a half-written CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)


def get_crypto_data(
    token: str = "BTC",
    data_dir: str | Path | None = None,
    force_refresh: bool = False,
    memory_ttl: float | None = None,
) -> pd.DataFrame:
    """Return closed daily candles for ``token`` using the cache hierarchy described in the module docstring."""
    symbol = normalise_token(token)
    ttl = MEMORY_TTL_SECONDS if memory_ttl is None else memory_ttl
    csv_path = Path(data_dir or DEFAULT_DATA_DIR) / f"{symbol.lower()}_daily.csv"
    cache_key = f"{csv_path}"

    if not force_refresh and ttl > 0:
        with _memory_lock:
            hit = _memory_cache.get(cache_key)
        if hit is not None and time.monotonic() - hit[0] < ttl:
            return hit[1].copy()

    now = pd.Timestamp.now(tz="UTC")
    cached, is_fresh = _read_disk_cache(csv_path, now)
    if cached is not None and is_fresh and not force_refresh:
        logger.info("Serving fresh cached dataset for %s (latest candle %s)", symbol, cached["date"].max())
        _remember(cache_key, cached, ttl)
        return cached

    try:
        df = fetch_kraken_ohlcv(symbol)
        _write_disk_cache(df, csv_path)
        _remember(cache_key, df, ttl)
        return df
    except (ConnectionError, ValueError, OSError) as exc:
        if cached is not None:
            logger.warning(
                "Kraken unavailable (%s); serving stale cache for %s (latest %s)", exc, symbol, cached["date"].max()
            )
            return cached
        raise ConnectionError(f"Kraken API unavailable and no local cache exists for {symbol}: {exc}") from exc


def _remember(key: str, df: pd.DataFrame, ttl: float) -> None:
    if ttl > 0:
        with _memory_lock:
            _memory_cache[key] = (time.monotonic(), df.copy())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    frame = get_crypto_data("BTC")
    validate_ohlcv_data(frame)
    print(frame.tail())
