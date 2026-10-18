"""Data Loader and Dynamic API Ingestion for Cryptocurrency Intelligence Platform.

Fetches daily OHLCV cryptocurrency data using public REST APIs (Kraken public API)
and handles local dataset caching for reproducible experimentation and model training.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Supported tokens mapped to Kraken pair identifiers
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


def drop_incomplete_candle(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop candle currently in progress so only fully closed UTC daily candles are retained.

    Aligns live inference data ingestion with training preprocessing.
    """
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


def fetch_kraken_ohlcv(token: str = "BTC", interval_minutes: int = 1440) -> pd.DataFrame:
    """Fetch daily OHLCV candles from Kraken's public REST API.

    Args:
        token: Supported cryptocurrency symbol (e.g. BTC, ETH, SOL).
        interval_minutes: Candle interval in minutes (1440 = 1 day).

    Returns:
        pd.DataFrame containing columns:
        ['date', 'open', 'high', 'low', 'close', 'volume', 'token']
    """
    token = token.upper()
    if token not in KRAKEN_PAIR_MAP:
        raise ValueError(f"Token '{token}' not supported. Supported tokens: {SUPPORTED_TOKENS}")

    pair_code = KRAKEN_PAIR_MAP[token]
    url = f"https://api.kraken.com/0/public/OHLC?pair={pair_code}&interval={interval_minutes}"

    logger.info("Fetching dynamic OHLCV data for %s from Kraken API...", token)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (AT3-Financial-Intelligence-Platform/1.0)"},
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        logger.error("Failed to fetch data from Kraken: %s", exc)
        raise ConnectionError(f"Kraken API request failed: {exc}") from exc

    if "result" not in data or pair_code not in data["result"]:
        # Handle cases where Kraken returns alternative key
        keys = [k for k in data.get("result", {}).keys() if k != "last"]
        if not keys:
            raise ValueError(f"Unexpected response structure from Kraken: {data}")
        pair_code = keys[0]

    raw_candles = data["result"][pair_code]

    # Kraken candle structure:
    # [time, open, high, low, close, vwap, volume, count]
    df = pd.DataFrame(
        raw_candles,
        columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"],
    )

    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["token"] = token
    df = df[["date", "open", "high", "low", "close", "volume", "token"]]
    df = df.sort_values("date").reset_index(drop=True)
    df = drop_incomplete_candle(df)

    logger.info("Successfully fetched %d closed daily candles for %s.", len(df), token)
    return df


def validate_ohlcv_data(df: pd.DataFrame) -> dict[str, any]:
    """Validate data quality: checks for gaps, duplicates, and non-positive volumes.

    Returns diagnostic summary dictionary.
    """
    duplicates = int(df.duplicated(subset=["date"]).sum())
    missing_vals = df[["open", "high", "low", "close", "volume"]].isna().sum().to_dict()
    zero_volumes = int((df["volume"] <= 0).sum())

    # Date continuity check (expecting daily frequency)
    df_sorted = df.sort_values("date").copy()
    diffs = df_sorted["date"].diff().dropna()
    expected_delta = pd.Timedelta(days=1)
    gaps = int((diffs > expected_delta + pd.Timedelta(hours=1)).sum())

    summary = {
        "total_records": len(df),
        "start_date": str(df["date"].min()),
        "end_date": str(df["date"].max()),
        "duplicates": duplicates,
        "gaps_in_daily_series": gaps,
        "missing_values": missing_vals,
        "zero_or_negative_volumes": zero_volumes,
    }

    logger.info("Data Quality Summary: %s", summary)
    return summary


def get_crypto_data(
    token: str = "BTC",
    data_dir: str = "data",
    force_refresh: bool = False,
    max_age_days: float = 1.0,
) -> pd.DataFrame:
    """Retrieve cryptocurrency data with dynamic freshness check and local disk caching.

    Per UTS 36120 AT3 brief:
    - Primary: Fetch dynamically from public Kraken REST API.
    - Expiry/Freshness: Re-fetch whenever cached dataset's latest closed candle is >1 day old.
    - In-progress candle handling: Drop incomplete daily candle to match training pipeline.
    - Resilience: Fall back gracefully to local CSV cache during API outages.
    """
    os.makedirs(data_dir, exist_ok=True)
    csv_path = Path(data_dir) / f"{token.lower()}_daily.csv"
    token = token.upper()

    now_utc = pd.Timestamp.now(tz="UTC")
    cached_df: Optional[pd.DataFrame] = None
    is_fresh = False

    if csv_path.exists():
        try:
            cached_df = pd.read_csv(csv_path)
            cached_df["date"] = pd.to_datetime(cached_df["date"], utc=True)
            cached_df = drop_incomplete_candle(cached_df, now=now_utc)
            if not cached_df.empty:
                latest_candle = cached_df["date"].max()
                age = now_utc - latest_candle
                if age <= pd.Timedelta(days=max_age_days + 1.0):
                    is_fresh = True
        except Exception as exc:
            logger.warning("Could not read cached CSV at %s: %s", csv_path, exc)
            cached_df = None

    if is_fresh and not force_refresh and cached_df is not None:
        logger.info(
            "Serving fresh cached daily dataset from %s (latest candle: %s)",
            csv_path,
            cached_df["date"].max(),
        )
        return cached_df

    # Fetch dynamically from Kraken API
    try:
        df = fetch_kraken_ohlcv(token=token)
        df.to_csv(csv_path, index=False)
        logger.info("Cached fresh dataset to %s (records: %d, latest: %s)", csv_path, len(df), df["date"].max())
        return df
    except Exception as exc:
        if cached_df is not None and not cached_df.empty:
            logger.warning(
                "Kraken API request failed (%s). Gracefully falling back to cached CSV at %s (latest: %s).",
                exc,
                csv_path,
                cached_df["date"].max(),
            )
            return cached_df
        logger.error("Kraken API request failed and no local cache available for %s: %s", token, exc)
        raise ConnectionError(f"Kraken API unavailable and no local cache exists for {token}: {exc}") from exc


if __name__ == "__main__":
    df_btc = get_crypto_data("BTC")
    validate_ohlcv_data(df_btc)
    print(df_btc.tail())

