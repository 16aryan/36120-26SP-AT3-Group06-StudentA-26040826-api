"""Feature Engineering and Target Construction for Student A (Asset Performance Analytics).

Implements:
1. Student A Owned Features:
   - DailyReturn = (Close_t - Close_t-1) / Close_t-1
   - Return5     = (Close_t - Close_t-5) / Close_t-5
   - Return20    = (Close_t - Close_t-20) / Close_t-20
   - Momentum    = Close_t - Close_t-20

2. Peer Features Required for Student A XGBoost Model:
   - TrendStrength (Student B)  = (MA5 / MA20) - 1
   - Volatility20  (Student C)  = 20-day rolling std of DailyReturn
   - RelativeVolume (Student D) = Volume_t / SMA20(Volume)

3. Target Variable (Asset Performance Index shifted +7 days):
   - RS = MIN( MAX( (Return20 + 0.20) / 0.40, 0 ), 1 )
   - TS = MIN( MAX( (TrendStrength + 0.10) / 0.20, 0 ), 1 )
   - RV = MIN( RelativeVolume, 2 ) / 2
   - PS = 1 - Volatility20
   - API = 100 * (0.40 * RS + 0.30 * TS + 0.20 * RV + 0.10 * PS)
   - Target = API.shift(-7)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STUDENT_A_OWNED_FEATURES = [
    "DailyReturn",
    "Return5",
    "Return20",
    "Momentum",
]

STUDENT_A_MODEL_FEATURES = [
    "Return20",
    "TrendStrength",
    "RelativeVolume",
    "Volatility20",
]


def compute_student_a_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features owned by Student A.

    Formula from specification:
    - DailyReturn = (Close_t - Close_t-1) / Close_t-1
    - Return5     = (Close_t - Close_t-5) / Close_t-5
    - Return20    = (Close_t - Close_t-20) / Close_t-20
    - Momentum    = Close_t - Close_t-20
    """
    df = df.copy()
    close = df["close"]

    df["DailyReturn"] = close.pct_change()
    df["Return5"] = close.pct_change(5)
    df["Return20"] = close.pct_change(20)
    df["Momentum"] = close - close.shift(20)

    return df


def compute_peer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features owned by peers (Students B, C, D) needed for Student A's model.

    Formulas from specification:
    - Student B:
        MA5 = rolling mean(5) of Close
        MA20 = rolling mean(20) of Close
        TrendStrength = (MA5 / MA20) - 1
    - Student C:
        Volatility20 = rolling std(20) of DailyReturn
    - Student D:
        SMA20_Volume = rolling mean(20) of Volume
        RelativeVolume = Volume_t / SMA20_Volume
    """
    df = df.copy()
    close = df["close"]
    volume = df["volume"]

    # Student B features
    ma5 = close.rolling(window=5, min_periods=5).mean()
    ma20 = close.rolling(window=20, min_periods=20).mean()
    df["MA5"] = ma5
    df["MA20"] = ma20
    df["TrendStrength"] = (ma5 / ma20) - 1.0

    # Student C features
    if "DailyReturn" not in df.columns:
        df["DailyReturn"] = close.pct_change()
    df["Volatility20"] = df["DailyReturn"].rolling(window=20, min_periods=20).std()

    # Student D features
    sma20_volume = volume.rolling(window=20, min_periods=20).mean()
    df["SMA20_Volume"] = sma20_volume
    # Prevent divide-by-zero
    df["RelativeVolume"] = np.where(sma20_volume > 0, volume / sma20_volume, np.nan)

    return df


def compute_asset_performance_index(
    return20: pd.Series | np.ndarray,
    trend_strength: pd.Series | np.ndarray,
    relative_volume: pd.Series | np.ndarray,
    volatility20: pd.Series | np.ndarray,
) -> pd.Series | np.ndarray:
    """Compute the Asset Performance Index (API) using the specification formula.

    Intermediate Variables:
    - Return Strength (RS):      MIN( MAX( (Return20 + 0.20) / 0.40, 0 ), 1 )
    - Trend Strength Score (TS): MIN( MAX( (TrendStrength + 0.10) / 0.20, 0), 1)
    - Relative Volume Score (RV): MIN( RelativeVolume, 2 ) / 2
    - Price Stability (PS):       1 - Volatility20

    Final Target Formula:
    API = 100 * (0.40 * RS + 0.30 * TS + 0.20 * RV + 0.10 * PS)
    """
    rs = np.clip((return20 + 0.20) / 0.40, 0.0, 1.0)
    ts = np.clip((trend_strength + 0.10) / 0.20, 0.0, 1.0)
    rv = np.clip(relative_volume, 0.0, 2.0) / 2.0
    ps = 1.0 - volatility20

    api = 100.0 * (0.40 * rs + 0.30 * ts + 0.20 * rv + 0.10 * ps)
    return api


def build_student_a_dataset(
    df_raw: pd.DataFrame,
    forecast_horizon: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full feature matrix and target series for Student A.

    Returns:
        tuple (df_training, df_latest):
        - df_training: Complete rows with valid historical features at time t
          and ground truth target API at time t + forecast_horizon (last horizon rows dropped).
        - df_latest: The most recent row (time t) for live inference, containing
          features at t to forecast API at t + forecast_horizon.
    """
    df = df_raw.sort_values("date").copy().reset_index(drop=True)

    # 1. Feature Engineering
    df = compute_student_a_features(df)
    df = compute_peer_features(df)

    # 2. Compute Raw API Score at time t
    df["raw_api"] = compute_asset_performance_index(
        return20=df["Return20"],
        trend_strength=df["TrendStrength"],
        relative_volume=df["RelativeVolume"],
        volatility20=df["Volatility20"],
    )

    # 3. Target Construction: API 7 days into the future (t+7)
    df[f"target_api_t{forecast_horizon}"] = df["raw_api"].shift(-forecast_horizon)

    # Separate latest rows for live inference vs training
    df_latest = df.iloc[[-1]].copy()

    # Drop warm-up rows (first 25 rows for 20-day rolling calculations)
    # and drop last `forecast_horizon` rows (which do not yet have t+7 ground truth)
    df_training = df.dropna(subset=STUDENT_A_MODEL_FEATURES + [f"target_api_t{forecast_horizon}"]).copy()
    df_training = df_training.reset_index(drop=True)

    return df_training, df_latest
