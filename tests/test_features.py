"""Feature formulas must match the assignment specification exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    STUDENT_A_MODEL_FEATURES,
    STUDENT_A_OWNED_FEATURES,
    compute_asset_performance_index,
    compute_peer_features,
    compute_student_a_features,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    close = np.arange(100.0, 160.0)  # 60 days, strictly increasing
    return pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=60, tz="UTC"), "close": close, "volume": np.full(60, 10.0)}
    )


def test_owned_features_match_formulas(frame):
    out = compute_student_a_features(frame)
    c = frame["close"]
    last = out.iloc[-1]
    assert last["DailyReturn"] == pytest.approx((c[59] - c[58]) / c[58])
    assert last["Return5"] == pytest.approx((c[59] - c[54]) / c[54])
    assert last["Return20"] == pytest.approx((c[59] - c[39]) / c[39])
    assert last["Momentum"] == pytest.approx(c[59] - c[39])
    assert set(STUDENT_A_OWNED_FEATURES) <= set(out.columns)


def test_peer_features_match_formulas(frame):
    out = compute_peer_features(compute_student_a_features(frame))
    c = frame["close"]
    ma5, ma20 = c[55:60].mean(), c[40:60].mean()
    last = out.iloc[-1]
    assert last["TrendStrength"] == pytest.approx(ma5 / ma20 - 1)
    assert last["RelativeVolume"] == pytest.approx(1.0)
    assert last["Volatility20"] == pytest.approx(c.pct_change().iloc[40:60].std())


def test_warmup_rows_are_missing_not_zero(frame):
    out = compute_peer_features(compute_student_a_features(frame))
    assert out["Return20"].iloc[:20].isna().all()
    assert out["TrendStrength"].iloc[:19].isna().all()


def test_zero_volume_gives_missing_relative_volume():
    flat = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=30, tz="UTC"),
            "close": np.linspace(1, 2, 30),
            "volume": np.zeros(30),
        }
    )
    out = compute_peer_features(compute_student_a_features(flat))
    assert out["RelativeVolume"].isna().all()


def test_features_do_not_look_ahead(frame):
    """Changing future prices must not change features computed at an earlier date."""
    base = compute_peer_features(compute_student_a_features(frame))
    shocked = frame.copy()
    shocked.loc[50:, "close"] *= 3
    after = compute_peer_features(compute_student_a_features(shocked))
    for feature in STUDENT_A_MODEL_FEATURES:
        pd.testing.assert_series_equal(base[feature].iloc[:50], after[feature].iloc[:50])


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((0.0, 0.0, 1.0, 0.0), 100 * (0.4 * 0.5 + 0.3 * 0.5 + 0.2 * 0.5 + 0.1 * 1.0)),
        ((9.0, 9.0, 9.0, 0.0), 100 * (0.4 + 0.3 + 0.2 + 0.1)),
        ((-9.0, -9.0, 0.0, 1.0), 0.0),
    ],
)
def test_api_formula_and_clipping(args, expected):
    result = compute_asset_performance_index(*[np.array([a]) for a in args])
    assert float(result[0]) == pytest.approx(expected)
