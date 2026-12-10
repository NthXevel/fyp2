from datetime import datetime, timezone

import numpy as np
import pandas as pd

from strategies.feature_engineering import (
    FeatureEngineer, FEATURE_COLUMNS, FORWARD_BARS, TARGET_THRESHOLD, drop_incomplete_bar,
)


def test_features_use_no_future_data(ohlcv):
    """Features at bar t must be identical whether or not later bars exist."""
    fe = FeatureEngineer()
    full = fe.create_features(ohlcv)
    for cut in (100, 250, 400):
        partial = fe.create_features(ohlcv.iloc[:cut])
        a = full[FEATURE_COLUMNS].iloc[:cut].to_numpy()
        b = partial[FEATURE_COLUMNS].to_numpy()
        assert np.allclose(a, b, equal_nan=True), f"look-ahead detected at cut={cut}"


def test_target_definition_and_unknown_tail(ohlcv):
    df = FeatureEngineer().create_features(ohlcv)
    # Last FORWARD_BARS rows have no known future -> NaN, not a fake 0
    assert df["Target"].iloc[-FORWARD_BARS:].isna().all()
    assert df["Target"].iloc[:-FORWARD_BARS].notna().all()
    i = 50
    fwd = ohlcv["close"].iloc[i + FORWARD_BARS] / ohlcv["close"].iloc[i] - 1
    assert df["Target"].iloc[i] == float(fwd > TARGET_THRESHOLD)


def test_warmup_rows_are_nan(ohlcv):
    df = FeatureEngineer().create_features(ohlcv)
    # EMA_20 needs 20 bars; early, still-warming-up values must not be used
    assert df["EMA_20"].iloc[:19].isna().all()


def test_drop_incomplete_bar():
    idx = pd.date_range("2026-01-01 10:00", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": [1, 2, 3, 4]}, index=idx)
    # Last bar opened 10:45 -> closes 11:00
    assert len(drop_incomplete_bar(df, 15, now=datetime(2026, 1, 1, 10, 50, tzinfo=timezone.utc))) == 3
    assert len(drop_incomplete_bar(df, 15, now=datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc))) == 4
    # tz-naive index is treated as UTC
    naive = df.tz_localize(None)
    assert len(drop_incomplete_bar(naive, 15, now=datetime(2026, 1, 1, 10, 50, tzinfo=timezone.utc))) == 3
