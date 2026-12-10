import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from models.pipeline import build_panel, time_split
from models.trainer import WalkForwardCV
from strategies.feature_engineering import FORWARD_BARS


@pytest.fixture
def panel():
    data = {sym: make_ohlcv(2000, seed=i) for i, sym in enumerate(["BTC/USD", "ETH/USD", "SOL/USD"])}
    return build_panel(data)


def test_walk_forward_splits_on_time_not_rows(panel):
    gap = 10
    cv = WalkForwardCV(n_splits=3, gap=gap)
    ts = panel.index.tz_convert(None).to_numpy()
    uniq = np.unique(ts)
    for train_idx, val_idx in cv.split(panel):
        train_ts, val_ts = set(ts[train_idx]), set(ts[val_idx])
        assert not train_ts & val_ts, "a timestamp appears in both train and validation"
        # every row of a timestamp is on the same side
        for t in list(val_ts)[:50]:
            assert np.all(np.isin(np.flatnonzero(ts == t), val_idx))
        # at least `gap` whole bars between the last train bar and the first val bar
        last_train = np.searchsorted(uniq, max(train_ts))
        first_val = np.searchsorted(uniq, min(val_ts))
        assert first_val - last_train > gap


def test_time_split_same_cutoff_for_every_symbol(panel):
    test_start = "2024-01-15"
    embargo = 96
    train, test = time_split(panel, test_start, embargo_bars=embargo, test_symbols=["BTC/USD"])
    cutoff = pd.Timestamp(test_start, tz="UTC") - pd.Timedelta(minutes=15 * embargo)
    # The old bug: other symbols stayed in training during the BTC test period
    assert train.index.max() < cutoff
    assert set(train["symbol"]) == {"BTC/USD", "ETH/USD", "SOL/USD"}
    assert set(test["symbol"]) == {"BTC/USD"}
    assert test.index.min() >= pd.Timestamp(test_start, tz="UTC")
    assert train["Target"].notna().all()


def test_embargo_must_cover_label_horizon(panel):
    with pytest.raises(ValueError):
        time_split(panel, "2024-01-15", embargo_bars=FORWARD_BARS - 1)
