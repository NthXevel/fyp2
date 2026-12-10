import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from backtesting.engine import BacktestEngine
from backtesting.weights import run_weights
from strategies.triple_barrier import (
    resample_4h, features_4h, triple_barrier_labels, FEATURES_4H, HORIZON, SUB_BARS,
)
from scripts.experiment_vol_target import vol_target_weights


# ── triple-barrier labels ────────────────────────────────────────────

def flat_15m(n_4h: int, price: float = 100.0) -> pd.DataFrame:
    n = n_4h * SUB_BARS
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC", name="date")
    p = np.full(n, price)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1.0}, index=idx)


def test_label_is_which_barrier_is_hit_first():
    df15 = make_ohlcv(64 * SUB_BARS, seed=3)
    df4 = resample_4h(df15)
    lab = triple_barrier_labels(df4, df15, vol_window=10)
    i = 20                                    # any bar with a known future
    b = lab["barrier"].iloc[i]
    c = df4["close"].iloc[i]
    fut = df15[df15.index >= df4.index[i] + pd.Timedelta(hours=4)].iloc[: HORIZON * SUB_BARS]
    up_hits = np.flatnonzero(fut["high"].to_numpy() >= c * np.exp(b))
    dn_hits = np.flatnonzero(fut["low"].to_numpy() <= c * np.exp(-b))
    fu = up_hits[0] if len(up_hits) else 10**9
    fd = dn_hits[0] if len(dn_hits) else 10**9
    expected = "up" if fu < fd else "down" if fd < fu else ("timeout" if fu == 10**9 else "ambiguous")
    assert lab["outcome"].iloc[i] == expected


def test_label_up_down_timeout_and_unknown_tail():
    df15 = flat_15m(60)
    df15.iloc[::7, df15.columns.get_loc("close")] *= 1.001      # tiny noise so sigma > 0
    df4 = resample_4h(df15)
    i = 50
    start = df15.index.get_loc(df4.index[i] + pd.Timedelta(hours=4))
    spike_up = df15.copy(); spike_up.iloc[start + 5, spike_up.columns.get_loc("high")] = 150
    spike_dn = df15.copy(); spike_dn.iloc[start + 5, spike_dn.columns.get_loc("low")] = 50
    assert triple_barrier_labels(resample_4h(spike_up), spike_up, vol_window=10)["label"].iloc[i] == 1
    assert triple_barrier_labels(resample_4h(spike_dn), spike_dn, vol_window=10)["label"].iloc[i] == 0
    lab = triple_barrier_labels(df4, df15, vol_window=10)
    assert lab["outcome"].iloc[i] == "timeout" and np.isnan(lab["label"].iloc[i])
    assert (lab["outcome"].iloc[-HORIZON:] == "unknown").all()


def test_4h_features_use_no_future_data():
    df15 = make_ohlcv(120 * SUB_BARS, seed=5)
    df15["taker_buy_base"] = df15["volume"] * 0.5
    df4 = resample_4h(df15)
    full = features_4h(df4)
    part = features_4h(df4.iloc[:90])
    assert np.allclose(full[FEATURES_4H].iloc[:90].to_numpy(float), part[FEATURES_4H].to_numpy(float), equal_nan=True)


def test_resample_drops_incomplete_4h_bar():
    df15 = make_ohlcv(SUB_BARS * 3 + 5)
    assert len(resample_4h(df15)) == 3


# ── weight backtester & vol targeting ────────────────────────────────

def test_weights_buy_and_hold_matches_price_without_costs():
    prices = pd.Series([100, 110, 99, 120.0])
    r = prices.pct_change().dropna()
    res = run_weights(r, pd.Series(1.0, index=r.index), cost_per_side=0.0)
    assert res["equity"].iloc[-1] == pytest.approx(120 / 100)


def test_weights_charge_costs_and_respect_band():
    r = pd.Series([0.0, 0.0, 0.0, 0.0])
    res = run_weights(r, pd.Series([1.0, 0.95, 0.5, 0.5]), cost_per_side=0.01, band=0.10)
    assert res["traded"].tolist() == [1.0, 0.0, 0.5, 0.0]          # 0.05 change is inside the band
    assert res["equity"].iloc[-1] == pytest.approx(0.99 * 0.995)


def test_vol_target_weights_only_use_past():
    s = pd.Series(np.random.default_rng(0).uniform(1, 2, 100))
    w1 = vol_target_weights(s)
    s2 = s.copy(); s2.iloc[60:] = 100.0                           # change the "future"
    w2 = vol_target_weights(s2)
    assert np.allclose(w1.iloc[:61], w2.iloc[:61])                 # weight on day 60 uses signal up to day 59
    assert (w1 <= 1.0).all() and w1.iloc[0] == 1.0


# ── engine: per-trade barriers and time exit ─────────────────────────

def test_engine_time_exit_and_per_trade_barriers():
    n = 12
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    df = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}, index=idx)
    entry = np.zeros(n, bool); entry[0] = True
    eng = BacktestEngine(transaction_cost=0, slippage_bps=0, spread_bps=0,
                         stop_loss=None, take_profit=None, min_hold_bars=0, max_hold_bars=3)
    _, trades = eng.run(df, entry, np.zeros(n, bool), stop_pct=np.full(n, 0.10), take_pct=np.full(n, 0.10))
    assert trades.iloc[0]["reason"] == "TIME" and trades.iloc[0]["bars_held"] == 3
    # a tight per-trade take-profit fires before the time exit
    _, trades = eng.run(df, entry, np.zeros(n, bool), stop_pct=np.full(n, 0.10), take_pct=np.full(n, 0.004))
    assert trades.iloc[0]["reason"] == "TP"


# ── B′ / A′ ──────────────────────────────────────────────────────────

def test_weights_min_hold_blocks_rebalances():
    r = pd.Series([0.0] * 6)
    res = run_weights(r, pd.Series([1.0, 0.5, 1.0, 0.5, 1.0, 0.5]), cost_per_side=0.0, band=0.2, min_hold=3)
    assert res["traded"].gt(0).tolist() == [True, False, False, True, False, False]


def test_vol_forecast_uses_only_past():
    from scripts.experiment_vol_target_v2 import ols_forecast
    rng = np.random.default_rng(1)
    t = pd.Series(np.log(rng.uniform(0.3, 1.0, 300)))
    p = pd.Series(np.log(rng.uniform(0.05, 0.3, 300)))
    f1 = ols_forecast(t, p)
    t2 = t.copy(); t2.iloc[200:] = 5.0                       # change the future
    f2 = ols_forecast(t2, p)
    assert np.allclose(f1.iloc[:200], f2.iloc[:200])


def test_daily_entry_threshold_uses_only_past():
    from scripts.experiment_daily_barrier import entry_signal
    p = pd.Series(np.random.default_rng(2).uniform(0, 1, 500))
    e1 = entry_signal(p)
    p2 = p.copy(); p2.iloc[300:] = 0.0
    e2 = entry_signal(p2)
    assert (e1[:300] == e2[:300]).all()
    assert not e1[:60].any()                                   # warm-up: no trades


def test_daily_panel_labels_and_features():
    from strategies.triple_barrier import build_panel, FEATURES_1D
    df15 = make_ohlcv(96 * 120, seed=7)
    df15["taker_buy_base"] = df15["volume"] * 0.5
    panel = build_panel({"BTC/USD": df15}, "1D")
    assert list(panel[FEATURES_1D].columns) == FEATURES_1D and len(FEATURES_1D) == 15
    assert set(panel["outcome"].unique()) <= {"up", "down", "timeout", "ambiguous", "unknown"}
    assert (panel["outcome"].iloc[-10:] == "unknown").all()      # last 10 days: future not known
