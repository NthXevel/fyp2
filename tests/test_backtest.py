import numpy as np
import pandas as pd
import pytest

from backtesting.engine import BacktestEngine, BARS_PER_YEAR
from config.settings import bars_per_year
from strategies.signal_generator import model_signals, SignalGenerator


def bars(opens, closes=None, highs=None, lows=None):
    closes = closes if closes is not None else opens
    idx = pd.date_range("2025-01-01", periods=len(opens), freq="15min", tz="UTC")
    return pd.DataFrame({"open": opens, "close": closes,
                         "high": highs if highs is not None else np.maximum(opens, closes),
                         "low": lows if lows is not None else np.minimum(opens, closes)}, index=idx)


def no_cost_engine(**kw):
    base = dict(transaction_cost=0.0, slippage_bps=0.0, spread_bps=0.0,
                stop_loss=None, take_profit=None, min_hold_bars=0)
    base.update(kw)
    return BacktestEngine(**base)


def test_signal_fills_at_next_bar_open():
    df = bars([100, 110, 120, 130], closes=[105, 115, 125, 135])
    entry = np.array([True, False, False, False])
    engine = no_cost_engine()
    res, trades = engine.run(df, entry, np.zeros(4, bool))
    assert trades.iloc[0]["entry_price"] == 110       # bar 1 open, not bar 0 close
    assert trades.iloc[0]["entry_date"] == df.index[1]
    assert res["PortfolioValue"].iloc[0] == engine.initial_capital


def test_costs_are_charged_on_both_sides():
    df = bars([100.0] * 5)
    entry = np.array([True, False, False, False, False])
    exit_ = np.array([False, True, False, False, False])
    engine = BacktestEngine(transaction_cost=0.0025, slippage_bps=0, spread_bps=0,
                            stop_loss=None, take_profit=None, min_hold_bars=0)
    res, trades = engine.run(df, entry, exit_)
    # Flat price: the only loss is ~0.25 % in + 0.25 % out on the invested amount
    assert trades.iloc[0]["pnl"] < 0
    assert res["PortfolioValue"].iloc[-1] == pytest.approx(
        engine.initial_capital - trades.iloc[0]["cost"] + trades.iloc[0]["proceeds"])


def test_stop_loss_assumed_before_take_profit():
    # Bar 1 opens at 100 and touches both -2 % and +1.5 %
    df = bars([100, 100, 100], closes=[100, 100, 100], highs=[100, 103, 100], lows=[100, 97, 100])
    engine = no_cost_engine(stop_loss=0.02, take_profit=0.015)
    _, trades = engine.run(df, [True, False, False], [False] * 3)
    assert trades.iloc[0]["reason"] == "SL"
    assert trades.iloc[0]["exit_price"] == pytest.approx(98.0)


def test_min_hold_blocks_early_model_exit():
    df = bars([100.0] * 12)
    entry = np.zeros(12, bool); entry[0] = True
    exit_ = np.ones(12, bool)
    engine = no_cost_engine(min_hold_bars=8)
    _, trades = engine.run(df, entry, exit_)
    assert trades.iloc[0]["bars_held"] >= 8


def test_sharpe_annualisation_for_crypto():
    assert BARS_PER_YEAR == 96 * 365 == bars_per_year("15m", crypto=True)
    assert bars_per_year("15m", crypto=False) == 26 * 252
    r = pd.Series([0.001, -0.0005, 0.002, 0.0])
    assert BacktestEngine.calc_sharpe(r) == pytest.approx(np.sqrt(35040) * r.mean() / r.std())


def test_model_signals_match_live_decision_rule():
    p = np.array([0.30, 0.44, 0.50, 0.56, 0.90])
    entry, exit_ = model_signals(p, use_trend_filter=False, threshold=0.55)
    sg = SignalGenerator(confidence_threshold=0.55)
    for pi, e, x in zip(p, entry, exit_):
        action, _ = sg.decide_trade([[1 - pi, pi]])
        assert e == (action == "buy")
        assert x == (action == "sell")


def test_trend_filter_blocks_entries_below_sma():
    p = np.array([0.9, 0.9, 0.9])
    entry, _ = model_signals(p, close=[10, 12, 11], macro_sma=[11, 11, np.nan], use_trend_filter=True)
    assert entry.tolist() == [False, True, False]
