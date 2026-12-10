"""
strategies/baselines.py — Simple strategies the ML model must beat.

All return (entry, exit) boolean arrays for BacktestEngine.run(), so they
share the exact same execution, sizing and cost model as the XGBoost
strategy. Signals at bar t only use data up to bar t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(n: int):
    """Buy at the first opportunity and never sell (closed at the end)."""
    entry = np.zeros(n, dtype=bool)
    entry[0] = True
    return entry, np.zeros(n, dtype=bool)


def trend_filter_only(close, macro_sma):
    """Ablation: the bot's 4h-SMA trend filter WITHOUT the model. Long above the SMA."""
    c = np.asarray(close, dtype=float)
    s = np.asarray(macro_sma, dtype=float)
    return c > s, c < s


def ema_crossover(close, fast: int = 50, slow: int = 200):
    """Classic trend-following rule: long while EMA(fast) > EMA(slow)."""
    c = pd.Series(np.asarray(close, dtype=float))
    f = c.ewm(span=fast, min_periods=fast).mean().to_numpy()
    s = c.ewm(span=slow, min_periods=slow).mean().to_numpy()
    return f > s, f < s


def random_timing(entry_rate: float, exit_rate: float, n: int, seed: int = 0):
    """
    Control: random entries/exits with the SAME frequency as the model's
    signals. If the model cannot beat this, its timing carries no information.
    """
    rng = np.random.default_rng(seed)
    return rng.random(n) < entry_rate, rng.random(n) < exit_rate
