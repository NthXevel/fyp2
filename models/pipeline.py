"""
models/pipeline.py — Shared data pipeline for training and research evaluation.

    load_history()  -> {symbol: OHLCV DataFrame}   (Binance cache, Alpaca or Yahoo)
    build_panel()   -> one table: all symbols stacked, features + Target
    time_split()    -> leakage-free train / test split on a calendar date

The split uses ONE cut-off date for ALL symbols. The earlier version held
out only the last 20 % of BTC while ETH/SOL/... stayed in training for the
same dates; because crypto pairs move together on 15m bars, the model then
learned from the test period through the other coins.
"""
from __future__ import annotations

import pandas as pd

from config.settings import (
    TRAINING_SYMBOLS, HISTORY_START, EMBARGO_BARS, DATA_SOURCE, interval_minutes,
)
from strategies.feature_engineering import FeatureEngineer, FEATURE_COLUMNS, FORWARD_BARS


def load_history(symbols: list[str] | None = None, interval: str = "15m",
                 start: str = HISTORY_START, end: str | None = None,
                 source: str = DATA_SOURCE, days: int = 59) -> dict[str, pd.DataFrame]:
    """Load OHLCV history for each symbol. Missing symbols are skipped with a warning."""
    symbols = symbols or TRAINING_SYMBOLS
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            if source == "binance":
                from utils.binance_data import load_binance_history
                df = load_binance_history(sym, interval, start=start, end=end)
            elif source == "alpaca":
                from utils.data_fetcher import DataFetcher
                df = DataFetcher.get_alpaca_bars(sym, interval=interval, start=start, end=end)
            elif source == "yahoo":
                from utils.data_fetcher import DataFetcher
                df = DataFetcher(symbol=sym, interval=interval).get_historical_data(days=days)
            else:
                raise ValueError(f"Unknown data source: {source}")
        except FileNotFoundError as exc:
            print(f"  {sym}: {exc}")
            continue
        if df is None or df.empty:
            print(f"  {sym}: WARNING no data - skipping")
            continue
        if df.index.tz is None:
            df = df.tz_localize("UTC")
        out[sym] = df
        print(f"  {sym:8s} {len(df):>9,} bars  {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M}")
    if not out:
        raise RuntimeError("No data loaded for any symbol.")
    return out


def build_panel(dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Engineer features per symbol and stack into one (timestamp, symbol)-sorted panel."""
    return FeatureEngineer().prepare_multi_stock(dataframes)


def time_split(panel: pd.DataFrame, test_start: str, test_end: str | None = None,
               embargo_bars: int = EMBARGO_BARS, interval: str = "15m",
               test_symbols: list[str] | None = None,
               train_start: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split on calendar time, identically for every symbol.

    train: all symbols, train_start <= t < test_start - embargo, labelled rows only
    test : test_symbols, test_start <= t < test_end (all bars, incl. unlabelled tail,
           so the backtest sees every bar; drop NaN Target for classification metrics)

    The embargo must be >= FORWARD_BARS so no training label looks into the test window.
    """
    if embargo_bars < FORWARD_BARS:
        raise ValueError(f"embargo_bars ({embargo_bars}) must be >= FORWARD_BARS ({FORWARD_BARS})")
    t0 = pd.Timestamp(test_start, tz="UTC")
    cut = t0 - pd.Timedelta(minutes=interval_minutes(interval) * embargo_bars)
    idx = panel.index

    train_mask = (idx < cut) & panel["Target"].notna()
    if train_start is not None:
        train_mask &= idx >= pd.Timestamp(train_start, tz="UTC")
    test_mask = idx >= t0
    if test_end is not None:
        test_mask &= idx < pd.Timestamp(test_end, tz="UTC")
    if test_symbols is not None:
        test_mask &= panel["symbol"].isin(test_symbols)

    train, test = panel[train_mask], panel[test_mask]
    # Sanity check — would catch a regression of the old cross-symbol leak
    assert train.index.max() < t0, "training data overlaps the test period"
    return train, test


def labelled(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for rows that have a known Target."""
    d = df[df["Target"].notna()]
    return d[FEATURE_COLUMNS], d["Target"].astype(int)
