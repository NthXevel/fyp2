"""
Feature engineering module for preparing data for XGBoost

All features are **stationary** (relative / normalised) so that tree
splits remain valid across different price regimes and across assets.
Every feature at bar t uses only bars <= t (no look-ahead); this is
checked by tests/test_features.py.

Feature groups:
    Price-action : Return, EMA_10, EMA_20, Volatility_14,
                   Return_Lag_1, Return_Lag_3
    Momentum     : RSI_14 (z-scored RSI), MACD_Hist, MACD_Line_Norm (price-normalised)

Target:
    forward return over the next FORWARD_BARS bars > TARGET_THRESHOLD → 1, else 0.
    The last FORWARD_BARS rows have no known future, so their target is NaN
    (they are dropped from training instead of being mislabelled as 0).

Supports single-symbol and multi-symbol training.  When multiple symbols
are used, a 'symbol' column is carried through but NOT included as a
model feature — it's only used for splitting / tracking.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

# How many bars ahead the target looks & minimum move to count as "up"
FORWARD_BARS = 3
TARGET_THRESHOLD = 0.005     # 0.5 %
MACRO_SMA_WINDOW_BARS = 16   # 4h SMA on 15m bars (trend filter, not a model feature)

# The exact feature columns used for training / prediction
FEATURE_COLUMNS = [
    # Price-action (stationary)
    'Return', 'EMA_10', 'EMA_20',
    'Volatility_14', 'Return_Lag_1', 'Return_Lag_3',
    # Momentum (normalised)
    'RSI_14', 'MACD_Hist', 'MACD_Line_Norm',
]


def drop_incomplete_bar(df: pd.DataFrame, interval_minutes: int = 15,
                        now: datetime | None = None) -> pd.DataFrame:
    """
    Drop the last bar if it has not closed yet.

    Data providers (e.g. Yahoo) return the bar that is still forming as the
    last row. The model was trained on *closed* bars only, so predicting on
    a half-finished bar would feed it features it never saw in training.
    The index is assumed to hold bar OPEN times (UTC if tz-naive).
    """
    if df is None or df.empty:
        return df
    now = now or datetime.now(timezone.utc)
    last_open = pd.Timestamp(df.index[-1])
    if last_open.tzinfo is None:
        last_open = last_open.tz_localize('UTC')
    bar_close = last_open + pd.Timedelta(minutes=interval_minutes)
    if bar_close > pd.Timestamp(now).tz_convert('UTC'):
        return df.iloc[:-1]
    return df


class FeatureEngineer:
    def __init__(self):
        self.feature_cols = FEATURE_COLUMNS

    def create_features(self, df, symbol: str | None = None):
        df = df.copy()

        if symbol is not None:
            df['symbol'] = symbol

        close = df['close']

        # ── Return ───────────────────────────────────────────────────
        df['Return'] = close.pct_change()

        # ── EMA 10 & 20 (relative distance from price) ──────────────
        # min_periods = span so the first, still-warming-up values are NaN
        df['EMA_10'] = (close / close.ewm(span=10, min_periods=10).mean()) - 1
        df['EMA_20'] = (close / close.ewm(span=20, min_periods=20).mean()) - 1

        # ── RSI 14 (normalised as a rolling z-score) ────────────────
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        raw_rsi = 100 - (100 / (1 + rs))
        df['RSI_14'] = (raw_rsi - raw_rsi.rolling(14).mean()) / raw_rsi.rolling(14).std()

        # ── MACD (normalised by price so it scales across assets) ────
        ema_12 = close.ewm(span=12, min_periods=12).mean()
        ema_26 = close.ewm(span=26, min_periods=26).mean()
        macd_line = ema_12 - ema_26
        macd_signal = macd_line.ewm(span=9, min_periods=9).mean()
        df['MACD_Hist'] = (macd_line - macd_signal) / close
        df['MACD_Line_Norm'] = macd_line / close

        # ── Volatility (14-period rolling std of returns) ───────────
        df['Volatility_14'] = df['Return'].rolling(window=14).std()

        # ── Lagged returns ──────────────────────────────────────────
        df['Return_Lag_1'] = df['Return'].shift(1)
        df['Return_Lag_3'] = df['Return'].shift(3)

        # Flat stretches (e.g. filled exchange outages) can produce 0/0
        df[self.feature_cols] = df[self.feature_cols].replace([np.inf, -np.inf], np.nan)

        # ── Macro trend filter helper (not used as model feature) ───
        # 4-hour SMA derived from 15m bars for high-timeframe trend gating.
        df['Macro_SMA_4H'] = close.rolling(window=MACRO_SMA_WINDOW_BARS).mean()

        # ── Target ──────────────────────────────────────────────────
        # Predict whether price will be up more than TARGET_THRESHOLD over
        # the next FORWARD_BARS bars (a move large enough to beat fees).
        future_return = (close.shift(-FORWARD_BARS) / close) - 1
        df['Future_Return'] = future_return
        df['Target'] = (future_return > TARGET_THRESHOLD).astype(float)
        df.loc[future_return.isna(), 'Target'] = np.nan   # unknown future → no label

        return df

    def prepare_training_data(self, df):
        """
        Prepare data for XGBoost training by removing NaN values.

        Returns:
            tuple: (X, y, feature_cols)
        """
        df = df.dropna(subset=self.feature_cols + ['Target'])
        X = df[self.feature_cols]
        y = df['Target'].astype(int)
        return X, y, self.feature_cols

    def prepare_multi_stock(self, dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Build features for multiple symbols and stack them into one panel.
        Features are computed PER SYMBOL so indicators don't bleed across
        tickers. Rows are sorted by (timestamp, symbol).

        Returns:
            pd.DataFrame with a DatetimeIndex, a 'symbol' column, the
            feature columns, 'Target' and OHLC columns.
        """
        frames = []
        for symbol, df in dataframes.items():
            featured = self.create_features(df, symbol=symbol)
            frames.append(featured.dropna(subset=self.feature_cols))
        panel = pd.concat(frames)
        panel = (panel.reset_index()
                      .sort_values([panel.index.name or 'index', 'symbol'], kind='stable')
                      .set_index(panel.index.name or 'index'))
        return panel
