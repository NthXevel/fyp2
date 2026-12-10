"""
Configuration module for loading environment variables and settings.

Supports both .env files (local) and Streamlit secrets (Community Cloud).
Every value below can be overridden with an environment variable of the
same name.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Read from env vars first, then fall back to st.secrets (Streamlit Cloud)."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        # Use bracket access with KeyError fallback; .get() is unreliable
        # on some Streamlit versions / when secrets file is missing.
        try:
            return st.secrets[key]
        except KeyError:
            return default
    except Exception:
        return default


# ── Performance Targets ──────────────────────────────────────────────
# Accuracy is NOT used as a target: the label is imbalanced (~10-15 % positives),
# so "always predict 0" already scores ~85-90 % accuracy. ROC-AUC measures
# whether the model ranks up-moves above non-up-moves (0.5 = random).
TARGET_AUC = 0.55            # ≥ 0.55 out-of-sample ROC-AUC
TARGET_SHARPE = 0.5          # ≥ 0.5 annualised, after costs
TARGET_MAX_DRAWDOWN = 0.10   # ≤ 10 %

# Alpaca API Configuration
ALPACA_API_KEY = _get_secret('ALPACA_API_KEY')
ALPACA_SECRET_KEY = _get_secret('ALPACA_SECRET_KEY')
ALPACA_BASE_URL = _get_secret('ALPACA_BASE_URL', 'https://paper-api.alpaca.markets')

# Trading Configuration
STOCK_SYMBOL = _get_secret('STOCK_SYMBOL', 'BTC/USD')
INVESTMENT_AMOUNT = float(_get_secret('INVESTMENT_AMOUNT', '1000'))
MODEL_PATH = _get_secret('MODEL_PATH', 'models/saved/xgboost_model.pkl')

# ── Multi-symbol training ────────────────────────────────────────────
# The model learns general patterns across all these pairs.
# At inference time it still trades STOCK_SYMBOL.
# Use slash notation for crypto pairs (e.g. BTC/USD).
TRAINING_SYMBOLS = [
    s.strip() for s in
    _get_secret('TRAINING_SYMBOLS',
                'BTC/USD,ETH/USD,SOL/USD,BNB/USD,ADA/USD,XRP/USD').split(',')
]
TRAINING_INTERVALS = [s.strip() for s in _get_secret('TRAINING_INTERVALS', '15m').split(',')]
TRAINING_INTERVAL = _get_secret('TRAINING_INTERVAL', '15m')

# Research / training data (Binance public data, years of 15m history).
# Binance quotes in USDT; Alpaca trades in USD. The features are relative
# (returns, ratios, z-scores), so the tiny USDT/USD basis does not matter.
DATA_SOURCE = _get_secret('DATA_SOURCE', 'binance')
DATA_DIR = _get_secret('DATA_DIR', 'data/binance')
HISTORY_START = _get_secret('HISTORY_START', '2019-01-01')     # first bar used
TEST_START = _get_secret('TEST_START', '2025-01-01')           # hold-out starts here
# Bars purged between the end of training and the start of testing.
# Must be >= FORWARD_BARS (label horizon); 96 bars = 1 day for extra safety.
EMBARGO_BARS = int(_get_secret('EMBARGO_BARS', '96'))

# Legacy Yahoo settings (Yahoo only serves ~60 days of 15m bars).
# Used by the live bot / dashboard to fetch the most recent bars.
TRAINING_DAYS = int(_get_secret('TRAINING_DAYS', '59'))
TRAINING_DAYS_15M = int(_get_secret('TRAINING_DAYS_15M', '59'))

# Confidence-based position sizing
CONFIDENCE_THRESHOLD = float(_get_secret('CONFIDENCE_THRESHOLD', '0.55'))
MIN_PCT_ALLOCATION = float(_get_secret('MIN_PCT_ALLOCATION', '0.10'))   # 10% of equity
MAX_PCT_ALLOCATION = float(_get_secret('MAX_PCT_ALLOCATION', '0.95'))   # 95% of equity (leave 5% buffer)

# Risk management -- per-order stop-loss / take-profit (based on order value)
STOP_LOSS_PCT = float(_get_secret('STOP_LOSS_PCT', '0.02'))
TAKE_PROFIT_PCT = float(_get_secret('TAKE_PROFIT_PCT', '0.015'))

# Strategy rules shared by the live bot AND the backtest, so that the
# backtest simulates exactly what the bot does.
MIN_HOLD_BARS = int(_get_secret('MIN_HOLD_BARS', '8'))          # model SELL ignored for 8 bars after a BUY
USE_TREND_FILTER = _get_secret('USE_TREND_FILTER', 'true').lower() == 'true'  # only BUY above 4h SMA

# Execution costs used by the backtest.
# Alpaca crypto (tier 1) charges ~0.25 % taker / 0.15 % maker per side;
# the bot sends market orders, so the taker fee is the realistic default.
# Check the current fee schedule on Alpaca's website before relying on it.
TRANSACTION_COST = float(_get_secret('TRANSACTION_COST', '0.0025'))
SLIPPAGE_BPS = float(_get_secret('SLIPPAGE_BPS', '5'))
SPREAD_BPS = float(_get_secret('SPREAD_BPS', '2'))

# Data Configuration (live trading interval — used by run_bot / data_fetcher)
DATA_INTERVAL = _get_secret('DATA_INTERVAL', '15m')  # 15-minute bars
DATA_DAYS = int(_get_secret('DATA_DAYS', '59'))       # Yahoo allows max 60 days for 15m

# Model Training Parameters
LOOKBACK_PERIOD = 60  # Days of recent bars fetched for live feature warm-up
TEST_SIZE = 0.2       # Only used by the legacy fallback split
RANDOM_STATE = 42

# ── Interval helpers ─────────────────────────────────────────────────
_INTERVAL_MINUTES = {
    '1m': 1, '5m': 5, '15m': 15, '30m': 30,
    '1h': 60, '4h': 240, '1d': 1440,
}


def interval_minutes(interval: str) -> int:
    """Return the bar length in minutes for an interval string such as '15m'."""
    if interval not in _INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    return _INTERVAL_MINUTES[interval]


def bars_per_year(interval: str = '15m', crypto: bool = True) -> int:
    """
    Number of bars in one year, used to annualise the Sharpe ratio.

    Crypto trades 24/7/365 -> 15m bars: 96 * 365 = 35,040.
    US equities trade 6.5 h on 252 days -> 15m bars: 26 * 252 = 6,552.
    """
    minutes = interval_minutes(interval)
    if crypto:
        return int(365 * 24 * 60 / minutes)
    if minutes >= 1440:
        return 252
    return int(252 * 6.5 * 60 / minutes)


# ── Crypto helpers ────────────────────────────────────────────────────
def is_crypto(symbol: str) -> bool:
    """Return True if the symbol looks like a crypto pair (e.g. BTC/USD)."""
    return '/' in symbol or symbol.upper().endswith('USD') and '-' in symbol


def yahoo_symbol(symbol: str) -> str:
    return symbol.replace('/', '-')


def alpaca_symbol(symbol: str) -> str:
    if '-' in symbol and symbol.upper().endswith('USD'):
        return symbol.replace('-', '/')
    return symbol


def binance_symbol(symbol: str) -> str:
    """BTC/USD -> BTCUSDT (Binance spot pairs are quoted in USDT)."""
    base = symbol.upper().replace('-', '/').split('/')[0]
    return f"{base}USDT"


def safe_filename(symbol: str) -> str:
    """Return a filesystem-safe version of a symbol (strip / and -)."""
    return symbol.replace('/', '').replace('-', '')


XGB_PARAMS = {
    'max_depth': 4,
    'learning_rate': 0.03,
    'n_estimators': 300,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'tree_method': 'hist',
    'random_state': RANDOM_STATE,
}
