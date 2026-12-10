"""
Data Downloader.

Default (research / training data):
    Downloads years of 15m bars from Binance public data
    (https://data.binance.vision, free, no API key) and caches them as
    Parquet in data/binance/.

Legacy (live dashboard data):
    --source yahoo downloads the last ~60 days from Yahoo Finance and
    upserts them into PostgreSQL (requires DATABASE_URL).

Usage:
    python -m scripts.download_data                               # all TRAINING_SYMBOLS from HISTORY_START
    python -m scripts.download_data --symbols BTC/USD ETH/USD     # selected symbols
    python -m scripts.download_data --start 2021-01-01            # custom start date
    python -m scripts.download_data --source yahoo --days 59      # legacy Yahoo -> PostgreSQL
"""

import argparse
import os
import sys
from datetime import datetime, timedelta

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from config.settings import (
    TRAINING_SYMBOLS, TRAINING_INTERVALS, TRAINING_DAYS, TRAINING_DAYS_15M,
    HISTORY_START, DATA_DIR, yahoo_symbol,
)


# ── Binance (default) ────────────────────────────────────────────────

def download_binance(symbols: list[str], interval: str, start: str, end: str | None) -> None:
    from utils.binance_data import download_binance_klines, fill_missing_bars, save_cache

    for symbol in symbols:
        print(f"\n--- {symbol} ({interval}) from {start} ---")
        df = download_binance_klines(symbol, interval=interval, start=start, end=end)
        df, filled = fill_missing_bars(df, interval)
        path = save_cache(df, symbol, interval)
        print(f"  [OK] {len(df):,} bars  {df.index[0]} -> {df.index[-1]}  "
              f"(filled {filled} missing bars) -> {path}")


# ── Yahoo -> PostgreSQL (legacy) ─────────────────────────────────────

def download_stock_data(symbol: str, days: int = 365, interval: str = "1d") -> pd.DataFrame | None:
    """Download recent OHLCV data for a symbol from Yahoo Finance."""
    import yfinance as yf

    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    yf_sym = yahoo_symbol(symbol)  # BTC/USD -> BTC-USD for Yahoo
    print(f"Downloading {symbol} ({yf_sym}) | interval={interval} | "
          f"{start_date:%Y-%m-%d} -> {end_date:%Y-%m-%d} ...")
    try:
        df = yf.download(yf_sym, start=start_date, end=end_date,
                         interval=interval, progress=False)
        if df is None or df.empty:
            print(f"  [!] No data returned for {symbol}.")
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={
            "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
        })
        keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep]
        df.index.name = "date"
        print(f"  [OK] {len(df)} rows fetched for {symbol}.")
        return df
    except Exception as exc:
        print(f"  [ERROR] Failed to download {symbol}: {exc}")
        return None


def download_yahoo_to_db(symbols: list[str], intervals: list[str], days: int | None) -> None:
    from utils.db_connector import init_database, upsert_market_data

    init_database()
    total_rows = 0
    for interval in intervals:
        lookback = days or (TRAINING_DAYS_15M if interval == "15m" else TRAINING_DAYS)
        print(f"--- interval={interval}  days={lookback} ---")
        for symbol in symbols:
            df = download_stock_data(symbol, days=lookback, interval=interval)
            if df is not None:
                rows = upsert_market_data(df, symbol=symbol, timeframe=interval, source="yahoo")
                print(f"  -> Upserted {rows} row(s) into market_data")
                total_rows += rows
    print(f"Done! {total_rows} row(s) written to PostgreSQL market_data.")


def main():
    parser = argparse.ArgumentParser(description="Download historical market data.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--symbol", type=str, default=None, help="Single symbol, e.g. BTC/USD")
    group.add_argument("--symbols", nargs="+", type=str, default=None, help="Several symbols")
    parser.add_argument("--source", choices=["binance", "yahoo"], default="binance",
                        help="binance = multi-year Parquet cache (default); yahoo = last ~60 days into PostgreSQL")
    parser.add_argument("--interval", type=str, default=None, help="Bar interval (default: 15m)")
    parser.add_argument("--start", type=str, default=HISTORY_START, help="Binance: first date to download")
    parser.add_argument("--end", type=str, default=None, help="Binance: last date (default: today)")
    parser.add_argument("--days", type=int, default=None, help="Yahoo: days of history")
    args = parser.parse_args()

    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    elif args.symbol:
        symbols = [args.symbol.upper()]
    else:
        symbols = [s.upper() for s in TRAINING_SYMBOLS]

    print(f"\n{'=' * 55}")
    print(f"Data Downloader ({args.source.upper()})")
    print(f"Symbols : {', '.join(symbols)}")
    print(f"{'=' * 55}")

    if args.source == "binance":
        download_binance(symbols, args.interval or "15m", args.start, args.end)
        print(f"\nCached in {DATA_DIR}/")
    else:
        intervals = [args.interval] if args.interval else TRAINING_INTERVALS
        download_yahoo_to_db(symbols, intervals, args.days)


if __name__ == "__main__":
    main()
