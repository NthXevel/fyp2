"""
utils/binance_data.py — Multi-year OHLCV history from Binance public data.

Binance publishes every spot kline as free monthly / daily ZIP files at
https://data.binance.vision (no API key, no rate limit). Each file ships
with a SHA-256 checksum, which we verify.

Notes on the file format:
    * No header row. Columns: open_time, open, high, low, close, volume,
      close_time, quote_volume, trades, taker_buy_base, taker_buy_quote, ignore
    * From 2025-01-01 onward the timestamps are in MICROseconds instead of
      milliseconds — `parse_kline_csv` handles both.

The merged history for each symbol is cached as Parquet in DATA_DIR
(git-ignored; re-create it with `python -m scripts.download_data`).
"""
from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests

from config.settings import DATA_DIR, binance_symbol, interval_minutes, safe_filename

BASE_URL = "https://data.binance.vision/data/spot"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
]
OHLCV = ["open", "high", "low", "close", "volume"]


# ── Parsing ──────────────────────────────────────────────────────────

def _to_datetime_utc(ts: pd.Series) -> pd.DatetimeIndex:
    """Convert Binance open_time (ms before 2025, µs from 2025) to UTC timestamps."""
    ts = ts.astype("int64")
    # Anything above 1e14 is microseconds (ms values stay ~1.7e12 until year 5000).
    micros = np.where(ts > 10**14, ts, ts * 1000)
    return pd.DatetimeIndex(pd.to_datetime(micros, unit="us", utc=True), name="date")


def parse_kline_csv(raw: bytes | str) -> pd.DataFrame:
    """Parse one Binance kline CSV (bytes or text) into an OHLCV DataFrame."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    df = pd.read_csv(io.StringIO(raw), header=None, names=KLINE_COLUMNS)
    # Some files may carry a header row — drop anything non-numeric.
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    out = df[OHLCV].apply(pd.to_numeric, errors="coerce")
    # Order-flow columns: how much volume came from aggressive (taker) buyers
    for col in ("trades", "quote_volume", "taker_buy_base"):
        out[col] = pd.to_numeric(df[col], errors="coerce")
    out.index = _to_datetime_utc(df["open_time"])
    return out


# ── Downloading ──────────────────────────────────────────────────────

def _month_starts(start: date, end: date) -> list[date]:
    months, cur = [], date(start.year, start.month, 1)
    while cur <= end:
        months.append(cur)
        cur = date(cur.year + (cur.month // 12), cur.month % 12 + 1, 1)
    return months


def _fetch(url: str, session: requests.Session, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def _download_zip(url: str, session: requests.Session, verify: bool = True) -> pd.DataFrame | None:
    blob = _fetch(url, session)
    if blob is None:
        return None
    if verify:
        checksum = _fetch(url + ".CHECKSUM", session)
        if checksum:
            expected = checksum.decode().split()[0].strip().lower()
            actual = hashlib.sha256(blob).hexdigest()
            if expected != actual:
                raise ValueError(f"Checksum mismatch for {url}")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        return parse_kline_csv(zf.read(name))


def download_binance_klines(
    symbol: str,
    interval: str = "15m",
    start: str | date = "2019-01-01",
    end: str | date | None = None,
    include_current_month: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Download OHLCV bars for `symbol` (e.g. 'BTC/USD') between start and end.

    Uses monthly files for completed months and daily files for the
    current month. Months before the pair was listed are skipped.
    """
    pair = binance_symbol(symbol)
    start_d = pd.Timestamp(start).date()
    today = datetime.now(timezone.utc).date()
    end_d = pd.Timestamp(end).date() if end is not None else today
    current_month = date(today.year, today.month, 1)

    frames: list[pd.DataFrame] = []
    with requests.Session() as session:
        for m in _month_starts(start_d, end_d):
            if m >= current_month:
                continue  # handled below with daily files
            tag = f"{m.year}-{m.month:02d}"
            url = f"{BASE_URL}/monthly/klines/{pair}/{interval}/{pair}-{interval}-{tag}.zip"
            df = _download_zip(url, session)
            if df is not None:
                frames.append(df)
                if verbose:
                    print(f"  {pair} {tag}: {len(df):5d} bars")

        if include_current_month and end_d >= current_month:
            day = max(current_month, start_d)
            while day < min(end_d, today):
                tag = day.isoformat()
                url = f"{BASE_URL}/daily/klines/{pair}/{interval}/{pair}-{interval}-{tag}.zip"
                df = _download_zip(url, session)
                if df is not None:
                    frames.append(df)
                day = day + pd.Timedelta(days=1)
            if verbose:
                print(f"  {pair} {current_month:%Y-%m}: daily files up to {min(end_d, today)}")

    if not frames:
        raise RuntimeError(f"No Binance data found for {pair} {interval}")

    data = pd.concat(frames).sort_index()
    data = data[~data.index.duplicated(keep="last")]
    return data


def fill_missing_bars(df: pd.DataFrame, interval: str = "15m") -> tuple[pd.DataFrame, int]:
    """
    Reindex onto a regular time grid. Exchange outages leave holes; rolling
    indicators count rows, so a hole would silently stretch the window.
    Missing bars become flat bars at the previous close with zero volume.

    Returns (filled_df, number_of_bars_inserted).
    """
    freq = f"{interval_minutes(interval)}min"
    grid = pd.date_range(df.index[0], df.index[-1], freq=freq, tz=df.index.tz, name="date")
    missing = len(grid) - len(df)
    if missing <= 0:
        return df, 0
    out = df.reindex(grid)
    prev_close = out["close"].ffill()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].fillna(prev_close)
    for col in ("volume", "trades", "quote_volume", "taker_buy_base"):
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    return out, missing


# ── Local cache ──────────────────────────────────────────────────────

def cache_path(symbol: str, interval: str = "15m", data_dir: str = DATA_DIR) -> str:
    return os.path.join(data_dir, f"{safe_filename(binance_symbol(symbol))}_{interval}.parquet")


def save_cache(df: pd.DataFrame, symbol: str, interval: str = "15m", data_dir: str = DATA_DIR) -> str:
    os.makedirs(data_dir, exist_ok=True)
    path = cache_path(symbol, interval, data_dir)
    df.to_parquet(path)
    return path


def load_binance_history(
    symbol: str,
    interval: str = "15m",
    start: str | None = None,
    end: str | None = None,
    data_dir: str = DATA_DIR,
) -> pd.DataFrame:
    """Load cached bars for `symbol`; raise a helpful error if not downloaded yet."""
    path = cache_path(symbol, interval, data_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download it first with:\n"
            f"    python -m scripts.download_data --symbols {symbol}"
        )
    df = pd.read_parquet(path)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        df = df[df.index < pd.Timestamp(end, tz="UTC")]
    return df
