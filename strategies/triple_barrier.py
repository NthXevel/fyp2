"""
strategies/triple_barrier.py — 4-hour features and triple-barrier labels (experiment B).

Why a triple-barrier label?
    The original label ("+0.5 % within 45 min") is mostly a volatility label:
    in busy markets a +0.5 % move is simply more likely. Here the barriers are
    SYMMETRIC (±k·σ·√H in log-price) and SCALED by recent volatility σ, so a
    busy market makes BOTH barriers further away. The label only asks which
    side is hit first — direction, not activity.

    At the close of 4h bar t:
        σ  = std of 4h log returns over the last VOL_WINDOW bars
        b  = K · σ · √HORIZON
        upper = close·e^b, lower = close·e^-b
        label = 1 if the upper barrier is touched first, 0 if the lower is,
                NaN if neither within HORIZON bars (timeout), if both are
                touched in the same 15m bar (ambiguous), or if the future is
                not known yet.
    Touches are checked on 15m highs/lows for precision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

HORIZON = 6          # 4h bars → 24 h
VOL_WINDOW = 42      # 4h bars → 7 days
K = 1.0
SUB_BARS = 16        # 15m bars per 4h bar

TAKER_FEATURES = ["tbr", "tbr_mean_6", "tbr_z_42"]
FEATURES_4H = [
    "ret_1n", "ret_3n", "ret_6n", "ret_42n",
    "vol_6", "vol_42", "vol_ratio",
    "ema12_dist", "ema42_dist", "rsi_14",
    *TAKER_FEATURES,
    "volume_z_42", "hour", "dow",
]


def resample_4h(df15: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15m bars into complete 4h bars (index = bar open, UTC)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "taker_buy_base" in df15.columns:
        agg["taker_buy_base"] = "sum"
    out = df15.resample("4h").agg(agg)
    counts = df15["close"].resample("4h").count()
    return out[counts == SUB_BARS]


def features_4h(df4: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking, scale-free features at each 4h bar close."""
    f = pd.DataFrame(index=df4.index)
    logp = np.log(df4["close"])
    lr = logp.diff()
    vol42 = lr.rolling(VOL_WINDOW).std()
    for k in (1, 3, 6, 42):
        f[f"ret_{k}n"] = (logp - logp.shift(k)) / (vol42 * np.sqrt(k))
    f["vol_6"] = lr.rolling(6).std()
    f["vol_42"] = vol42
    f["vol_ratio"] = f["vol_6"] / vol42
    for span in (12, 42):
        ema = df4["close"].ewm(span=span, min_periods=span).mean()
        f[f"ema{span}_dist"] = (logp - np.log(ema)) / vol42
    delta = df4["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 1 - 1 / (1 + gain / loss)
    if "taker_buy_base" in df4.columns:
        tbr = (df4["taker_buy_base"] / df4["volume"]).where(df4["volume"] > 0)
        f["tbr"] = tbr
        f["tbr_mean_6"] = tbr.rolling(6).mean()
        f["tbr_z_42"] = (tbr - tbr.rolling(42).mean()) / tbr.rolling(42).std()
    else:
        for c in TAKER_FEATURES:
            f[c] = np.nan
    lv = np.log1p(df4["volume"])
    f["volume_z_42"] = (lv - lv.rolling(42).mean()) / lv.rolling(42).std()
    f["hour"] = df4.index.hour
    f["dow"] = df4.index.day_of_week
    return f.replace([np.inf, -np.inf], np.nan)


def triple_barrier_labels(df4: pd.DataFrame, df15: pd.DataFrame,
                          horizon: int = HORIZON, k: float = K,
                          vol_window: int = VOL_WINDOW) -> pd.DataFrame:
    """
    Label every 4h bar. Returns columns:
        barrier  (b, in log-price), label (1/0/NaN), outcome (up/down/timeout/ambiguous/unknown)
    """
    lr = np.log(df4["close"]).diff()
    sigma = lr.rolling(vol_window).std()
    b = (k * sigma * np.sqrt(horizon)).to_numpy()
    close = df4["close"].to_numpy(float)
    up = close * np.exp(b)
    dn = close * np.exp(-b)

    # First 15m bar after each 4h bar's close
    decision_time = df4.index + pd.Timedelta(hours=4)
    start = df15.index.searchsorted(decision_time)
    win = horizon * SUB_BARS
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    n15 = len(hi)

    label = np.full(len(df4), np.nan)
    outcome = np.full(len(df4), "unknown", dtype=object)
    complete = (start + win <= n15) & ~np.isnan(b)
    if complete.any():
        hw = sliding_window_view(hi, win)
        lw = sliding_window_view(lo, win)
        idx = np.flatnonzero(complete)
        H, L = hw[start[idx]], lw[start[idx]]
        hit_up = H >= up[idx, None]
        hit_dn = L <= dn[idx, None]
        never = win + 1
        first_up = np.where(hit_up.any(1), hit_up.argmax(1), never)
        first_dn = np.where(hit_dn.any(1), hit_dn.argmax(1), never)
        res = np.where(first_up < first_dn, "up",
              np.where(first_dn < first_up, "down",
              np.where(first_up == never, "timeout", "ambiguous")))
        outcome[idx] = res
        label[idx] = np.where(res == "up", 1.0, np.where(res == "down", 0.0, np.nan))

    return pd.DataFrame({"barrier": b, "label": label, "outcome": outcome}, index=df4.index)


def build_4h_panel(data15: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Features + labels for every symbol, stacked and sorted by (time, symbol)."""
    frames = []
    for sym, df15 in data15.items():
        df4 = resample_4h(df15)
        f = features_4h(df4)
        lab = triple_barrier_labels(df4, df15)
        frame = pd.concat([df4[["open", "high", "low", "close"]], f, lab], axis=1)
        frame["symbol"] = sym
        frames.append(frame.dropna(subset=FEATURES_4H))
    panel = pd.concat(frames)
    panel = panel.rename(columns={"label": "Target"})
    return (panel.reset_index().sort_values(["date", "symbol"], kind="stable").set_index("date"))
