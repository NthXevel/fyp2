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


def _feature_names(short, long, ret_lags, ema_spans, tbr_short, add_hour):
    taker = ["tbr", f"tbr_mean_{tbr_short}", f"tbr_z_{long}"]
    names = [f"ret_{k}n" for k in ret_lags] + [f"vol_{short}", f"vol_{long}", "vol_ratio"]
    names += [f"ema{s}_dist" for s in ema_spans] + ["rsi_14", *taker, f"volume_z_{long}"]
    names += (["hour"] if add_hour else []) + ["dow"]
    return names, taker


# 4-hour configuration (experiment B)
CFG_4H = dict(short=6, long=42, ret_lags=(1, 3, 6, 42), ema_spans=(12, 42), tbr_short=6, add_hour=True)
FEATURES_4H, TAKER_FEATURES = _feature_names(**CFG_4H)

# Daily configuration (experiment B′)
CFG_1D = dict(short=10, long=60, ret_lags=(1, 5, 20, 60), ema_spans=(20, 60), tbr_short=5, add_hour=False)
FEATURES_1D, TAKER_FEATURES_1D = _feature_names(**CFG_1D)
HORIZON_1D, VOL_WINDOW_1D, SUB_BARS_1D = 10, 60, 96


def resample_bars(df15: pd.DataFrame, rule: str, sub_bars: int) -> pd.DataFrame:
    """Aggregate 15m bars into complete bars of `rule` (index = bar open, UTC)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "taker_buy_base" in df15.columns:
        agg["taker_buy_base"] = "sum"
    out = df15.resample(rule).agg(agg)
    counts = df15["close"].resample(rule).count()
    return out[counts == sub_bars]


def resample_4h(df15: pd.DataFrame) -> pd.DataFrame:
    return resample_bars(df15, "4h", SUB_BARS)


def bar_features(df: pd.DataFrame, short: int, long: int, ret_lags, ema_spans,
                 tbr_short: int, add_hour: bool) -> pd.DataFrame:
    """Backward-looking, scale-free features at each bar close (returns in units of `long`-bar volatility)."""
    names, taker = _feature_names(short, long, ret_lags, ema_spans, tbr_short, add_hour)
    f = pd.DataFrame(index=df.index)
    logp = np.log(df["close"])
    lr = logp.diff()
    vol_l = lr.rolling(long).std()
    for k in ret_lags:
        f[f"ret_{k}n"] = (logp - logp.shift(k)) / (vol_l * np.sqrt(k))
    f[f"vol_{short}"] = lr.rolling(short).std()
    f[f"vol_{long}"] = vol_l
    f["vol_ratio"] = f[f"vol_{short}"] / vol_l
    for span in ema_spans:
        ema = df["close"].ewm(span=span, min_periods=span).mean()
        f[f"ema{span}_dist"] = (logp - np.log(ema)) / vol_l
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 1 - 1 / (1 + gain / loss)
    if "taker_buy_base" in df.columns:
        tbr = (df["taker_buy_base"] / df["volume"]).where(df["volume"] > 0)
        f[taker[0]] = tbr
        f[taker[1]] = tbr.rolling(tbr_short).mean()
        f[taker[2]] = (tbr - tbr.rolling(long).mean()) / tbr.rolling(long).std()
    else:
        for c in taker:
            f[c] = np.nan
    lv = np.log1p(df["volume"])
    f[f"volume_z_{long}"] = (lv - lv.rolling(long).mean()) / lv.rolling(long).std()
    if add_hour:
        f["hour"] = df.index.hour
    f["dow"] = df.index.day_of_week
    return f[names].replace([np.inf, -np.inf], np.nan)


def features_4h(df4: pd.DataFrame) -> pd.DataFrame:
    return bar_features(df4, **CFG_4H)


def triple_barrier_labels(df_bars: pd.DataFrame, df15: pd.DataFrame,
                          horizon: int = HORIZON, k: float = K,
                          vol_window: int = VOL_WINDOW, sub_bars: int = SUB_BARS) -> pd.DataFrame:
    """
    Label every bar. Returns columns:
        barrier  (b, in log-price), label (1/0/NaN), outcome (up/down/timeout/ambiguous/unknown)
    """
    lr = np.log(df_bars["close"]).diff()
    sigma = lr.rolling(vol_window).std()
    b = (k * sigma * np.sqrt(horizon)).to_numpy()
    close = df_bars["close"].to_numpy(float)
    up = close * np.exp(b)
    dn = close * np.exp(-b)

    # First 15m bar after each bar's close
    decision_time = df_bars.index + pd.Timedelta(minutes=15 * sub_bars)
    start = df15.index.searchsorted(decision_time)
    win = horizon * sub_bars
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    n15 = len(hi)

    label = np.full(len(df_bars), np.nan)
    outcome = np.full(len(df_bars), "unknown", dtype=object)
    complete = (start + win <= n15) & ~np.isnan(b)
    if complete.any():
        hw = sliding_window_view(hi, win)
        lw = sliding_window_view(lo, win)
        idx = np.flatnonzero(complete)
        never = win + 1
        first_up = np.full(len(idx), never)
        first_dn = np.full(len(idx), never)
        for c0 in range(0, len(idx), 2000):            # chunks keep memory small for long windows
            sl = slice(c0, c0 + 2000)
            ii = idx[sl]
            hit_up = hw[start[ii]] >= up[ii, None]
            hit_dn = lw[start[ii]] <= dn[ii, None]
            first_up[sl] = np.where(hit_up.any(1), hit_up.argmax(1), never)
            first_dn[sl] = np.where(hit_dn.any(1), hit_dn.argmax(1), never)
        res = np.where(first_up < first_dn, "up",
              np.where(first_dn < first_up, "down",
              np.where(first_up == never, "timeout", "ambiguous")))
        outcome[idx] = res
        label[idx] = np.where(res == "up", 1.0, np.where(res == "down", 0.0, np.nan))

    return pd.DataFrame({"barrier": b, "label": label, "outcome": outcome}, index=df_bars.index)


def build_panel(data15: dict[str, pd.DataFrame], rule: str = "4h") -> pd.DataFrame:
    """Features + labels for every symbol, stacked and sorted by (time, symbol)."""
    if rule == "4h":
        cfg, feats, lab_kw = CFG_4H, FEATURES_4H, dict(horizon=HORIZON, vol_window=VOL_WINDOW, sub_bars=SUB_BARS)
        sub = SUB_BARS
    elif rule == "1D":
        cfg, feats, lab_kw = CFG_1D, FEATURES_1D, dict(horizon=HORIZON_1D, vol_window=VOL_WINDOW_1D, sub_bars=SUB_BARS_1D)
        sub = SUB_BARS_1D
    else:
        raise ValueError(rule)
    frames = []
    for sym, df15 in data15.items():
        bars = resample_bars(df15, rule, sub)
        f = bar_features(bars, **cfg)
        lab = triple_barrier_labels(bars, df15, k=K, **lab_kw)
        frame = pd.concat([bars[["open", "high", "low", "close"]], f, lab], axis=1)
        frame["symbol"] = sym
        frames.append(frame.dropna(subset=feats))
    panel = pd.concat(frames).rename(columns={"label": "Target"})
    return panel.reset_index().sort_values(["date", "symbol"], kind="stable").set_index("date")


def build_4h_panel(data15: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return build_panel(data15, "4h")
