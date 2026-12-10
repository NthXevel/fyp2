"""
backtesting/weights.py — Backtest for strategies that hold a FRACTION of equity
(0 = cash, 1 = fully invested) instead of discrete entries/exits.

Used by the volatility-targeting experiment. Conventions:
* `target[d]` is decided with information up to the close of day d-1 and is
  the exposure wanted for day d (the caller shifts signals accordingly).
* Holdings drift with the price during the day; rebalancing back to the
  target costs `cost_per_side` on the traded notional, and only happens
  when the gap is at least `band` (to avoid paying fees for tiny trades).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_weights(returns: pd.Series, target: pd.Series, cost_per_side: float,
                band: float = 0.0, min_hold: int = 0) -> pd.DataFrame:
    """
    Args:
        returns: per-period asset returns (e.g. daily close-to-close).
        target:  desired exposure for each period, same index, in [0, 1].
        cost_per_side: fee + slippage as a fraction of traded notional.
        band:    minimum |target - current| that triggers a rebalance.
        min_hold: minimum number of periods between two rebalances (first trade exempt).

    Returns DataFrame with columns: equity, weight (held during the period),
    traded (notional / equity), cost.
    """
    r = returns.to_numpy(float)
    t = np.clip(target.reindex(returns.index).to_numpy(float), 0.0, 1.0)
    n = len(r)
    equity = np.empty(n)
    held = np.empty(n)
    traded = np.zeros(n)
    costs = np.zeros(n)

    eq, w = 1.0, 0.0                     # start in cash
    last_trade = -10**9
    for i in range(n):
        if np.isnan(t[i]):
            want = w
        else:
            want = t[i]
        first = i == 0 and want != w
        if first or (abs(want - w) >= band and want != w and i - last_trade >= min_hold):
            last_trade = i
            trade = abs(want - w)
            costs[i] = trade * cost_per_side
            eq *= 1.0 - costs[i]
            traded[i] = trade
            w = want
        held[i] = w
        eq *= 1.0 + w * r[i]
        equity[i] = eq
        # exposure drifts with the price move
        w = w * (1.0 + r[i]) / (1.0 + w * r[i]) if (1.0 + w * r[i]) != 0 else 0.0

    return pd.DataFrame({"equity": equity, "weight": held, "traded": traded, "cost": costs},
                        index=returns.index)


def performance(equity: pd.Series, periods_per_year: int = 365, weight: pd.Series | None = None,
                traded: pd.Series | None = None) -> dict:
    """Return / risk metrics from an equity curve (starting value = equity before the first period)."""
    rets = equity.pct_change()
    rets.iloc[0] = equity.iloc[0] - 1.0 if equity.iloc[0] != 0 else 0.0
    years = len(equity) / periods_per_year
    total = equity.iloc[-1] / 1.0 - 1.0
    dd = equity / equity.cummax().clip(lower=1.0) - 1.0
    sd = rets.std()
    out = {
        "total_return": float(total),
        "cagr": float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else float("nan"),
        "ann_volatility": float(sd * np.sqrt(periods_per_year)),
        "sharpe": float(np.sqrt(periods_per_year) * rets.mean() / sd) if sd > 0 else 0.0,
        "max_drawdown": float(dd.min()),
    }
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else float("nan")
    if weight is not None:
        out["avg_exposure"] = float(weight.mean())
    if traded is not None:
        out["rebalances"] = int((traded > 0).sum())
        out["turnover_per_year"] = float(traded.sum() / years) if years > 0 else float("nan")
    return out


def sharpe(r: np.ndarray, periods_per_year: int = 365) -> float:
    sd = r.std(ddof=1)
    return float(np.sqrt(periods_per_year) * r.mean() / sd) if sd > 0 else 0.0


def block_bootstrap_sharpe_diff(r_a: pd.Series, r_b: pd.Series, n_boot: int = 2000,
                                mean_block: int = 20, seed: int = 0,
                                periods_per_year: int = 365) -> dict:
    """
    Stationary block bootstrap (Politis & Romano) of Sharpe(a) - Sharpe(b) on PAIRED returns.
    Blocks keep volatility clustering intact; pairing keeps the two strategies' common market moves.
    """
    a, b = r_a.to_numpy(float), r_b.to_numpy(float)
    n = len(a)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for j in range(n):
            if j > 0 and rng.random() < p:
                i = rng.integers(n)
            idx[j] = i
            i = (i + 1) % n
        diffs[k] = sharpe(a[idx], periods_per_year) - sharpe(b[idx], periods_per_year)
    point = sharpe(a, periods_per_year) - sharpe(b, periods_per_year)
    lo, hi = np.percentile(diffs, [5, 95])
    return {"diff": point, "ci90_low": float(lo), "ci90_high": float(hi),
            "p_le_0": float((diffs <= 0).mean())}
