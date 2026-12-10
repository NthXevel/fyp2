"""
Experiment A′ — fixed 40 % volatility target with low turnover
(pre-registered in reports/experiments/EXPERIMENTS.md before running).

    A′1  sigma_hat = trailing 7-day volatility of 15m returns (annualised)
    A′2  sigma_hat = OLS forecast of next-7-day volatility from log(trailing vol) and log(E0 prob_up),
         fitted on past data only, refitted every 30 days
    weight = min(1, 0.40 / sigma_hat); rebalance if |dw| >= 0.20 and >= 7 days since the last rebalance.

Needs: python -m scripts.download_data ; python -m scripts.evaluate
Usage: python -m scripts.experiment_vol_target_v2
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.settings import STOCK_SYMBOL
from utils.binance_data import load_binance_history
from backtesting.weights import run_weights, performance, block_bootstrap_sharpe_diff
from scripts.evaluate import OOS_PATH
from scripts.experiment_vol_target import md_table, COST

OUT = "reports/experiments"
START, HOLDOUT = "2021-01-01", "2026-01-01"
TARGET_VOL, BAND, MIN_HOLD = 0.40, 0.20, 7
HORIZON_DAYS, REFIT_EVERY, MIN_PAIRS = 7, 30, 90
ANN = np.sqrt(96 * 365)


def ols_forecast(log_trail: pd.Series, log_prob: pd.Series) -> pd.Series:
    """
    Forecast of log(next-7-day vol) known at the close of each day, using only pairs whose
    outcome was already observed: pair j = (features at j, trailing vol at j+7) usable from day j+7.
    Falls back to the trailing volatility until MIN_PAIRS pairs exist.
    """
    y = log_trail.shift(-HORIZON_DAYS)                     # realised vol of days j+1..j+7
    X = pd.concat([pd.Series(1.0, index=log_trail.index), log_trail, log_prob], axis=1).to_numpy()
    yv = y.to_numpy()
    out = log_trail.copy()
    beta = None
    for i in range(len(log_trail)):
        last_pair = i - HORIZON_DAYS                       # pairs 0..i-7 have known outcomes at day i
        if last_pair + 1 >= MIN_PAIRS and (beta is None or i % REFIT_EVERY == 0):
            Xi, yi = X[: last_pair + 1], yv[: last_pair + 1]
            ok = ~np.isnan(Xi).any(1) & ~np.isnan(yi)
            beta = np.linalg.lstsq(Xi[ok], yi[ok], rcond=None)[0]
        if beta is not None and not np.isnan(X[i]).any():
            out.iloc[i] = X[i] @ beta
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(OOS_PATH):
        sys.exit(f"{OOS_PATH} missing — run `python -m scripts.evaluate` first.")
    bars = load_binance_history(STOCK_SYMBOL, start="2020-12-01")
    oos = pd.read_parquet(OOS_PATH)

    close_d = bars["close"].resample("1D").last()
    ret_d = close_d.pct_change()
    logret = np.log(bars["close"]).diff()
    trail = (logret.rolling(96 * 7).std() * ANN).resample("1D").last()
    prob = oos["p_xgb"].resample("1D").mean()

    days = ret_d.loc[START:].index
    ret = ret_d.loc[days]
    trail_d, prob_d = trail.loc[days], prob.loc[days]
    sig = {"A′1 fixed 40% target (trailing vol)": trail_d,
           "A′2 fixed 40% target (model forecast)": np.exp(ols_forecast(np.log(trail_d), np.log(prob_d)))}

    targets = {}
    for name, s in sig.items():
        w = (TARGET_VOL / s).clip(upper=1.0).shift(1)      # decided at close d, held on d+1
        w.iloc[0] = 1.0
        targets[name] = w
    runs = {name: run_weights(ret, t, COST, band=BAND, min_hold=MIN_HOLD) for name, t in targets.items()}
    runs["Buy & hold"] = run_weights(ret, pd.Series(1.0, index=days), COST)

    dev = days < pd.Timestamp(HOLDOUT, tz="UTC")
    a1, a2 = list(sig)
    const_w = float(runs[a1]["weight"][dev].mean())
    const_name = f"Constant {const_w:.0%} exposure"
    runs[const_name] = run_weights(ret, pd.Series(const_w, index=days), COST, band=BAND, min_hold=MIN_HOLD)

    rows, prets = [], {}
    for period, mask in (("dev 2021-2025", dev), ("hold-out 2026", ~dev)):
        for name, res in runs.items():
            sub = res[mask]
            eq = sub["equity"] / res["equity"].shift(1).fillna(1.0)[mask].iloc[0]
            rows.append({"period": period, "strategy": name,
                         **performance(eq, weight=sub["weight"], traded=sub["traded"])})
            prets[(period, name)] = eq.pct_change().fillna(eq.iloc[0] - 1)
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/Ap_vol_target_results.csv", index=False)

    boot = {p: {"A′1 - constant": block_bootstrap_sharpe_diff(prets[(p, a1)], prets[(p, const_name)]),
                "A′1 - buy & hold": block_bootstrap_sharpe_diff(prets[(p, a1)], prets[(p, "Buy & hold")]),
                "A′2 - A′1": block_bootstrap_sharpe_diff(prets[(p, a2)], prets[(p, a1)])}
            for p in ("dev 2021-2025", "hold-out 2026")}
    with open(f"{OUT}/Ap_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(boot, f, indent=2, ensure_ascii=False)

    d = table[table["period"] == "dev 2021-2025"].set_index("strategy")
    dd_gain = d.loc[a1, "max_drawdown"] - d.loc["Buy & hold", "max_drawdown"]
    crit = {
        "A′1 Sharpe above constant exposure, 90% CI > 0": bool(boot["dev 2021-2025"]["A′1 - constant"]["ci90_low"] > 0),
        f"A′1 max drawdown >= 10 pp smaller than buy & hold (got {dd_gain * 100:+.1f} pp)": bool(dd_gain >= 0.10),
        "Secondary: A′2 − A′1 Sharpe, 90% CI > 0 (model adds value)": bool(boot["dev 2021-2025"]["A′2 - A′1"]["ci90_low"] > 0),
    }

    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    colors = {"Buy & hold": "#2ca02c", a1: "#1f77b4", a2: "#ff7f0e", const_name: "#7f7f7f"}
    for name, res in runs.items():
        ax1.plot(res.index, res["equity"], label=name, color=colors.get(name), lw=2 if name == a1 else 1.2)
    ax1.set_yscale("log"); ax1.axhline(1, color="grey", lw=0.6, ls="--")
    ax1.axvspan(pd.Timestamp(HOLDOUT, tz="UTC"), days[-1], color="#f2f2f2", zorder=0)
    ax1.set_ylabel("Growth of $1 (log)"); ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.set_title(f"Experiment A′: 40% volatility target (after {COST:.2%} per-side costs; shaded = hold-out)")
    ax2.plot(runs[a1].index, runs[a1]["weight"], color="#1f77b4", lw=0.9, label="A′1 exposure")
    ax2.plot(runs[a2].index, runs[a2]["weight"], color="#ff7f0e", lw=0.7, alpha=0.7, label="A′2 exposure")
    ax2.set_ylabel("BTC exposure"); ax2.set_ylim(0, 1.05); ax2.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/Ap_vol_target.png"); plt.close(fig)

    def bl(p, k):
        b = boot[p][k]
        return f"{b['diff']:+.2f} (90% CI {b['ci90_low']:+.2f} to {b['ci90_high']:+.2f})"

    md = ["# Experiment A′ — fixed 40 % volatility target\n",
          "*Generated by `python -m scripts.experiment_vol_target_v2`. Design: see [EXPERIMENTS.md](EXPERIMENTS.md).*\n",
          f"BTC/USD daily, costs {COST:.2%} per side, rebalance band {BAND:.0%}, minimum {MIN_HOLD} days between rebalances.\n"]
    for p in ("dev 2021-2025", "hold-out 2026"):
        md += [f"\n## {p}\n", md_table(table[table["period"] == p]), "\n", "Sharpe differences (block bootstrap):",
               *[f"- {k}: {bl(p, k)}" for k in boot[p]], ""]
    md += ["\n## Pre-registered criteria (dev period)\n", *[f"- {'✅' if ok else '❌'} {k}" for k, ok in crit.items()],
           "\n![Experiment A′](Ap_vol_target.png)\n"]
    with open(f"{OUT}/Ap_vol_target.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
