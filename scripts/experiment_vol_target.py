"""
Experiment A — volatility-targeted buy & hold (pre-registered in reports/experiments/EXPERIMENTS.md).

Hold BTC, but scale exposure down when a risk signal says volatility is high:
    A1  trailing 7-day realised volatility of 15m returns (no model)
    A2  daily mean of the walk-forward XGBoost prob_up (the E0 model's real skill)
    weight(d+1) = min(1, median(signal before d) / signal(d)), rebalanced daily if the gap >= 10 pp.
Controls: buy & hold, and a constant exposure equal to A2's average dev-period weight.

Needs:  python -m scripts.download_data   and   python -m scripts.evaluate   (for the OOS predictions)
Usage:  python -m scripts.experiment_vol_target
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

from config.settings import STOCK_SYMBOL, TRANSACTION_COST, SLIPPAGE_BPS, SPREAD_BPS
from utils.binance_data import load_binance_history
from backtesting.weights import run_weights, performance, block_bootstrap_sharpe_diff
from scripts.evaluate import OOS_PATH

OUT = "reports/experiments"
START, HOLDOUT = "2021-01-01", "2026-01-01"
WARMUP_DAYS = 30
BAND = 0.10
COST = TRANSACTION_COST + (SLIPPAGE_BPS + SPREAD_BPS / 2) / 10_000      # per side, ~0.31 %


def vol_target_weights(signal: pd.Series) -> pd.Series:
    """weight for day d+1 from signal of day d, scaled by the median of all EARLIER days."""
    med_before = signal.expanding().median().shift(1)          # excludes day d itself
    w = (med_before / signal).clip(upper=1.0)
    w.iloc[:WARMUP_DAYS] = 1.0
    w = w.shift(1)                                              # decided at close d, held on d+1
    w.iloc[0] = 1.0                                             # start invested, like buy & hold
    return w


def md_table(df: pd.DataFrame) -> str:
    fmt = {"total_return": "{:.1%}", "cagr": "{:.1%}", "ann_volatility": "{:.1%}", "sharpe": "{:.2f}",
           "max_drawdown": "{:.1%}", "calmar": "{:.2f}", "avg_exposure": "{:.0%}",
           "rebalances": "{:.0f}", "turnover_per_year": "{:.1f}x"}
    cols = ["strategy"] + [c for c in fmt if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([str(r["strategy"])] + [fmt[c].format(r[c]) for c in cols[1:]]) + " |")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")     # Windows consoles default to cp1252
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(OOS_PATH):
        sys.exit(f"{OOS_PATH} missing — run `python -m scripts.evaluate` first.")

    bars = load_binance_history(STOCK_SYMBOL, start="2020-12-01")
    oos = pd.read_parquet(OOS_PATH)

    # Daily close-to-close returns (UTC days)
    close_d = bars["close"].resample("1D").last()
    ret_d = close_d.pct_change()

    # Signals known at each day's close
    logret = np.log(bars["close"]).diff()
    sig_vol = logret.rolling(96 * 7).std().resample("1D").last()               # A1
    sig_model = oos["p_xgb"].resample("1D").mean()                             # A2

    days = ret_d.loc[START:].index
    ret = ret_d.loc[days]
    signals = {"A1 vol-target (trailing 7d vol)": sig_vol.loc[days],
               "A2 vol-target (E0 XGBoost prob)": sig_model.loc[days]}
    targets = {name: vol_target_weights(s) for name, s in signals.items()}
    targets["Buy & hold"] = pd.Series(1.0, index=days)

    dev = days < pd.Timestamp(HOLDOUT, tz="UTC")
    a2_name = "A2 vol-target (E0 XGBoost prob)"
    # Constant exposure = A2's average DEV-period target (fixed before the hold-out)
    const_w = float(targets[a2_name][dev].mean())
    targets[f"Constant {const_w:.0%} exposure"] = pd.Series(const_w, index=days)

    runs = {name: run_weights(ret, t, COST, band=BAND) for name, t in targets.items()}

    rows, period_rets = [], {}
    for period, mask in (("dev 2021-2025", dev), ("hold-out 2026", ~dev)):
        for name, res in runs.items():
            sub = res[mask]
            eq = sub["equity"] / (res["equity"].shift(1).fillna(1.0)[mask].iloc[0])
            m = performance(eq, weight=sub["weight"], traded=sub["traded"])
            rows.append({"period": period, "strategy": name, **m})
            period_rets[(period, name)] = eq.pct_change().fillna(eq.iloc[0] - 1)
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/A_vol_target_results.csv", index=False)

    const_name = f"Constant {const_w:.0%} exposure"
    boot = {}
    for period in ("dev 2021-2025", "hold-out 2026"):
        boot[period] = {
            "A2 - constant": block_bootstrap_sharpe_diff(period_rets[(period, a2_name)], period_rets[(period, const_name)]),
            "A2 - buy & hold": block_bootstrap_sharpe_diff(period_rets[(period, a2_name)], period_rets[(period, "Buy & hold")]),
            "A2 - A1": block_bootstrap_sharpe_diff(period_rets[(period, a2_name)],
                                                   period_rets[(period, "A1 vol-target (trailing 7d vol)")]),
        }
    with open(f"{OUT}/A_bootstrap.json", "w") as f:
        json.dump(boot, f, indent=2)

    # ── Verdict on the pre-registered criteria (dev period only) ────
    d = table[table["period"] == "dev 2021-2025"].set_index("strategy")
    crit = {
        "Sharpe above buy & hold": bool(d.loc[a2_name, "sharpe"] > d.loc["Buy & hold", "sharpe"]),
        "Smaller max drawdown than buy & hold": bool(d.loc[a2_name, "max_drawdown"] > d.loc["Buy & hold", "max_drawdown"]),
        "Sharpe above constant exposure, 90% CI > 0": bool(boot["dev 2021-2025"]["A2 - constant"]["ci90_low"] > 0),
    }

    # ── Figure ──────────────────────────────────────────────────────
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    colors = {"Buy & hold": "#2ca02c", a2_name: "#1f77b4", "A1 vol-target (trailing 7d vol)": "#ff7f0e",
              const_name: "#7f7f7f"}
    for name, res in runs.items():
        ax1.plot(res.index, res["equity"], label=name, color=colors.get(name), lw=2 if name == a2_name else 1.2)
    ax1.set_yscale("log"); ax1.axhline(1, color="grey", lw=0.6, ls="--")
    ax1.axvspan(pd.Timestamp(HOLDOUT, tz="UTC"), days[-1], color="#f2f2f2", zorder=0)
    ax1.text(pd.Timestamp(HOLDOUT, tz="UTC"), ax1.get_ylim()[1], " hold-out", va="top", fontsize=8, color="grey")
    ax1.set_ylabel("Growth of $1 (log)"); ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.set_title(f"Experiment A: volatility-targeted BTC (after {COST:.2%} per-side costs)")
    ax2.plot(runs[a2_name].index, runs[a2_name]["weight"], color="#1f77b4", lw=0.9, label="A2 exposure")
    ax2.plot(runs["A1 vol-target (trailing 7d vol)"].index, runs["A1 vol-target (trailing 7d vol)"]["weight"],
             color="#ff7f0e", lw=0.7, alpha=0.7, label="A1 exposure")
    ax2.set_ylabel("BTC exposure"); ax2.set_ylim(0, 1.05); ax2.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/A_vol_target.png"); plt.close(fig)

    # ── Write-up ────────────────────────────────────────────────────
    def boot_line(p, k):
        b = boot[p][k]
        return f"{b['diff']:+.2f} (90% CI {b['ci90_low']:+.2f} to {b['ci90_high']:+.2f})"

    md = [f"# Experiment A — volatility-targeted buy & hold\n",
          "*Generated by `python -m scripts.experiment_vol_target`. Design: see [EXPERIMENTS.md](EXPERIMENTS.md).*\n",
          f"BTC/USD daily, costs {COST:.2%} per side on traded notional, rebalance band {BAND:.0%}.\n"]
    for period in ("dev 2021-2025", "hold-out 2026"):
        md += [f"\n## {period}\n", md_table(table[table["period"] == period]), "\n",
               "Sharpe differences (block bootstrap):",
               f"- A2 − constant exposure: {boot_line(period, 'A2 - constant')}",
               f"- A2 − buy & hold: {boot_line(period, 'A2 - buy & hold')}",
               f"- A2 − A1 (model vs plain trailing vol): {boot_line(period, 'A2 - A1')}\n"]
    md += ["\n## Pre-registered criteria (dev period)\n"]
    md += [f"- {'✅' if ok else '❌'} {k}" for k, ok in crit.items()]
    md += ["\n![Experiment A](A_vol_target.png)\n"]
    with open(f"{OUT}/A_vol_target.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n".join(md))


if __name__ == "__main__":
    main()
