"""
Experiment B′ — daily, low-frequency triple-barrier direction model
(pre-registered in reports/experiments/EXPERIMENTS.md before running).

    python -m scripts.download_data
    python -m scripts.experiment_daily_barrier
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
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from config.settings import TRAINING_SYMBOLS, STOCK_SYMBOL, HISTORY_START, SLIPPAGE_BPS, SPREAD_BPS
from models.pipeline import load_history, time_split
from models.trainer import ModelTrainer, base_params
from strategies.triple_barrier import build_panel, FEATURES_1D, HORIZON_1D
from strategies.baselines import buy_and_hold, random_timing
from backtesting.engine import BacktestEngine
from backtesting.weights import block_bootstrap_sharpe_diff
from scripts.evaluate import fit_logreg

OUT = "reports/experiments"
EMBARGO = 20
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
HOLDOUT_YEAR = 2026
PCTL, PCTL_WINDOW, PCTL_MIN = 0.80, 365, 60
RANDOM_SEEDS = 20
PPY = 365
COSTS = {
    "gross": dict(transaction_cost=0.0, slippage_bps=0.0, spread_bps=0.0),
    "0.15% maker + 6bps": dict(transaction_cost=0.0015, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
    "0.25% taker + 6bps": dict(transaction_cost=0.0025, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
}
MAIN, SECOND = "Logistic regression", "XGBoost"


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def entry_signal(p: pd.Series) -> np.ndarray:
    """p >= 80th percentile of the model's own predictions over the previous 365 days (past only)."""
    thr = p.rolling(PCTL_WINDOW, min_periods=PCTL_MIN).quantile(PCTL).shift(1)
    return (p >= thr).to_numpy()          # NaN threshold → False (no trades during warm-up)


def bt(df, entry, cost):
    b = df["barrier"].to_numpy()
    eng = BacktestEngine(**cost, min_hold_bars=0, max_hold_bars=HORIZON_1D, periods_per_year=PPY,
                         stop_loss=None, take_profit=None)
    res, trades = eng.run(df, entry, np.zeros(len(df), bool),
                          stop_pct=1 - np.exp(-b), take_pct=np.exp(b) - 1)
    return eng.metrics(res, trades), res


def bh(df, cost):
    eng = BacktestEngine(**cost, stop_loss=None, take_profit=None, min_hold_bars=0, periods_per_year=PPY)
    res, trades = eng.run(df, *buy_and_hold(len(df)))
    return eng.metrics(res, trades), res


def md_table(df, fmt):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("–" if isinstance(r[c], float) and np.isnan(r[c])
                                       else fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    btc = STOCK_SYMBOL
    data = load_history(TRAINING_SYMBOLS, start=HISTORY_START)
    panel = build_panel(data, "1D")
    outcomes = panel["outcome"].value_counts(normalize=True)
    print("Label outcomes:", outcomes.round(3).to_dict())
    b_btc = panel[panel["symbol"] == btc]["barrier"]
    print(f"BTC barrier width: median ±{np.expm1(b_btc.median()):.1%}")

    tune_df, _ = time_split(panel, "2021-01-01", embargo_bars=EMBARGO, interval="1d")
    params, cv_auc = ModelTrainer().tune(tune_df[FEATURES_1D], tune_df["Target"].astype(int),
                                         n_trials=30, n_splits=3, gap=EMBARGO)

    cls_rows, oos = [], []
    for year in YEARS:
        train, test = time_split(panel, f"{year}-01-01", f"{year + 1}-01-01", embargo_bars=EMBARGO, interval="1d")
        Xtr, ytr = train[FEATURES_1D], train["Target"].astype(int)
        lr = fit_logreg(Xtr, ytr)
        xg = xgb.XGBClassifier(**params, **base_params(ytr)).fit(Xtr, ytr)
        test = test.copy()
        test["p_lr"] = lr.predict_proba(test[FEATURES_1D])[:, 1]
        test["p_xgb"] = xg.predict_proba(test[FEATURES_1D])[:, 1]
        oos.append(test)
        res = test[test["Target"].notna()]
        for scope, d in (("all symbols", res), (btc, res[res["symbol"] == btc])):
            y = d["Target"].astype(int)
            cls_rows.append({"year": year, "scope": scope, "events": len(d), "up_share": float(y.mean()),
                             MAIN: auc(y, d["p_lr"]), SECOND: auc(y, d["p_xgb"]),
                             "Volatility only": auc(y, d["vol_60"])})
        r = cls_rows[-1]
        print(f"  {year} BTC AUC: LR {r[MAIN]:.3f}  XGB {r[SECOND]:.3f}  vol-only {r['Volatility only']:.3f}  ({r['events']} events)")

    cls = pd.DataFrame(cls_rows)
    cls.to_csv(f"{OUT}/Bp_classification.csv", index=False)
    btc_oos = pd.concat(oos).query("symbol == @btc")

    periods = {"dev 2021-2025": btc_oos[btc_oos.index.year < HOLDOUT_YEAR],
               "hold-out 2026": btc_oos[btc_oos.index.year >= HOLDOUT_YEAR]}
    rows, curves_dev, boot = [], None, {}
    for period, df in periods.items():
        # Entry thresholds come from the full stitched prediction series (past 365 days only),
        # so the 2026 hold-out continues from 2025's history instead of restarting a warm-up.
        full = btc_oos[btc_oos.index <= df.index[-1]]
        for cname, cost in COSTS.items():
            ent_lr = pd.Series(entry_signal(full["p_lr"]), index=full.index).loc[df.index].to_numpy()
            ent_xg = pd.Series(entry_signal(full["p_xgb"]), index=full.index).loc[df.index].to_numpy()
            m_lr, r_lr = bt(df, ent_lr, cost)
            m_xg, _ = bt(df, ent_xg, cost)
            rand = [bt(df, random_timing(ent_lr.mean(), 0, len(df), seed=s)[0], cost)[0] for s in range(RANDOM_SEEDS)]
            m_bh, r_bh = bh(df, cost)
            mets = {MAIN: m_lr, SECOND: m_xg,
                    f"Random entries, same exits (mean of {RANDOM_SEEDS})":
                        {k: float(np.nanmean([m[k] for m in rand])) for k in rand[0]},
                    "Buy & hold": m_bh}
            for strat, m in mets.items():
                rows.append({"period": period, "costs": cname, "strategy": strat, **m})
            if cname == "0.25% taker + 6bps":
                boot[period] = block_bootstrap_sharpe_diff(r_lr["PortfolioValue"].pct_change().fillna(0),
                                                           r_bh["PortfolioValue"].pct_change().fillna(0))
                if period.startswith("dev"):
                    curves_dev = {MAIN: r_lr["PortfolioValue"], "Buy & hold": r_bh["PortfolioValue"]}
            if cname == "gross" and period.startswith("dev"):
                gross_lr = r_lr["PortfolioValue"]
    bts = pd.DataFrame(rows)
    bts.to_csv(f"{OUT}/Bp_backtests.csv", index=False)
    with open(f"{OUT}/Bp_bootstrap.json", "w") as f:
        json.dump(boot, f, indent=2)

    dev_btc = cls[(cls["scope"] == btc) & (cls["year"] < HOLDOUT_YEAR)]
    d = bts[(bts["period"] == "dev 2021-2025") & (bts["costs"] == "0.25% taker + 6bps")].set_index("strategy")
    rand_name = f"Random entries, same exits (mean of {RANDOM_SEEDS})"
    crit = {
        f"Mean BTC direction AUC (LR) >= 0.55 (got {dev_btc[MAIN].mean():.3f})": bool(dev_btc[MAIN].mean() >= 0.55),
        "After-cost Sharpe above buy & hold and above random entries":
            bool(d.loc[MAIN, "sharpe"] > d.loc["Buy & hold", "sharpe"] and d.loc[MAIN, "sharpe"] > d.loc[rand_name, "sharpe"]),
        f"Bootstrap 90% CI of Sharpe diff vs buy & hold above 0 (got {boot['dev 2021-2025']['ci90_low']:+.2f} to "
        f"{boot['dev 2021-2025']['ci90_high']:+.2f})": bool(boot["dev 2021-2025"]["ci90_low"] > 0),
    }

    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    bb = cls[cls["scope"] == btc]
    for col, style in ((MAIN, "-o"), (SECOND, "--o"), ("Volatility only", "-s")):
        axes[0].plot(bb["year"].astype(str), bb[col], style, label=col, color="grey" if col == "Volatility only" else None)
    axes[0].axhline(0.5, color="black", lw=0.8, ls=":"); axes[0].axhline(0.55, color="green", lw=0.8, ls="--", label="success line 0.55")
    axes[0].set_title("BTC direction AUC, daily triple-barrier (2026 = hold-out)"); axes[0].legend(frameon=False, fontsize=8)
    for name, c in curves_dev.items():
        axes[1].plot(c.index, c / c.iloc[0], label=f"{name} (after 0.25% costs)")
    axes[1].plot(gross_lr.index, gross_lr / gross_lr.iloc[0], ls="--", alpha=0.6, label=f"{MAIN} before costs")
    axes[1].set_yscale("log"); axes[1].axhline(1, color="grey", lw=0.6, ls="--")
    axes[1].set_title("BTC daily strategy, dev period 2021-2025"); axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/Bp_daily_barrier.png"); plt.close(fig)

    pct, f2, f3 = "{:.1%}", "{:.2f}", "{:.3f}"
    view = bts[["period", "costs", "strategy", "total_return", "sharpe", "max_drawdown", "num_trades", "win_rate", "exposure"]]
    md = ["# Experiment B′ — daily triple-barrier direction model\n",
          "*Generated by `python -m scripts.experiment_daily_barrier`. Design: see [EXPERIMENTS.md](EXPERIMENTS.md).*\n",
          "Label outcomes (all symbols): " + ", ".join(f"{k} {v:.1%}" for k, v in outcomes.items()) +
          f". BTC barrier width: median ±{np.expm1(b_btc.median()):.1%}. XGBoost tuning CV AUC (pre-2021): {cv_auc:.3f}.\n",
          "\n## Direction AUC (out-of-sample; 2026 = hold-out)\n",
          md_table(cls, {"up_share": pct, MAIN: f3, SECOND: f3, "Volatility only": f3}),
          "\n## Trading BTC (entry = top 20 % of past-year predictions, barrier/10-day exits, 95 % position)\n",
          md_table(view, {"total_return": pct, "sharpe": f2, "max_drawdown": pct, "num_trades": "{:.0f}",
                          "win_rate": pct, "exposure": pct}),
          "\nSharpe difference, logistic regression − buy & hold, after 0.25 % costs (block bootstrap):",
          *[f"- {p}: {v['diff']:+.2f} (90% CI {v['ci90_low']:+.2f} to {v['ci90_high']:+.2f})" for p, v in boot.items()],
          "\n## Pre-registered criteria (dev period 2021-2025)\n",
          *[f"- {'✅' if ok else '❌'} {k}" for k, ok in crit.items()],
          "\n![Experiment B′](Bp_daily_barrier.png)\n"]
    with open(f"{OUT}/Bp_daily_barrier.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
