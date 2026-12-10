"""
Experiment B — 4-hour triple-barrier direction model (pre-registered in reports/experiments/EXPERIMENTS.md).

    python -m scripts.download_data              # needs the taker-buy column (re-download if older cache)
    python -m scripts.experiment_triple_barrier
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

from config.settings import TRAINING_SYMBOLS, STOCK_SYMBOL, HISTORY_START, SLIPPAGE_BPS, SPREAD_BPS, bars_per_year
from models.pipeline import load_history, time_split
from models.trainer import ModelTrainer, base_params
from strategies.triple_barrier import build_4h_panel, FEATURES_4H, TAKER_FEATURES, HORIZON
from strategies.baselines import buy_and_hold, random_timing
from backtesting.engine import BacktestEngine
from scripts.evaluate import fit_logreg

OUT = "reports/experiments"
THRESHOLD = 0.55
EMBARGO = 12                      # 4h bars = 2 days (>= label horizon of 6)
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
HOLDOUT_YEAR = 2026
RANDOM_SEEDS = 20
PPY = bars_per_year("4h")         # 2,190
COSTS = {
    "gross": dict(transaction_cost=0.0, slippage_bps=0.0, spread_bps=0.0),
    "0.15% maker + 6bps": dict(transaction_cost=0.0015, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
    "0.25% taker + 6bps": dict(transaction_cost=0.0025, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
}
NO_TAKER = [c for c in FEATURES_4H if c not in TAKER_FEATURES]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def bt(df, entry, cost, conf=None):
    """Barrier exits fixed at entry: TP = e^b - 1, SL = 1 - e^-b, time exit after HORIZON bars."""
    b = df["barrier"].to_numpy()
    engine = BacktestEngine(**cost, min_hold_bars=0, max_hold_bars=HORIZON, periods_per_year=PPY,
                            stop_loss=None, take_profit=None)
    res, trades = engine.run(df, entry, np.zeros(len(df), bool), confidence=conf,
                             stop_pct=1 - np.exp(-b), take_pct=np.exp(b) - 1)
    return engine.metrics(res, trades), res


def suite(df, p, cost):
    """XGBoost entries vs random entries (same rate, same exits) vs buy & hold."""
    entry = p > THRESHOLD
    out, curves = {}, {}
    out["XGBoost (p > 0.55)"], r = bt(df, entry, cost); curves["XGBoost (p > 0.55)"] = r["PortfolioValue"]
    rand = [bt(df, random_timing(entry.mean(), 0, len(df), seed=s)[0], cost)[0] for s in range(RANDOM_SEEDS)]
    out[f"Random entries, same exits (mean of {RANDOM_SEEDS})"] = {k: float(np.nanmean([m[k] for m in rand])) for k in rand[0]}
    e = BacktestEngine(**cost, stop_loss=None, take_profit=None, min_hold_bars=0, periods_per_year=PPY)
    r, t = e.run(df, *buy_and_hold(len(df)))
    out["Buy & hold"] = e.metrics(r, t); curves["Buy & hold"] = r["PortfolioValue"]
    return out, curves


def md_table(df, fmt):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) if not (isinstance(r[c], float) and np.isnan(r[c]))
                                       else "–" for c in cols) + " |")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")     # Windows consoles default to cp1252
    os.makedirs(OUT, exist_ok=True)
    btc = STOCK_SYMBOL
    print("Loading 15m data and building the 4h panel ...")
    data = load_history(TRAINING_SYMBOLS, start=HISTORY_START)
    if "taker_buy_base" not in next(iter(data.values())).columns:
        sys.exit("Cached data has no taker_buy_base column — re-run `python -m scripts.download_data`.")
    panel = build_4h_panel(data)
    outcomes = panel["outcome"].value_counts(normalize=True)
    print("Label outcomes:", outcomes.round(3).to_dict())

    # Tune once on data before 2021 (resolved events only)
    tune_df, _ = time_split(panel, "2021-01-01", embargo_bars=EMBARGO, interval="4h")
    params, cv_auc = ModelTrainer().tune(tune_df[FEATURES_4H], tune_df["Target"].astype(int),
                                         n_trials=30, gap=EMBARGO)

    cls_rows, oos = [], []
    for year in YEARS:
        train, test = time_split(panel, f"{year}-01-01", f"{year + 1}-01-01", embargo_bars=EMBARGO, interval="4h")
        Xtr, ytr = train[FEATURES_4H], train["Target"].astype(int)
        m_full = xgb.XGBClassifier(**params, **base_params(ytr)).fit(Xtr, ytr)
        m_notaker = xgb.XGBClassifier(**params, **base_params(ytr)).fit(train[NO_TAKER], ytr)
        m_lr = fit_logreg(Xtr, ytr)

        test = test.copy()
        test["p_xgb"] = m_full.predict_proba(test[FEATURES_4H])[:, 1]
        test["p_notaker"] = m_notaker.predict_proba(test[NO_TAKER])[:, 1]
        test["p_lr"] = m_lr.predict_proba(test[FEATURES_4H])[:, 1]
        oos.append(test)

        res = test[test["Target"].notna()]
        for scope, d in (("all symbols", res), (btc, res[res["symbol"] == btc])):
            y = d["Target"].astype(int)
            cls_rows.append({
                "year": year, "scope": scope, "events": len(d), "up_share": float(y.mean()),
                "XGBoost": auc(y, d["p_xgb"]), "XGBoost w/o taker flow": auc(y, d["p_notaker"]),
                "Logistic regression": auc(y, d["p_lr"]), "Volatility only": auc(y, d["vol_42"]),
            })
        r = cls_rows[-1]
        print(f"  {year} BTC direction AUC: XGB {r['XGBoost']:.3f}  no-taker {r['XGBoost w/o taker flow']:.3f}  "
              f"LR {r['Logistic regression']:.3f}  vol-only {r['Volatility only']:.3f}")

    cls = pd.DataFrame(cls_rows)
    cls.to_csv(f"{OUT}/B_classification.csv", index=False)
    oos = pd.concat(oos)
    btc_oos = oos[oos["symbol"] == btc]

    # Trading: dev period stitched, hold-out separately
    periods = {"dev 2021-2025": btc_oos[btc_oos.index.year < HOLDOUT_YEAR],
               "hold-out 2026": btc_oos[btc_oos.index.year >= HOLDOUT_YEAR]}
    bt_rows, curves_dev = [], {}
    for period, df in periods.items():
        for cname, cost in COSTS.items():
            res, curves = suite(df, df["p_xgb"].to_numpy(), cost)
            if period.startswith("dev"):
                curves_dev[cname] = curves
            for strat, m in res.items():
                bt_rows.append({"period": period, "costs": cname, "strategy": strat, **m})
    bts = pd.DataFrame(bt_rows)
    bts.to_csv(f"{OUT}/B_backtests.csv", index=False)

    # Per-year BTC trading at taker costs
    year_rows = []
    for year in YEARS:
        df = btc_oos[btc_oos.index.year == year]
        res, _ = suite(df, df["p_xgb"].to_numpy(), COSTS["0.25% taker + 6bps"])
        for strat, m in res.items():
            year_rows.append({"year": year, "strategy": strat, "total_return": m["total_return"],
                              "sharpe": m["sharpe"], "num_trades": m["num_trades"], "win_rate": m["win_rate"]})
    yrs = pd.DataFrame(year_rows)
    yrs.to_csv(f"{OUT}/B_backtests_by_year.csv", index=False)

    # ── Pre-registered criteria (dev years only) ────────────────────
    dev_btc = cls[(cls["scope"] == btc) & (cls["year"] < HOLDOUT_YEAR)]
    dev_taker = bts[(bts["period"] == "dev 2021-2025") & (bts["costs"] == "0.25% taker + 6bps")].set_index("strategy")
    rand_name = f"Random entries, same exits (mean of {RANDOM_SEEDS})"
    crit = {
        f"Mean BTC direction AUC >= 0.55 (got {dev_btc['XGBoost'].mean():.3f})": bool(dev_btc["XGBoost"].mean() >= 0.55),
        f">= 4 of 5 years above 0.52 (got {(dev_btc['XGBoost'] > 0.52).sum()})": bool((dev_btc["XGBoost"] > 0.52).sum() >= 4),
        "After-cost Sharpe above buy & hold": bool(dev_taker.loc["XGBoost (p > 0.55)", "sharpe"] > dev_taker.loc["Buy & hold", "sharpe"]),
        "After-cost Sharpe above random entries": bool(dev_taker.loc["XGBoost (p > 0.55)", "sharpe"] > dev_taker.loc[rand_name, "sharpe"]),
    }

    # ── Figures ────────────────────────────────────────────────────
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    b = cls[cls["scope"] == btc]
    for col, style in (("XGBoost", "-o"), ("XGBoost w/o taker flow", "--o"),
                       ("Logistic regression", ":o"), ("Volatility only", "-s")):
        axes[0].plot(b["year"].astype(str), b[col], style, label=col, color="grey" if col == "Volatility only" else None)
    axes[0].axhline(0.5, color="black", lw=0.8, ls=":"); axes[0].axhline(0.55, color="green", lw=0.8, ls="--", label="success line 0.55")
    axes[0].set_title("BTC direction AUC (triple-barrier label)"); axes[0].legend(frameon=False, fontsize=8)
    for name, curve in curves_dev["0.25% taker + 6bps"].items():
        axes[1].plot(curve.index, curve / curve.iloc[0], label=f"{name} (0.25%)")
    g = curves_dev["gross"]["XGBoost (p > 0.55)"]
    axes[1].plot(g.index, g / g.iloc[0], ls="--", color="#1f77b4", alpha=0.6, label="XGBoost before costs")
    axes[1].set_yscale("log"); axes[1].axhline(1, color="grey", lw=0.6, ls="--")
    axes[1].set_title("BTC 4h strategy, dev period 2021-2025"); axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/B_triple_barrier.png"); plt.close(fig)

    # ── Write-up ───────────────────────────────────────────────────
    pct, f2, f3 = "{:.1%}", "{:.2f}", "{:.3f}"
    cls_fmt = {"up_share": pct, "XGBoost": f3, "XGBoost w/o taker flow": f3, "Logistic regression": f3, "Volatility only": f3}
    bt_view = bts[["period", "costs", "strategy", "total_return", "sharpe", "max_drawdown", "num_trades", "win_rate", "exposure"]]
    bt_fmt = {"total_return": pct, "sharpe": f2, "max_drawdown": pct, "num_trades": "{:.0f}", "win_rate": pct, "exposure": pct}
    md = ["# Experiment B — 4h triple-barrier direction model\n",
          "*Generated by `python -m scripts.experiment_triple_barrier`. Design: see [EXPERIMENTS.md](EXPERIMENTS.md).*\n",
          f"Label outcomes (all symbols): " + ", ".join(f"{k} {v:.1%}" for k, v in outcomes.items()) +
          f". Tuning CV AUC (pre-2021): {cv_auc:.3f}. Params: `{json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()})}`\n",
          "\n## Direction AUC (out-of-sample; 2026 = hold-out)\n",
          "AUC here *is* directional: the label only asks which symmetric, volatility-scaled barrier is hit first. "
          "`Volatility only` should sit at ~0.5 if the label no longer rewards busy markets.\n",
          md_table(cls, cls_fmt),
          "\n## Trading BTC (barrier exits, 95 % position)\n", md_table(bt_view, bt_fmt),
          "\n## Per year (0.25 % taker + 6 bps)\n",
          md_table(yrs, {"total_return": pct, "sharpe": f2, "num_trades": "{:.0f}", "win_rate": pct}),
          "\n## Pre-registered criteria (dev period 2021-2025)\n",
          *[f"- {'✅' if ok else '❌'} {k}" for k, ok in crit.items()],
          "\n![Experiment B](B_triple_barrier.png)\n"]
    with open(f"{OUT}/B_triple_barrier.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
