"""
Research evaluation: yearly walk-forward test of the XGBoost strategy.

Question: do these 9 technical-indicator features predict 15m crypto moves
well enough to trade profitably after realistic costs?

Protocol (no information from a test year is ever used before that year)
    1. Hyperparameters are tuned ONCE with Optuna on data before the first
       test year (time-aware walk-forward CV).
    2. For every test year Y: train on all symbols from HISTORY_START up to
       1 Jan Y minus a 1-day embargo, then test on year Y.
    3. Classification: XGBoost vs logistic regression vs the base rate, per year.
    4. Trading (BTC, live-bot rules, fees + spread + slippage):
         XGBoost | logistic regression | buy & hold | trend filter only |
         EMA 50/200 crossover | random timing with the same signal frequency
    5. Cost sensitivity: gross, Binance-like (0.10 %) and Alpaca taker (0.25 %).
    6. Out-of-sample periods are stitched together for one equity curve.

Outputs go to reports/ (CSV tables, PNG figures and RESULTS.md).

Usage:
    python -m scripts.download_data          # once
    python -m scripts.evaluate               # ~3 min on a 20-core CPU, longer on a laptop
    python -m scripts.evaluate --first-year 2022 --trials 20
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import (
    TRAINING_SYMBOLS, STOCK_SYMBOL, HISTORY_START, EMBARGO_BARS,
    CONFIDENCE_THRESHOLD, TRANSACTION_COST, SLIPPAGE_BPS, SPREAD_BPS,
    MIN_HOLD_BARS, STOP_LOSS_PCT, TAKE_PROFIT_PCT, RANDOM_STATE,
)
from models.pipeline import load_history, build_panel, time_split, labelled
from models.trainer import ModelTrainer, base_params
from models.evaluation import classification_metrics
from strategies.feature_engineering import FEATURE_COLUMNS, FORWARD_BARS, TARGET_THRESHOLD
from strategies.signal_generator import model_signals
from strategies.baselines import buy_and_hold, trend_filter_only, ema_crossover, random_timing
from backtesting.engine import BacktestEngine

REPORTS = "reports"
OOS_PATH = "data/oos_predictions_btc_15m.parquet"   # walk-forward out-of-sample prob_up for BTC
RANDOM_SEEDS = 20
COST_LEVELS = {
    "gross (no costs)":        dict(transaction_cost=0.0, slippage_bps=0.0, spread_bps=0.0),
    "0.10% fee + 6bps":        dict(transaction_cost=0.0010, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
    "0.25% fee + 6bps (Alpaca)": dict(transaction_cost=0.0025, slippage_bps=SLIPPAGE_BPS, spread_bps=SPREAD_BPS),
}


# ── helpers ──────────────────────────────────────────────────────────

def direction_diagnostics(frame: pd.DataFrame, prob) -> dict:
    """
    Separate "predicts direction" from "predicts volatility".

    The label (+0.5 % within 3 bars) is more likely whenever volatility is
    high, so a model can score a good AUC just by spotting busy markets.
      vol_only_auc   AUC of the raw Volatility_14 feature alone (no model)
      down_move_auc  AUC of the model's prob_up for a -0.5 % DOWN move;
                     > 0.5 means it fires on volatility, not direction
      direction_auc  among bars that DID move > 0.5 % either way, AUC of
                     prob_up for "up" vs "down" (0.5 = no directional skill)
    """
    fr = frame["Future_Return"].to_numpy()
    p = np.asarray(prob)
    big = np.abs(fr) > TARGET_THRESHOLD
    return {
        "vol_only_auc": float(roc_auc_score(frame["Target"].astype(int), frame["Volatility_14"])),
        "down_move_auc": float(roc_auc_score((fr < -TARGET_THRESHOLD).astype(int), p)),
        "direction_auc": float(roc_auc_score((fr[big] > 0).astype(int), p[big])) if big.sum() > 10 else float("nan"),
    }


def fit_logreg(X, y):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit(X, y)
    return model


def backtest(df, entry, exit_, conf=None, rules="model", **cost):
    """Run one backtest. 'model' rules = bot's SL/TP + min hold; 'plain' = no SL/TP, no min hold."""
    kwargs = dict(cost)
    if rules == "plain":
        kwargs.update(stop_loss=None, take_profit=None, min_hold_bars=0)
    engine = BacktestEngine(**kwargs)
    res, trades = engine.run(df, entry, exit_, confidence=conf)
    return engine.metrics(res, trades), res


def strategy_suite(df, prob_xgb, prob_lr, cost) -> tuple[dict, dict]:
    """All strategies on one BTC period. Returns ({name: metrics}, {name: equity series})."""
    close, sma = df["close"].to_numpy(), df["Macro_SMA_4H"].to_numpy()
    out, curves = {}, {}

    e, x = model_signals(prob_xgb, close, sma)
    out["XGBoost (bot rules)"], r = backtest(df, e, x, prob_xgb, **cost)
    curves["XGBoost (bot rules)"] = r["PortfolioValue"]
    entry_rate, exit_rate = e.mean(), x.mean()

    e2, x2 = model_signals(prob_lr, close, sma)
    out["Logistic regression (bot rules)"], r = backtest(df, e2, x2, prob_lr, **cost)
    curves["Logistic regression (bot rules)"] = r["PortfolioValue"]

    out["Buy & hold"], r = backtest(df, *buy_and_hold(len(df)), rules="plain", **cost)
    curves["Buy & hold"] = r["PortfolioValue"]

    out["Trend filter only (no model)"], r = backtest(df, *trend_filter_only(close, sma), rules="plain", **cost)
    curves["Trend filter only (no model)"] = r["PortfolioValue"]

    out["EMA 50/200 crossover"], r = backtest(df, *ema_crossover(close), rules="plain", **cost)
    curves["EMA 50/200 crossover"] = r["PortfolioValue"]

    # Random entries get position sizes drawn from the model's own entry
    # confidences, so only the TIMING differs from the XGBoost strategy.
    entry_conf = prob_xgb[e] if e.any() else np.array([CONFIDENCE_THRESHOLD])
    rand = []
    for s in range(RANDOM_SEEDS):
        re_, rx_ = random_timing(entry_rate, exit_rate, len(df), seed=s)
        rconf = np.random.default_rng(1000 + s).choice(entry_conf, size=len(df))
        rand.append(backtest(df, re_, rx_, rconf, **cost)[0])
    out[f"Random timing (mean of {RANDOM_SEEDS})"] = {
        k: float(np.nanmean([m[k] for m in rand])) for k in rand[0]
    }
    return out, curves


def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    """Minimal markdown table writer (avoids an extra dependency)."""
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.get(c, "{:.3f}").format(v) if not np.isnan(v) else "–")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def regime(ret: float) -> str:
    return "bull" if ret > 0.20 else "bear" if ret < -0.20 else "sideways"


# ── main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Yearly walk-forward evaluation")
    ap.add_argument("--first-year", type=int, default=2021)
    ap.add_argument("--last-year", type=int, default=datetime.now(timezone.utc).year)
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials for the one-off tuning")
    ap.add_argument("--symbols", nargs="+", default=None)
    args = ap.parse_args()
    t_start = time.time()
    os.makedirs(REPORTS, exist_ok=True)

    symbols = [s.upper() for s in (args.symbols or TRAINING_SYMBOLS)]
    years = list(range(args.first_year, args.last_year + 1))
    btc = STOCK_SYMBOL

    print("Loading data ...")
    panel = build_panel(load_history(symbols, start=HISTORY_START))
    data_end = panel.index.max()

    # 1) Tune once, before the first test year
    tune_cut = f"{years[0]}-01-01"
    tune_df, _ = time_split(panel, tune_cut)
    X_tune, y_tune = labelled(tune_df)
    print(f"\nTuning on {len(X_tune):,} rows before {tune_cut} ...")
    params, cv_auc = ModelTrainer().tune(X_tune, y_tune, n_trials=args.trials)

    cls_rows, bt_rows, cost_rows = [], [], []
    oos_parts, perm_imp, gain_imp = [], None, None

    for year in years:
        t0, t1 = f"{year}-01-01", f"{year + 1}-01-01"
        train_df, test_all = time_split(panel, t0, t1)
        if test_all.empty:
            continue
        label = f"{year}" if pd.Timestamp(t1, tz="UTC") <= data_end else f"{year} (to {data_end:%b %d})"
        print(f"\n=== Test year {label}: train {len(train_df):,} rows up to {train_df.index.max():%Y-%m-%d} ===")

        X_tr, y_tr = labelled(train_df)
        xgb_model = xgb.XGBClassifier(**params, **base_params(y_tr)).fit(X_tr, y_tr)
        lr_model = fit_logreg(X_tr, y_tr)

        # Classification: pooled over all symbols, and BTC alone
        test_lab = test_all[test_all["Target"].notna()]
        btc_lab = test_lab[test_lab["symbol"] == btc]
        for scope, frame in (("all symbols", test_lab), (btc, btc_lab)):
            y_ = frame["Target"].astype(int)
            for name, mdl in (("XGBoost", xgb_model), ("Logistic regression", lr_model)):
                prob = mdl.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
                m = classification_metrics(y_, prob, CONFIDENCE_THRESHOLD)
                m.update(direction_diagnostics(frame, prob))
                cls_rows.append({"year": label, "scope": scope, "model": name, **m})
                print(f"  {name:20s} {scope:12s} AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f} "
                      f"(base {m['base_rate']:.3f})  vol-only {m['vol_only_auc']:.3f}  "
                      f"down-move {m['down_move_auc']:.3f}  direction {m['direction_auc']:.3f}")

        # Trading: BTC only
        df_btc = test_all[test_all["symbol"] == btc]
        p_xgb = xgb_model.predict_proba(df_btc[FEATURE_COLUMNS])[:, 1]
        p_lr = lr_model.predict_proba(df_btc[FEATURE_COLUMNS])[:, 1]
        oos_parts.append(pd.DataFrame({"p_xgb": p_xgb, "p_lr": p_lr}, index=df_btc.index))

        bh_ret = df_btc["close"].iloc[-1] / df_btc["open"].iloc[0] - 1
        default_cost = COST_LEVELS["0.25% fee + 6bps (Alpaca)"]
        suite, _ = strategy_suite(df_btc, p_xgb, p_lr, default_cost)
        for name, m in suite.items():
            bt_rows.append({"year": label, "regime": regime(bh_ret), "strategy": name, **m})
        for cost_name, cost in COST_LEVELS.items():
            e, x = model_signals(p_xgb, df_btc["close"], df_btc["Macro_SMA_4H"])
            m, _ = backtest(df_btc, e, x, p_xgb, **cost)
            cost_rows.append({"year": label, "costs": cost_name, **m})
        print(f"  BTC {regime(bh_ret)} year (B&H {bh_ret:+.1%}): XGB return "
              f"{suite['XGBoost (bot rules)']['total_return']:+.2%}, Sharpe {suite['XGBoost (bot rules)']['sharpe']:.2f}")

        if year == years[-1]:  # importance on the most recent model / test year
            gain = xgb_model.get_booster().get_score(importance_type="gain")
            tot = sum(gain.values()) or 1.0
            gain_imp = pd.Series({c: gain.get(c, 0.0) / tot for c in FEATURE_COLUMNS})
            pi = permutation_importance(xgb_model, btc_lab[FEATURE_COLUMNS], btc_lab["Target"].astype(int),
                                        scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
            perm_imp = pd.Series(pi.importances_mean, index=FEATURE_COLUMNS)

    # 2) Stitched out-of-sample period (every bar predicted by a model that never saw it)
    oos = pd.concat(oos_parts)
    # Saved for follow-up experiments (e.g. scripts/experiment_vol_target.py); git-ignored
    os.makedirs("data", exist_ok=True)
    oos.to_parquet(OOS_PATH)
    btc_all = panel[panel["symbol"] == btc].loc[oos.index]
    stitched, stitched_curves = {}, {}
    for cost_name, cost in COST_LEVELS.items():
        suite, curves = strategy_suite(btc_all, oos["p_xgb"].to_numpy(), oos["p_lr"].to_numpy(), cost)
        stitched[cost_name] = suite
        stitched_curves[cost_name] = curves

    # ── Save tables ─────────────────────────────────────────────────
    cls = pd.DataFrame(cls_rows)
    bts = pd.DataFrame(bt_rows)
    costs = pd.DataFrame(cost_rows)
    cls.to_csv(f"{REPORTS}/wf_classification.csv", index=False)
    bts.to_csv(f"{REPORTS}/wf_backtests.csv", index=False)
    costs.to_csv(f"{REPORTS}/wf_cost_sensitivity.csv", index=False)
    stitched_df = pd.concat({k: pd.DataFrame(v).T for k, v in stitched.items()}, names=["costs", "strategy"])
    stitched_df.to_csv(f"{REPORTS}/oos_stitched_backtests.csv")

    # ── Figures ─────────────────────────────────────────────────────
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    colors = {"XGBoost (bot rules)": "#1f77b4", "Logistic regression (bot rules)": "#ff7f0e",
              "Buy & hold": "#2ca02c", "Trend filter only (no model)": "#d62728",
              "EMA 50/200 crossover": "#9467bd"}
    floor = 0.01   # curves below 1 % of starting capital are clipped (they are ~wiped out)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, cost_name in zip(axes, ["gross (no costs)", "0.25% fee + 6bps (Alpaca)"]):
        for name, curve in stitched_curves[cost_name].items():
            g = (curve / curve.iloc[0]).clip(lower=floor)
            label = name + ("  (clipped at 1%)" if (curve / curve.iloc[0]).min() < floor else "")
            ax.plot(g.index, g, label=label, color=colors.get(name),
                    lw=2.4 if name.startswith("XGBoost") else 1.2)
        ax.set_yscale("log")
        ax.axhline(1, color="grey", lw=0.8, ls="--")
        ax.set_title("Before costs" if cost_name.startswith("gross") else "After costs (0.25% fee + 6 bps per side)")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylabel("Growth of $1 (log scale)")
    fig.suptitle(f"BTC walk-forward out-of-sample equity, {oos.index.min():%Y-%m} → {oos.index.max():%Y-%m}")
    fig.tight_layout(); fig.savefig(f"{REPORTS}/oos_equity_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (scope, model), g in cls.groupby(["scope", "model"]):
        ax.plot(g["year"], g["roc_auc"], marker="o", label=f"{model} – {scope}",
                ls="-" if model == "XGBoost" else "--")
    g = cls[(cls["model"] == "XGBoost") & (cls["scope"] == btc)]
    ax.plot(g["year"], g["vol_only_auc"], marker="s", color="grey", label=f"Volatility_14 alone – {btc}")
    ax.plot(g["year"], g["direction_auc"], marker="^", color="black", ls="-.",
            label=f"XGBoost direction-only AUC – {btc}")
    ax.axhline(0.5, color="grey", ls=":", lw=1, label="random (0.5)")
    ax.set_title("Out-of-sample ROC-AUC by test year"); ax.set_ylabel("ROC-AUC")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(f"{REPORTS}/auc_by_year.png"); plt.close(fig)

    if gain_imp is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        gain_imp.sort_values().plot.barh(ax=axes[0], color="#4C72B0")
        axes[0].set_title("XGBoost gain share")
        perm_imp.sort_values().plot.barh(ax=axes[1], color="#DD8452")
        axes[1].set_title(f"Permutation importance (AUC drop, BTC {years[-1]})")
        fig.tight_layout(); fig.savefig(f"{REPORTS}/feature_importance.png"); plt.close(fig)

    # ── RESULTS.md ──────────────────────────────────────────────────
    pct = "{:.1%}"
    cls_view = cls[cls["model"].isin(["XGBoost", "Logistic regression"])][
        ["year", "scope", "model", "roc_auc", "vol_only_auc", "down_move_auc", "direction_auc",
         "pr_auc", "base_rate", "precision"]]
    bt_view = bts[["year", "regime", "strategy", "total_return", "sharpe", "max_drawdown", "num_trades", "exposure"]]
    st_view = stitched_df.reset_index()[["costs", "strategy", "total_return", "cagr", "sharpe", "max_drawdown", "num_trades"]]
    cost_view = costs[["year", "costs", "total_return", "sharpe", "num_trades", "fees_paid"]]

    xgb_btc = cls[(cls["model"] == "XGBoost") & (cls["scope"] == btc)]
    config = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": f"Binance spot 15m, {', '.join(symbols)}, {panel.index.min():%Y-%m-%d} -> {data_end:%Y-%m-%d %H:%M} UTC",
        "rows": int(len(panel)),
        "label": f"close[t+{FORWARD_BARS}] / close[t] - 1 > {TARGET_THRESHOLD:.1%}",
        "features": FEATURE_COLUMNS,
        "embargo_bars": EMBARGO_BARS,
        "tuning": f"Optuna {args.trials} trials on data before {tune_cut}, 3-fold walk-forward CV",
        "cv_auc": cv_auc,
        "xgb_params": params,
        "trading_rules": {
            "threshold": CONFIDENCE_THRESHOLD, "min_hold_bars": MIN_HOLD_BARS,
            "stop_loss": STOP_LOSS_PCT, "take_profit": TAKE_PROFIT_PCT,
            "default_fee": TRANSACTION_COST, "slippage_bps": SLIPPAGE_BPS, "spread_bps": SPREAD_BPS,
        },
        "versions": {"python": platform.python_version(), "xgboost": xgb.__version__,
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        "runtime_minutes": round((time.time() - t_start) / 60, 1),
    }
    with open(f"{REPORTS}/evaluation_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)

    fmt_bt = {"total_return": pct, "max_drawdown": pct, "exposure": pct, "sharpe": "{:.2f}",
              "num_trades": "{:.0f}", "cagr": pct, "fees_paid": "${:,.0f}"}
    md = f"""# Walk-forward results

*Generated by `python -m scripts.evaluate` on {config['generated_at']} — do not edit by hand.*

**Data:** {config['data']} ({config['rows']:,} feature rows)
**Label:** {config['label']} | **Embargo:** {EMBARGO_BARS} bars | **Tuning:** {config['tuning']} (CV AUC {cv_auc:.4f})
**Bot rules:** buy if p > {CONFIDENCE_THRESHOLD} and price > 4h SMA, sell if p < {1 - CONFIDENCE_THRESHOLD:.2f} after ≥ {MIN_HOLD_BARS} bars, SL {STOP_LOSS_PCT:.1%} / TP {TAKE_PROFIT_PCT:.1%}

## 1. Can the model rank up-moves? (out-of-sample, per test year)

Mean BTC ROC-AUC across years: **{xgb_btc['roc_auc'].mean():.3f}** (0.5 = random) — but the
volatility feature *alone* scores **{xgb_btc['vol_only_auc'].mean():.3f}**, the model's probability also
"predicts" 0.5 % DOWN moves with AUC **{xgb_btc['down_move_auc'].mean():.3f}**, and among bars that really
moved > 0.5 % its up-vs-down AUC is only **{xgb_btc['direction_auc'].mean():.3f}**.

* `vol_only_auc` – AUC of the raw Volatility_14 feature, no model
* `down_move_auc` – AUC of prob_up for a −0.5 % move (> 0.5 ⇒ it detects volatility, not direction)
* `direction_auc` – up vs down among bars that moved > 0.5 % either way (0.5 = no directional skill)
* compare `pr_auc` with `base_rate` (the precision of guessing)

{md_table(cls_view, {"roc_auc": "{:.3f}", "vol_only_auc": "{:.3f}", "down_move_auc": "{:.3f}",
                     "direction_auc": "{:.3f}", "pr_auc": "{:.3f}", "base_rate": pct, "precision": pct})}

## 2. Does it make money? Stitched out-of-sample BTC backtest

Every bar below was predicted by a model trained only on earlier data.

{md_table(st_view, fmt_bt)}

## 3. Per test year (0.25 % fee + 6 bps per side)

{md_table(bt_view, fmt_bt)}

## 4. XGBoost strategy: sensitivity to trading costs

{md_table(cost_view, fmt_bt)}

## Figures

![Out-of-sample equity](oos_equity_curves.png)
![AUC by year](auc_by_year.png)
![Feature importance](feature_importance.png)
"""
    with open(f"{REPORTS}/RESULTS.md", "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nDone in {config['runtime_minutes']} min. See {REPORTS}/RESULTS.md")
    print(st_view.to_string(index=False))


if __name__ == "__main__":
    main()
