"""
Train the XGBoost model used by the live bot.

Pipeline
    1. Load multi-year 15m history for all TRAINING_SYMBOLS (Binance cache by default).
    2. Engineer stationary features per symbol and stack them.
    3. Split on ONE calendar date for every symbol:
         train = all symbols, HISTORY_START .. TEST_START - 1 day (embargo)
         test  = BTC/USD,     TEST_START .. latest bar
    4. Tune with Optuna on the training period only (time-aware walk-forward CV).
    5. Report hold-out classification metrics and a cost-aware backtest.
    6. Refit on ALL data with the tuned params (so the bot uses the latest
       market behaviour) and save the model + metadata. Use --no-refit to
       keep the model that was trained on the training period only.

Usage:
    python -m scripts.download_data               # once: fetch Binance history
    python -m scripts.train                       # default: 40 Optuna trials
    python -m scripts.train --trials 100
    python -m scripts.train --test-start 2024-07-01 --no-refit
    python -m scripts.train --source alpaca --start 2021-01-01   # Alpaca data instead
"""
import argparse
import json
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import (
    TRAINING_SYMBOLS, STOCK_SYMBOL, HISTORY_START, TEST_START, EMBARGO_BARS,
    DATA_SOURCE, CONFIDENCE_THRESHOLD, TARGET_AUC, TARGET_SHARPE, TARGET_MAX_DRAWDOWN,
)
from models.pipeline import load_history, build_panel, time_split, labelled
from models.trainer import ModelTrainer
from strategies.feature_engineering import FEATURE_COLUMNS, FORWARD_BARS, TARGET_THRESHOLD
from strategies.signal_generator import model_signals
from strategies.baselines import buy_and_hold
from backtesting.engine import BacktestEngine


def main():
    parser = argparse.ArgumentParser(description="Train the XGBoost model.")
    parser.add_argument("--symbols", nargs="+", default=None, help="Override TRAINING_SYMBOLS")
    parser.add_argument("--single", action="store_true", help=f"Train on {STOCK_SYMBOL} only")
    parser.add_argument("--source", default=DATA_SOURCE, choices=["binance", "alpaca"])
    parser.add_argument("--start", default=HISTORY_START, help="First date of history")
    parser.add_argument("--test-start", default=TEST_START, help="Hold-out starts here (all symbols)")
    parser.add_argument("--trials", type=int, default=40, help="Optuna trials (default: 40)")
    parser.add_argument("--no-refit", action="store_true",
                        help="Save the train-period model instead of refitting on all data")
    parser.add_argument("--report", default="reports/train_summary.json")
    args = parser.parse_args()

    symbols = [STOCK_SYMBOL] if args.single else [s.upper() for s in (args.symbols or TRAINING_SYMBOLS)]
    test_symbol = STOCK_SYMBOL

    print("=" * 64)
    print(f"Training XGBoost | {len(symbols)} symbol(s) | 15m | source: {args.source}")
    print(f"History from {args.start}   hold-out from {args.test_start} ({test_symbol})")
    print(f"Embargo {EMBARGO_BARS} bars | target: +{TARGET_THRESHOLD:.1%} within {FORWARD_BARS} bars")
    print("=" * 64)

    print("\n[1/6] Loading data ...")
    data = load_history(symbols, start=args.start, source=args.source)

    print("\n[2/6] Engineering features ...")
    panel = build_panel(data)

    print("\n[3/6] Splitting on calendar time (same cut-off for every symbol) ...")
    train_df, test_df = time_split(panel, args.test_start, test_symbols=[test_symbol])
    X_train, y_train = labelled(train_df)
    X_test, y_test = labelled(test_df)
    print(f"  train: {len(X_train):,} rows  {train_df.index.min():%Y-%m-%d} -> {train_df.index.max():%Y-%m-%d %H:%M}")
    print(f"  test : {len(X_test):,} rows  {test_df.index.min():%Y-%m-%d} -> {test_df.index.max():%Y-%m-%d %H:%M}")
    print(f"  positive rate  train {y_train.mean():.2%}   test {y_test.mean():.2%}")

    print("\n[4/6] Tuning + fitting on the training period ...")
    trainer = ModelTrainer()
    result = trainer.train_with_split(X_train, y_train, X_test, y_test,
                                      FEATURE_COLUMNS, n_tune_trials=args.trials)
    auc = result["test"]["roc_auc"]
    print(f"  ROC-AUC {auc:.4f} {'[MET]' if auc >= TARGET_AUC else '[MISSED]'} target >= {TARGET_AUC}")

    print(f"\n[5/6] Backtest on the hold-out ({test_symbol}, costs included) ...")
    prob = trainer.predict_proba(test_df)
    entry, exit_ = model_signals(prob, test_df["close"], test_df["Macro_SMA_4H"])
    engine = BacktestEngine()
    results, trades = engine.run(test_df, entry, exit_, confidence=prob)
    bt = engine.summary(results, trades)
    bh_engine = BacktestEngine(stop_loss=None, take_profit=None, min_hold_bars=0)
    bh_res, bh_trades = bh_engine.run(test_df, *buy_and_hold(len(test_df)))
    bh = bh_engine.metrics(bh_res, bh_trades)
    print(f"  Buy & hold    : {bh['total_return']:.2%}   Sharpe {bh['sharpe']:.3f}   Max DD {bh['max_drawdown']:.2%}")
    print(f"  Sharpe target {'[MET]' if bt['sharpe'] >= TARGET_SHARPE else '[MISSED]'}   "
          f"Max-DD target {'[MET]' if abs(bt['max_drawdown']) <= TARGET_MAX_DRAWDOWN else '[MISSED]'}")

    metadata = {
        "data_source": args.source,
        "symbols": symbols,
        "interval": "15m",
        "history_start": str(panel.index.min()),
        "history_end": str(panel.index.max()),
        "test_start": args.test_start,
        "test_symbol": test_symbol,
        "embargo_bars": EMBARGO_BARS,
        "forward_bars": FORWARD_BARS,
        "target_threshold": TARGET_THRESHOLD,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "best_params": result["best_params"],
        "cv_auc": result["cv_auc"],
        "holdout_classification": result["test"],
        "holdout_backtest": bt,
        "holdout_buy_and_hold": bh,
    }

    print("\n[6/6] Saving model ...")
    if args.no_refit:
        metadata["fitted_on"] = "training period only"
    else:
        X_all, y_all = labelled(panel)
        print(f"  Refitting on all {len(X_all):,} labelled rows with the tuned params ...")
        trainer.fit(X_all, y_all, result["best_params"], FEATURE_COLUMNS)
        metadata["fitted_on"] = f"all data {panel.index.min():%Y-%m-%d} -> {panel.index.max():%Y-%m-%d}"
    trainer.save(metadata)

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"  Summary written to {args.report}")

    print("\nTop features (gain share):")
    for i, (feat, score) in enumerate(trainer.get_feature_importance(top_n=10).items(), 1):
        print(f"  {i:2d}. {feat:16s} {score:.3f}")


if __name__ == "__main__":
    main()
