# QuantLearn — XGBoost Intraday Crypto Trading Bot

A complete, end-to-end quantitative trading system: multi-year 15-minute crypto
data → stationary technical features → XGBoost classifier → cost-aware,
leakage-controlled backtest → live **paper** trading on Alpaca with a
PostgreSQL trade log and a Streamlit dashboard.

Originally built as my Final Year Project (FYP2, Software Engineering, TAR UMT),
then re-evaluated with a stricter research methodology (see
[What changed since FYP2](#what-changed-since-the-fyp2-submission)).

> ⚠️ **Educational project. Paper trading only.** Nothing here is financial
> advice. The evaluation below shows that this strategy **does not** make money
> after realistic trading costs.

## Key findings

Yearly walk-forward test, **2021-01 → 2026-12, BTC/USD, every bar predicted by a model trained only on earlier data**
(full tables: [`reports/RESULTS.md`](reports/RESULTS.md)).

1. **The model's AUC is real, but it detects volatility, not direction.** Mean out-of-sample ROC-AUC is **0.712**, yet the
   `Volatility_14` feature *on its own* scores **0.697**, and the model's "up" probability ranks *down*-moves almost as well
   (**0.694**). Among bars that really moved > 0.5 %, it tells up from down with AUC **0.520** (0.5 = coin flip).
2. **Its trade timing is no better than random, even before costs.** Gross return **−3.4 %** vs **−5.7 %** for random entries
   with the same frequency; buy & hold made **+71.6 %** and a plain EMA 50/200 crossover **+107.9 %**.
3. **Costs destroy it.** With Alpaca-level costs (0.25 % fee + 6 bps per side) the strategy loses **−97.7 %** over 2,689
   trades — a 0.5 % target move barely exceeds the ~0.6 % round-trip cost.
4. **Accuracy was the wrong metric.** On the 2025–26 hold-out the model scores 88.6 % accuracy, *below* the 93.4 %
   of always answering "no" — while its ROC-AUC is 0.743.

| BTC, 2021-01 → 2026-12 out-of-sample | Return before costs | Return after Alpaca costs | Sharpe after costs | Trades |
|---|---:|---:|---:|---:|
| XGBoost (bot rules) | −3.4 % | −97.7 % | −7.48 | 2,689 |
| Logistic regression (same rules) | −15.9 % | −86.0 % | −4.22 | 1,050 |
| Random timing (same frequency, mean of 20) | −5.7 % | −100.0 % | −23.78 | 8,087 |
| EMA 50/200 crossover | +107.9 % | −94.8 % | −1.16 | 627 |
| Buy & hold | +71.6 % | +70.6 % | 0.44 | 1 |

![Out-of-sample equity curves](reports/oos_equity_curves.png)
![ROC-AUC by year](reports/auc_by_year.png)

**Production model** (`scripts/train.py`): tuned on 2019-01 → 2024-12 (all 6 pairs), tested on BTC 2025-01 → 2026-12:
ROC-AUC **0.743**, PR-AUC 0.175 (2.6× the 6.6 % base rate), backtest −47.5 % vs buy & hold −44.2 %, of which
$39.0 k of the $47.5 k loss was fees. The saved model is then refitted on all data through 2026-12-09
(details in [`reports/train_summary.json`](reports/train_summary.json)).

Every number above is reproducible: `python -m scripts.download_data && python -m scripts.evaluate` (two runs gave
identical results).

### Follow-up experiments

Each experiment is pre-registered (design and success criteria written down before running), with 2026 kept as a
final hold-out — see [`reports/experiments/EXPERIMENTS.md`](reports/experiments/EXPERIMENTS.md).

| Experiment | Idea | Result |
|---|---|---|
| **A** — volatility-targeted buy & hold | Use the model's volatility skill to hold less BTC when risk is high | ❌ Sharpe 0.60 vs 0.67 buy & hold; the rule barely de-risked (avg. exposure 96 %) |
| **B** — 4h triple-barrier direction model | Symmetric, volatility-scaled label + order-flow features, 24 h horizon | ❌ Volatility shortcut removed (vol-only AUC 0.48) and a small real direction signal found (AUC 0.536; +126 % before costs vs +5.5 % random), but far too small to cover fees (−99.6 % after costs) |
| **B′** — daily, low-frequency direction model | 10-day horizon, ±9.5 % barriers, only top-20 % signals (93 trades in 5 years) | ❌ Costs no longer dominate, but the main model (logistic regression) has no daily direction skill (AUC 0.502). *Unconfirmed:* the secondary XGBoost made +34 % after costs (Sharpe 0.35, still below buy & hold's 0.66) |
| **A′** — fixed 40 % volatility target | Real volatility target, rebalance only on ≥ 20 pp changes, ≥ 7 days apart | ❌ Not better than simply holding less BTC (Sharpe 0.58 vs 0.63). *Unconfirmed:* the model-based forecast version had the best risk-adjusted result (Sharpe 0.69 vs 0.67, drawdown −62 % vs −77 %), but its edge is not statistically significant |

**Overall:** none of the five experiments met its pre-registered criteria. Price/volume indicators carry a weak,
unstable directional signal for BTC that costs destroy at 15m–4h and the main model cannot find at daily frequency;
the model's real skill is volatility forecasting, which gives a promising but inconclusive risk improvement. The two
unconfirmed observations can only be tested on new data, e.g. forward paper trading from 2027.

---

## How it works

```
Binance public data (2019 → today, 6 pairs, 15m)          Yahoo Finance (latest bars)
        │                                                         │
        ▼                                                         ▼
 features per symbol ──► time split (one cut-off date) ──► XGBoost ──► prob_up
 (9 stationary features)    + 1-day embargo                 (Optuna,         │
                                                            walk-forward CV)  ▼
                                    shared strategy rules (strategies/signal_generator.py)
                                    BUY  prob_up > 0.55 and price > 4h SMA
                                    SELL prob_up < 0.45, after ≥ 8 bars; SL 2 % / TP 1.5 %
                                         │                                │
                                         ▼                                ▼
                         backtesting/engine.py                 scripts/run_bot.py → Alpaca (paper)
                         next-bar fills, fees, spread,         PostgreSQL log → Streamlit dashboard
                         slippage, intrabar SL/TP
```

**Label.** `1` if the close 3 bars (45 min) later is more than **+0.5 %** above the current close, else `0`.

**Features** (all relative, so they work across price levels and coins): 1-bar return, distance from EMA-10 / EMA-20,
14-bar volatility, lagged returns (1 and 3 bars), z-scored RSI-14, price-normalised MACD line and histogram.

**Data.** Training/research uses Binance spot USDT pairs (BTC, ETH, SOL, BNB, ADA, XRP) from 2019 — about
278 k bars per coin, SHA-256-verified, with exchange outages filled as flat zero-volume bars. The live bot trades
BTC/USD on Alpaca; the features are scale-free, so the USDT/USD difference does not matter.

## Methodology and leakage controls

| Risk | Control | Where |
|---|---|---|
| Other coins "leaking" the test period (crypto moves together) | **One calendar cut-off for every symbol** | `models/pipeline.py::time_split` |
| Labels near the cut-off looking into the test window | **96-bar (1-day) embargo**, must be ≥ the 3-bar label horizon | `time_split`, `WalkForwardCV` |
| CV folds splitting rows of the same timestamp | **Walk-forward CV on unique timestamps**, purge gap in bars | `models/trainer.py::WalkForwardCV` |
| Tuning on test data | Optuna sees only data before the test period | `scripts/evaluate.py`, `scripts/train.py` |
| Look-ahead in features | Every feature is backward-looking; **unit-tested** by recomputing on truncated data | `tests/test_features.py` |
| Last bars mislabelled as "no move" | Unknown future → label is `NaN` and dropped | `strategies/feature_engineering.py` |
| Fill at a price you couldn't get | Decide on bar *t* close, fill at bar *t+1* open | `backtesting/engine.py` |
| Ignoring costs | Fee + half-spread + slippage on every fill; cost sensitivity reported | `backtesting/engine.py`, `scripts/evaluate.py` |
| Optimistic stops | If SL and TP are both touched in one bar, **SL is assumed first**; gap-downs fill at the open | `backtesting/engine.py` |
| Misleading accuracy | Report ROC-AUC, PR-AUC vs base rate, and direction-only AUC | `models/evaluation.py` |
| Wrong Sharpe scaling | Annualised with **35,040** 15-min bars/year (24/7 crypto) | `config/settings.py::bars_per_year` |
| Backtest ≠ live bot | Backtest and bot share the same rules (threshold, trend filter, 8-bar hold, SL/TP) | `strategies/signal_generator.py::model_signals` |
| Predicting on an unfinished candle | Live bot and dashboard drop the still-forming bar | `feature_engineering.py::drop_incomplete_bar` |

## What changed since the FYP2 submission

The original FYP2 version (February 2026, preserved in
[`notebooks/fyp2_original_experiments.ipynb`](notebooks/fyp2_original_experiments.ipynb)) reported a test accuracy of
58.7 %, AUC 0.63 and Sharpe 0.13 on ~12 days of BTC. Re-examining it found:

1. **Cross-asset look-ahead** — only the last 20 % of BTC was held out; ETH/SOL/BNB/ADA/XRP for the *same dates* stayed in training.
2. **CV gap too small** — `gap=5` rows on a 6-coin interleaved table is less than one bar, while labels look 3 bars ahead.
3. **Accuracy vs an imbalanced label** — always predicting "no" scored 85.8 %, so "accuracy ≥ 55 % [MET]" was meaningless.
4. **Sharpe annualised with US-stock hours** (26 × 252 bars) instead of 24/7 crypto (96 × 365) — understated by ~2.3×.
5. **Too little data** — Yahoo only serves 59 days of 15m bars (~45 trades in the test).
6. **No baselines** to compare against.
7. **Backtest rules differed from the live bot** (exit threshold, hold period, no trend filter).
8. **Live bot predicted on the still-forming candle**, a bar type the model never saw in training.
9. Smaller bugs: last 3 bars labelled `0` instead of unknown, `--source alpaca` crashed (missing method), the dashboard's
   *Close All Positions* confirmation could never fire, a committed `.bot.pid` could make *Stop Bot* kill an unrelated
   process, the bot recorded an entry price even when Alpaca rejected the order, and the README described old settings.

All of these are fixed, and most are covered by tests in [`tests/`](tests/).

## Project structure

```
fyp2/
├── config/settings.py              # All settings (env-overridable): symbols, dates, costs, rules, targets
├── utils/
│   ├── binance_data.py             # Binance public-data downloader (checksums, ms/µs timestamps, gap filling)
│   ├── data_fetcher.py             # Yahoo (live bars) and Alpaca crypto bars
│   └── db_connector.py             # PostgreSQL helpers (trade log, predictions, backtest metrics)
├── strategies/
│   ├── feature_engineering.py      # 9 stationary features, label, drop_incomplete_bar
│   ├── signal_generator.py         # Shared BUY/SELL rules + position sizing + SL/TP
│   ├── baselines.py                # Buy & hold, trend filter only, EMA crossover, random timing
│   └── triple_barrier.py           # 4h/daily features + triple-barrier labels (experiments B, B′)
├── models/
│   ├── pipeline.py                 # load_history → build_panel → time_split
│   ├── trainer.py                  # Time-aware WalkForwardCV, Optuna tuning, save/load with metadata
│   ├── evaluation.py               # ROC-AUC, PR-AUC, base rate, precision@threshold
│   ├── predictor.py                # Convenience wrapper for live predictions
│   ├── db_models.py                # SQLAlchemy ORM tables
│   └── saved/xgboost_model.pkl     # Model used by the bot/dashboard (+ training metadata)
├── backtesting/
│   ├── engine.py                   # Event-driven backtest: next-bar fills, costs, SL/TP, time exits
│   └── weights.py                  # Exposure-based backtest + block-bootstrap Sharpe tests
├── execution/alpaca_executor.py    # Alpaca order management (paper by default)
├── monitoring/                     # Streamlit dashboard, bot process manager, trade logger
├── scripts/
│   ├── download_data.py            # Binance history → data/binance/*.parquet (or Yahoo → PostgreSQL)
│   ├── evaluate.py                 # Yearly walk-forward research evaluation → reports/
│   ├── experiment_vol_target.py    # Experiment A (volatility-targeted buy & hold)
│   ├── experiment_triple_barrier.py # Experiment B (4h triple-barrier model)
│   ├── experiment_daily_barrier.py # Experiment B′ (daily, low-frequency model)
│   ├── experiment_vol_target_v2.py # Experiment A′ (fixed 40 % volatility target)
│   ├── train.py                    # Train + hold-out test + refit the production model
│   ├── run_bot.py                  # Live paper-trading loop
│   └── accumulate_data.py          # Append recent Yahoo bars to PostgreSQL
├── reports/                        # RESULTS.md, CSV tables, figures, train_summary.json
├── tests/                          # pytest suite (no network or database needed)
└── notebooks/                      # Archived original FYP2 notebook
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

Research and training need **no API keys** (Binance public data). For the live bot/dashboard, copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (or create `.env`) and fill in your **paper**
Alpaca keys and a PostgreSQL `DATABASE_URL`. These files are git-ignored — never commit them.

## Usage

```bash
python -m pytest                          # run the tests (~5 s)

python -m scripts.download_data           # download 2019 → today for all 6 pairs (~55 MB, a few minutes)
python -m scripts.evaluate                # walk-forward evaluation → reports/RESULTS.md (~3 min on 20 cores)
python -m scripts.train                   # train + hold-out test + refit → models/saved/xgboost_model.pkl (~10 min)

python -m scripts.run_bot                 # live PAPER trading loop (needs Alpaca keys + database)
streamlit run monitoring/dashboard.py     # dashboard
```

Useful options: `scripts.evaluate --first-year 2022 --trials 20`, `scripts.train --test-start 2024-07-01 --no-refit`,
`scripts.train --source alpaca --start 2021-01-01`, `scripts.download_data --symbols BTC/USD --start 2021-01-01`.

## Configuration

All values live in [`config/settings.py`](config/settings.py) and can be overridden with environment variables.

| Setting | Default | Meaning |
|---|---|---|
| `TRAINING_SYMBOLS` | BTC, ETH, SOL, BNB, ADA, XRP | Pairs the model learns from |
| `STOCK_SYMBOL` | `BTC/USD` | Pair the bot trades / is tested on |
| `HISTORY_START` / `TEST_START` | 2019-01-01 / 2025-01-01 | Training history and hold-out start (`scripts.train`) |
| `EMBARGO_BARS` | 96 | Bars purged between training and test (≥ label horizon) |
| `CONFIDENCE_THRESHOLD` | 0.55 | BUY if prob_up > 0.55, SELL if prob_up < 0.45 |
| `MIN_HOLD_BARS` | 8 | Model SELL ignored for 8 bars (2 h) after a BUY |
| `USE_TREND_FILTER` | true | Only BUY when price > 4-hour SMA |
| `STOP_LOSS_PCT` / `TAKE_PROFIT_PCT` | 2 % / 1.5 % | Per-order exits |
| `MIN_PCT_ALLOCATION` / `MAX_PCT_ALLOCATION` | 10 % / 95 % | Position size scales with confidence |
| `TRANSACTION_COST` | 0.25 % per side | Alpaca crypto taker fee (tier 1) — check Alpaca's current schedule |
| `SLIPPAGE_BPS` / `SPREAD_BPS` | 5 / 2 | Extra execution cost per fill (half-spread used) |
| `TARGET_AUC` / `TARGET_SHARPE` / `TARGET_MAX_DRAWDOWN` | 0.55 / 0.5 / 10 % | Project targets |

## Limitations and next steps

- **The label mixes volatility with direction.** "Up > 0.5 % in 45 min" happens mostly when markets are busy, so the
  model learns *when* big moves happen far better than *which way*. Better targets: direction conditional on a move,
  volatility-scaled thresholds (e.g. triple-barrier labels), or longer horizons.
- **Costs dominate at this frequency.** A 0.5 % target vs ~0.6 % round-trip cost on Alpaca leaves no room. Maker
  (limit) orders, fewer and larger-horizon trades, or a cheaper venue would be needed.
- **Features are basic price/volume indicators.** Order-book, funding-rate, on-chain or cross-asset features were not tried.
- **One fixed decision threshold.** It was not tuned (to avoid fitting the test set); a validation-based threshold or
  probability calibration could help.
- Backtest fills assume the bar open plus fixed slippage; no market-impact model.

## License

Educational use only.
