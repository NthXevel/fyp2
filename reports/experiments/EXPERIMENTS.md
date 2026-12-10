# Experiment log

Every experiment is written down here **before** it is run (design + success criteria),
and its result is added afterwards — including failures. Settings are not changed after
looking at results; any change becomes a new, separately logged experiment.

**Development period:** 2021-01-01 → 2025-12-31 (yearly walk-forward, models only see earlier data).
**Final hold-out:** 2026-01-01 → latest bar. Reported once per experiment, after the design is frozen.
**Costs (default):** Alpaca taker fee 0.25 % + 6 bps slippage/half-spread per side.

---

## E0 — 15m XGBoost classifier (baseline, already run)

Label "+0.5 % within 3 bars". Result: ROC-AUC ~0.71 but direction-only AUC ~0.52; the model
detects volatility, not direction. −3.4 % before costs, −97.7 % after (2021–2026).
See [`../RESULTS.md`](../RESULTS.md).

---

## A — Volatility-targeted buy & hold  *(pre-registered 2026-12-10, before running)*

**Hypothesis.** E0's real skill is forecasting volatility. Holding BTC with *less* exposure when
predicted volatility is high should improve risk-adjusted returns (volatility-managed portfolios).

**Design** (BTC/USD, daily rebalancing at 00:00 UTC, long-only, no leverage):
- Risk signal `s_d`, known at the close of day *d*:
  - **A1 – trailing volatility:** std of 15m log returns over the last 7 days (no model).
  - **A2 – E0 model:** mean of the walk-forward XGBoost `prob_up` over day *d*'s 96 bars
    (out-of-sample predictions from `scripts/evaluate.py`).
- Weight for day *d+1*: `w = min(1, median(s over all earlier days since 2021-01-01) / s_d)`;
  first 30 days `w = 1`. Only rebalance if `|w_new − w_old| ≥ 0.10`.
- Costs charged on traded notional. Daily returns close-to-close.
- **Controls:** buy & hold (w = 1); **constant exposure** at the same average weight as A2
  (tests whether *timing* adds value beyond simply holding less).
- Uncertainty: stationary block bootstrap (20-day blocks, 2,000 resamples) of daily returns
  for the Sharpe difference A2 − constant exposure.

**Success criteria (dev period):** A2 has (1) higher Sharpe than buy & hold, (2) smaller max
drawdown than buy & hold, and (3) higher Sharpe than constant exposure with the 90 % bootstrap
interval of the difference above 0. Also reported: does A2 beat A1 (does the model add
anything over plain trailing volatility)?

---

## B — 4-hour triple-barrier direction model  *(pre-registered 2026-12-10, before running)*

**Hypothesis.** A volatility-scaled, symmetric label removes the "busy market" shortcut, and a
slower timeframe plus order-flow (taker-buy) features let the model learn *direction*, with
moves large enough to cover costs.

**Data.** 15m Binance bars resampled to 4h (UTC 00/04/08/12/16/20), 6 pairs, 2019 →.

**Features** (16, all backward-looking): returns over 1/3/6/42 bars divided by 42-bar volatility;
volatility over 6 and 42 bars and their ratio; distance from EMA-12 and EMA-42; RSI-14;
taker-buy ratio (taker-buy volume / volume) now, its 6-bar mean and its 42-bar z-score;
log-volume 42-bar z-score; hour of day; day of week.

**Label (triple barrier).** At each 4h close: σ = std of 4h log returns over the last 42 bars,
horizon H = 6 bars (24 h), barriers at ±1 · σ · √H. Label = 1 if the upper barrier is touched
first, 0 if the lower is touched first, checked on 15m highs/lows over the next 24 h; timeouts
and same-15m-bar double touches are excluded from training and AUC.

**Model.** XGBoost; Optuna (30 trials, walk-forward CV) once on data before 2021; yearly
walk-forward retraining; embargo 12 bars (2 days). Baselines: logistic regression; XGBoost
**without** the taker-flow features (ablation); volatility-only score (should be ~0.5).

**Trading (BTC).** At a 4h close, if flat and p > 0.55: buy at next open with 95 % of equity;
exit at the first of the upper barrier (take-profit), lower barrier (stop-loss, assumed first if
both touched in a bar) or H bars (time exit at next open). Barriers fixed at entry. Compared
with buy & hold and random entries at the same frequency with the same exits (mean of 20 seeds).
Cost levels: gross, 0.15 % maker + 6 bps, 0.25 % taker + 6 bps.

**Success criteria (dev period):** (1) BTC direction AUC ≥ 0.55 on average with ≥ 4 of 5 years
above 0.52; (2) after-cost (0.25 %) Sharpe above both buy & hold and random timing.

---

# Results (added after running; designs above unchanged)

## A — result: ❌ failed 2 of 3 criteria  ([full report](A_vol_target.md))

| dev 2021–2025, after costs | Return | Sharpe | Max DD | Avg exposure |
|---|---:|---:|---:|---:|
| A2 vol-target (E0 model) | +142.5 % | 0.60 | −75.7 % | 96 % |
| A1 vol-target (trailing vol) | +168.2 % | 0.63 | −75.0 % | 94 % |
| Buy & hold | +202.1 % | 0.67 | −76.6 % | 100 % |

- Sharpe vs constant exposure: **−0.07 (90 % CI −0.13 to −0.02)**, significantly *worse*.
- The drawdown criterion is met only by 0.9 pp, which is negligible.
- **Why it failed:** the pre-registered rule only cuts exposure when the signal is above its *long-run* median, so
  average exposure stayed at 94–96 % and the strategy paid for 253 rebalances. BTC's big drawdown (2022) was a
  slow bear market, not a volatility spike, so volatility scaling could not avoid it.
- The model-based signal (A2) was **not** better than plain trailing volatility (A1): −0.04, CI −0.11 to +0.03.
- Hold-out 2026: A2 −34.9 % vs buy & hold −42.5 % (max DD −46 % vs −56 %), but the Sharpe difference
  (+0.04, CI −0.28 to +0.24) is not significant.

## B — result: ❌ failed 3 of 4 criteria  ([full report](B_triple_barrier.md))

| BTC | 2021 | 2022 | 2023 | 2024 | 2025 | dev mean | 2026 hold-out |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost direction AUC | 0.567 | 0.511 | 0.511 | 0.564 | 0.524 | **0.536** | 0.526 |
| XGBoost without taker flow | 0.570 | 0.501 | 0.508 | 0.561 | 0.515 | 0.531 | 0.515 |
| Logistic regression | 0.519 | 0.546 | 0.572 | 0.558 | 0.537 | 0.546 | 0.518 |
| Volatility only | 0.463 | 0.474 | 0.464 | 0.537 | 0.471 | 0.482 | 0.490 |

- **The label fix worked:** volatility alone now scores ~0.48 instead of ~0.70, so the busy-market shortcut is gone.
- **A small real directional signal exists:** before costs the strategy made **+126 %** (Sharpe 0.65) vs **+5.5 %**
  (Sharpe 0.16) for random entries with the same exits; in the 2026 hold-out −13.5 % vs −24.0 % random.
- **It is far too small for costs:** 1,093 trades in 5 years; after 0.15 % maker fees −97.0 %, after 0.25 % taker −99.6 %.
  The average gross gain per trade (~0.07 %) is a tenth of the ~0.6 % round-trip cost.
- **Taker-buy order flow added almost nothing** (+0.005 AUC). Logistic regression was slightly better and more
  stable than XGBoost (not a pre-registered comparison; treat as a hypothesis).

## What this suggests next (new experiments, to be pre-registered before running)

1. **B′ — trade much less:** daily bars, wider barriers (k = 2–3) and only the most confident signals, so that
   expected gain per trade is several times the cost. Logistic regression as the main model.
2. **A′ — a real volatility target:** fixed annual-volatility target (e.g. 40 %) instead of the long-run median,
   with a minimum hold period to keep turnover low.

---

## B′ — daily, low-frequency direction model  *(pre-registered 2026-12-10, before running)*

**Hypothesis.** B found a small real direction signal that was ~10× too small for costs. Using daily
bars, a 10-day horizon (barriers ≈ ±1 daily-σ·√10, roughly ±8–10 % for BTC, about 15× the round-trip
cost) and only the most confident signals should make the expected gain per trade exceed costs.

**Data.** 15m Binance bars resampled to UTC days, 6 pairs, 2019 →.

**Features** (15, backward-looking): returns over 1/5/20/60 days divided by 60-day volatility;
volatility over 10 and 60 days and their ratio; distance from EMA-20 and EMA-60 (in 60-day σ units);
RSI-14; taker-buy ratio, its 5-day mean and 60-day z-score; log-volume 60-day z-score; day of week.

**Label.** Triple barrier: σ = std of daily log returns over 60 days, H = 10 days, barriers ±1·σ·√H,
first touch checked on 15m highs/lows; timeouts / double touches excluded. Embargo 20 days.

**Model.** **Logistic regression is the main model** (B: more stable than XGBoost). XGBoost (Optuna, 30
trials, pre-2021 data only) is reported as secondary. Yearly walk-forward retraining as before.

**Trading (BTC).** Enter at the next day's open when the model's probability is at or above the
**80th percentile of its own out-of-sample predictions over the previous 365 days** (past only; first 60
days of 2021: no trades). Exits: upper barrier, lower barrier (SL first if both in a bar), or 10 days.
95 % position. Compared with buy & hold and random entries (same rate, same exits, 20 seeds).

**Success criteria (dev 2021–2025, logistic regression):** (1) BTC direction AUC ≥ 0.55 on average;
(2) after-cost (0.25 % taker) Sharpe above buy & hold **and** above random entries; (3) block-bootstrap
90 % CI of the daily Sharpe difference vs buy & hold above 0.

---

## A′ — fixed volatility target with low turnover  *(pre-registered 2026-12-10, before running)*

**Hypothesis.** A barely de-risked because its target was the long-run median. A fixed target of
**40 % annualised volatility** (BTC typically runs at 50–70 %) should cut exposure meaningfully in
turbulent periods; a minimum holding period keeps costs low.

**Design** (BTC/USD, daily decisions at 00:00 UTC, long-only, no leverage):
- `w = min(1, 0.40 / σ̂)` where σ̂ is a forecast of annualised volatility known at the close of day d:
  - **A′1 – trailing:** std of 15m log returns over the last 7 days, annualised (√(96·365)).
  - **A′2 – model-enhanced:** OLS forecast of the next 7 days' realised volatility from
    log(trailing σ) and log(daily mean E0 `prob_up`), fitted on past data only (expanding window,
    refitted every 30 days, only on days whose 7-day outcome is already known); A′1 is used until
    90 days of training pairs exist.
- Rebalance only if `|Δw| ≥ 0.20` **and** at least 7 days since the last rebalance.
- Costs 0.25 % + 6 bps per side on traded notional.
- **Controls:** buy & hold; constant exposure equal to A′1's average dev-period weight.

**Success criteria (dev 2021–2025):** (1) A′1 Sharpe above constant exposure with the 90 % block-bootstrap
CI of the difference above 0; (2) A′1 max drawdown at least 10 percentage points smaller than buy & hold.
Secondary: A′2 − A′1 Sharpe difference with CI above 0 would mean the model adds value.

---

# Results for B′ and A′ (added after running; designs above unchanged)

Code changes made for these runs (generalising the barrier code, a minimum-hold option in the weights
backtest) were checked to reproduce experiments A and B exactly (max difference 0.0).

## B′ — result: ❌ failed all 3 criteria  ([full report](Bp_daily_barrier.md))

- **Main model (logistic regression) has no directional skill on daily bars:** BTC AUC 0.452, 0.435, 0.550,
  0.621, 0.452 → mean **0.502**. After taker costs −47.8 % (Sharpe −0.28) vs buy & hold +187 % (0.66);
  Sharpe difference vs buy & hold −0.93 (90 % CI −1.54 to −0.28).
- **Costs are no longer the problem:** 93 trades in 5 years; barriers ≈ ±9.5 %, round-trip cost ≈ 0.6 %.
  Gross result was already only −12.2 %.
- **Secondary model (XGBoost) did better, but this is NOT a confirmed result:** +34.2 % after taker costs
  (Sharpe 0.35, max DD −41.8 %; +127.9 % gross vs +14.8 % for random entries) — still well below buy & hold's
  Sharpe 0.66. It was the secondary model, it is being singled out *after* seeing the results, and it rests on
  only 95 trades. In the 2026 hold-out it lost −9.2 % vs buy & hold −41.4 % and random −19.3 %, mostly by
  being out of the market (24 % exposure) during a falling year.
- **Small samples:** only 155–233 resolved BTC events per year, so a single year's AUC has a standard error of
  roughly ±0.04; the large year-to-year swings (and the swinging "volatility only" AUC) are mostly noise and regime.

## A′ — result: ❌ failed all 3 criteria  ([full report](Ap_vol_target.md))

| dev 2021–2025, after costs | Return | Sharpe | Max DD | Avg exposure | Rebalances |
|---|---:|---:|---:|---:|---:|
| A′1 40 % target, trailing vol | +114.2 % | 0.58 | −66.9 % | 75 % | 80 |
| A′2 40 % target, model forecast | +167.8 % | 0.69 | −62.2 % | 74 % | 83 |
| Buy & hold | +202.1 % | 0.67 | −76.6 % | 100 % | 1 |
| Constant exposure (control) | +151.5 % | 0.63 | −67.0 % | 81 % | 1 |

- The fixed target worked mechanically: volatility came down to exactly 40 % and exposure averaged 75 %.
- But A′1's Sharpe was *not* better than simply holding less (−0.05, CI −0.29 to +0.19), and its drawdown was
  9.7 pp smaller than buy & hold — just short of the 10 pp criterion.
- **The model-based forecast (A′2) was the best risk-adjusted strategy of all experiments** (Sharpe 0.69,
  drawdown 14 pp smaller than buy & hold), and beat trailing volatility by +0.11 Sharpe — but the 90 % CI
  (−0.01 to +0.23) includes zero, and in the 2026 hold-out the edge vanished (+0.01).
- **Disclosure:** the constant-exposure control used the same 20 % band / 7-day rule, so it drifted from 75 % to
  an average of 81 % exposure. Sharpe is roughly unaffected by a constant scaling of exposure, so the Sharpe
  comparison stands, but its return and drawdown are slightly higher than a strict 75 % control would give.

## Overall conclusion after five experiments (E0, A, B, B′, A′)

None met its pre-registered criteria. The consistent picture: price/volume indicators carry a weak, unstable
directional signal for BTC; at 15m–4h it is destroyed by costs, and at daily frequency the main model finds
nothing. The model's genuine skill is volatility forecasting, which gave a promising but statistically
inconclusive improvement in risk-adjusted returns (A′2). Two secondary observations — daily XGBoost (B′) and
model-based volatility targeting (A′2) — were selected after seeing results, so they can only be confirmed on
data that did not exist when they were chosen: forward (paper) trading from 2027 onward.
