"""
Backtesting engine for evaluating trading strategies on historical data.

Design:
- Strategy-agnostic: takes boolean ENTRY / EXIT signal arrays, so the
  XGBoost strategy and the baselines (buy & hold, trend filter, logistic
  regression, ...) all run through the same execution and cost model.
- Signals are evaluated on bar t's CLOSE and filled at bar t+1's OPEN.
- Costs: per-side fee + half-spread + slippage on every fill.
- Intrabar stop-loss / take-profit using high/low. If both are touched in
  the same bar we assume the stop-loss happened first (conservative).
- Long-only, one position at a time (same as the live bot).
- Sharpe annualised with the correct bar count for 24/7 crypto markets.
- No database needed unless persist=True.
"""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

from config.settings import (
    STOP_LOSS_PCT, TAKE_PROFIT_PCT,
    TARGET_SHARPE, TARGET_MAX_DRAWDOWN,
    MIN_PCT_ALLOCATION, MAX_PCT_ALLOCATION,
    CONFIDENCE_THRESHOLD, MIN_HOLD_BARS,
    TRANSACTION_COST, SLIPPAGE_BPS, SPREAD_BPS,
    bars_per_year,
)

# 15-minute bars in a 24/7 crypto year: 96 * 365 = 35,040
BARS_PER_YEAR = bars_per_year('15m', crypto=True)


class BacktestEngine:
    """Long-only backtest engine with next-bar execution, sizing, costs and SL/TP."""

    def __init__(
        self,
        initial_capital=100_000,
        transaction_cost=TRANSACTION_COST,
        min_pct=MIN_PCT_ALLOCATION,
        max_pct=MAX_PCT_ALLOCATION,
        stop_loss=STOP_LOSS_PCT,
        take_profit=TAKE_PROFIT_PCT,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        slippage_bps=SLIPPAGE_BPS,
        spread_bps=SPREAD_BPS,
        periods_per_year=BARS_PER_YEAR,
        min_hold_bars=MIN_HOLD_BARS,
        max_hold_bars=None,
    ):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.min_pct = min_pct
        self.max_pct = max_pct
        self.stop_loss = stop_loss          # None disables
        self.take_profit = take_profit      # None disables
        self.confidence_threshold = confidence_threshold
        self.slippage_bps = slippage_bps
        self.spread_bps = spread_bps
        self.periods_per_year = periods_per_year
        self.min_hold_bars = min_hold_bars
        self.max_hold_bars = max_hold_bars  # None disables the time exit
        self._last_run_id = None

    # ── Execution prices ─────────────────────────────────────────────
    @property
    def _execution_impact(self) -> float:
        """One-sided execution penalty: half-spread + slippage."""
        return (self.spread_bps / 20000.0) + (self.slippage_bps / 10000.0)

    def _position_dollars(self, capital: float, confidence: float | None) -> float:
        """Confidence-scaled allocation (same formula as SignalGenerator); fixed max_pct if no confidence."""
        if confidence is None or np.isnan(confidence):
            return capital * self.max_pct
        scale = (confidence - self.confidence_threshold) / (1.0 - self.confidence_threshold)
        scale = max(0.0, min(1.0, scale))
        investment = capital * (self.min_pct + scale * (self.max_pct - self.min_pct))
        return min(investment, capital)

    # ── Main loop ────────────────────────────────────────────────────
    def run(
        self,
        test_df: pd.DataFrame,
        entry_signals,
        exit_signals,
        confidence=None,
        stop_pct=None,
        take_pct=None,
        symbol="BTC/USD",
        run_id=None,
        persist=False,
    ):
        """
        Execute a long-only backtest.

        Args:
            test_df:        OHLC bars (needs 'open' and 'close'; 'high'/'low' for SL/TP).
            entry_signals:  bool per bar — open a position at the NEXT bar's open.
            exit_signals:   bool per bar — close the position at the NEXT bar's open
                            (ignored until the position is min_hold_bars old).
            confidence:     optional per-bar probability used for position sizing.
            stop_pct / take_pct: optional per-bar stop-loss / take-profit distances
                            (fractions of the entry price) fixed at entry from the
                            signal bar; override the engine-wide stop_loss / take_profit.

        Returns:
            (results, trade_log): per-bar portfolio values and the fills.
        """
        n = len(test_df)
        entry = np.asarray(entry_signals, dtype=bool)
        exit_ = np.asarray(exit_signals, dtype=bool)
        conf = None if confidence is None else np.asarray(confidence, dtype=float)
        sl_arr = None if stop_pct is None else np.asarray(stop_pct, dtype=float)
        tp_arr = None if take_pct is None else np.asarray(take_pct, dtype=float)
        trade_sl, trade_tp = self.stop_loss, self.take_profit
        if len(entry) != n or len(exit_) != n or (conf is not None and len(conf) != n):
            raise ValueError("test_df and all signal arrays must have the same length")

        opens = test_df["open"].to_numpy(float) if "open" in test_df else test_df["close"].to_numpy(float)
        closes = test_df["close"].to_numpy(float)
        highs = test_df["high"].to_numpy(float) if "high" in test_df else closes
        lows = test_df["low"].to_numpy(float) if "low" in test_df else closes
        dates = test_df.index
        impact = self._execution_impact
        fee = self.transaction_cost

        capital = float(self.initial_capital)
        shares = 0.0
        entry_price = 0.0
        entry_cost = 0.0
        entry_date = None
        bars_held = 0
        pending = None            # ("buy", (confidence, sl, tp)) or ("sell", reason)
        values = np.empty(n)
        in_market = np.zeros(n, dtype=bool)
        trades: list[dict] = []
        fees_paid = 0.0

        def close_position(i, price, reason):
            nonlocal capital, shares, entry_price, bars_held, fees_paid
            gross = shares * price
            fees_paid += gross * fee
            revenue = gross * (1.0 - fee)
            capital += revenue
            pnl = revenue - entry_cost
            trades.append({
                "entry_date": entry_date, "exit_date": dates[i], "reason": reason,
                "entry_price": entry_price, "exit_price": price, "shares": shares,
                "cost": entry_cost, "proceeds": revenue, "pnl": pnl,
                "trade_return": pnl / entry_cost if entry_cost else 0.0,
                "bars_held": bars_held,
            })
            shares, entry_price, bars_held = 0.0, 0.0, 0

        for i in range(n):
            # 1) Fill the order decided at the previous bar's close, at this bar's open
            if pending is not None:
                side, payload = pending
                if side == "buy" and shares == 0:
                    order_conf, trade_sl, trade_tp = payload
                    price = opens[i] * (1.0 + impact)
                    dollars = self._position_dollars(capital, order_conf)
                    qty = dollars / (price * (1.0 + fee))
                    if qty > 0:
                        cost = qty * price * (1.0 + fee)
                        fees_paid += qty * price * fee
                        capital -= cost
                        shares, entry_price, entry_cost = qty, price, cost
                        entry_date, bars_held = dates[i], 0
                elif side == "sell" and shares > 0:
                    close_position(i, opens[i] * (1.0 - impact), payload)
                pending = None

            # 2) Intrabar stop-loss / take-profit (stop-loss checked first)
            if shares > 0:
                if trade_sl is not None and lows[i] <= entry_price * (1.0 - trade_sl):
                    level = min(entry_price * (1.0 - trade_sl), opens[i])  # gap-down fills at the open
                    close_position(i, level * (1.0 - impact), "SL")
                elif trade_tp is not None and highs[i] >= entry_price * (1.0 + trade_tp):
                    level = entry_price * (1.0 + trade_tp)
                    close_position(i, level * (1.0 - impact), "TP")

            # 3) Mark to market at the close
            values[i] = capital + shares * closes[i]
            in_market[i] = shares > 0
            if shares > 0:
                bars_held += 1

            # 4) Decide at the close, execute at the next open
            if i < n - 1:
                if shares == 0 and entry[i]:
                    pending = ("buy", (
                        None if conf is None else conf[i],
                        self.stop_loss if sl_arr is None else sl_arr[i],
                        self.take_profit if tp_arr is None else tp_arr[i],
                    ))
                elif shares > 0 and self.max_hold_bars is not None and bars_held >= self.max_hold_bars:
                    pending = ("sell", "TIME")
                elif shares > 0 and bars_held >= self.min_hold_bars and exit_[i]:
                    pending = ("sell", "SIGNAL")

        # 5) Close anything still open at the final close
        if shares > 0:
            close_position(n - 1, closes[-1] * (1.0 - impact), "END")
            values[-1] = capital

        results = pd.DataFrame({"PortfolioValue": values, "InMarket": in_market}, index=dates)
        trade_log = pd.DataFrame(trades)
        self._last_fees = fees_paid
        self._last_run_id = run_id or f"backtest-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid4().hex[:8]}"

        if persist and not trade_log.empty:
            self._persist_trade_log(trade_log, symbol=symbol, run_id=self._last_run_id)
        return results, trade_log

    # ── Persistence (optional) ───────────────────────────────────────
    @staticmethod
    def _persist_trade_log(trade_log: pd.DataFrame, symbol: str, run_id: str) -> None:
        """Write backtest fills to the trade_logs table (needs DATABASE_URL)."""
        from utils.db_connector import init_database, insert_trade_log

        init_database()
        for _, t in trade_log.iterrows():
            for when, action, price, investment in (
                (t["entry_date"], "BUY", t["entry_price"], t["cost"]),
                (t["exit_date"], f"SELL ({t['reason']})", t["exit_price"], 0.0),
            ):
                ts = pd.Timestamp(when).to_pydatetime()
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                insert_trade_log(
                    event_time=ts, symbol=symbol, action=action,
                    qty=float(t["shares"]), price=float(price),
                    confidence=0.0, investment=float(investment), capital=0.0,
                    venue="backtest", mode="backtest", run_id=run_id,
                )

    # ── Metrics ──────────────────────────────────────────────────────
    @staticmethod
    def calc_sharpe(returns, periods=BARS_PER_YEAR):
        """Annualised Sharpe ratio (risk-free rate 0) from bar-level returns."""
        returns = pd.Series(returns).dropna()
        if len(returns) == 0 or returns.std() == 0:
            return 0.0
        return float(np.sqrt(periods) * returns.mean() / returns.std())

    @staticmethod
    def calc_max_drawdown(portfolio_values):
        """Maximum drawdown from a portfolio value series (negative number)."""
        pv = pd.Series(portfolio_values)
        drawdown = (pv - pv.cummax()) / pv.cummax()
        return float(drawdown.min())

    def metrics(self, results: pd.DataFrame, trade_log: pd.DataFrame) -> dict:
        """Performance metrics for one backtest run."""
        pv = results["PortfolioValue"]
        bar_ret = pv.pct_change().dropna()
        years = len(pv) / self.periods_per_year
        total = pv.iloc[-1] / self.initial_capital - 1
        cagr = (pv.iloc[-1] / self.initial_capital) ** (1 / years) - 1 if years > 0 and pv.iloc[-1] > 0 else float("nan")
        n_trades = len(trade_log)
        return {
            "final_capital": float(pv.iloc[-1]),
            "total_return": float(total),
            "cagr": float(cagr),
            "ann_volatility": float(bar_ret.std() * np.sqrt(self.periods_per_year)),
            "sharpe": self.calc_sharpe(bar_ret, self.periods_per_year),
            "max_drawdown": self.calc_max_drawdown(pv),
            "num_trades": int(n_trades),
            "win_rate": float((trade_log["pnl"] > 0).mean()) if n_trades else float("nan"),
            "avg_trade_return": float(trade_log["trade_return"].mean()) if n_trades else float("nan"),
            "exposure": float(results["InMarket"].mean()),
            "fees_paid": float(getattr(self, "_last_fees", 0.0)),
        }

    def summary(self, results, trade_log, symbol="BTC/USD", timeframe="15m",
                extra_metadata: dict | None = None, test_accuracy: float = float("nan"),
                persist=False) -> dict:
        """Print and (optionally) persist a performance summary."""
        m = self.metrics(results, trade_log)

        def check(ok):
            return "[Y]" if ok else "[X]"

        print(f"  Final capital : ${m['final_capital']:,.2f}   (start ${self.initial_capital:,.0f})")
        print(f"  Total return  : {m['total_return']:.2%}   CAGR {m['cagr']:.2%}")
        print(f"  Sharpe        : {m['sharpe']:.3f} {check(m['sharpe'] >= TARGET_SHARPE)} target >= {TARGET_SHARPE}")
        print(f"  Max drawdown  : {m['max_drawdown']:.2%} {check(abs(m['max_drawdown']) <= TARGET_MAX_DRAWDOWN)} target <= {TARGET_MAX_DRAWDOWN:.0%}")
        print(f"  Trades        : {m['num_trades']}   win rate {m['win_rate']:.2%}   exposure {m['exposure']:.2%}")
        print(f"  Fees paid     : ${m['fees_paid']:,.2f}")

        if persist:
            from utils.db_connector import init_database, upsert_backtest_metric

            init_database()
            upsert_backtest_metric(
                run_id=self._last_run_id, symbol=symbol, timeframe=timeframe,
                initial_capital=float(self.initial_capital),
                final_capital=m["final_capital"], cumulative_return=m["total_return"],
                sharpe_ratio=m["sharpe"], max_drawdown=m["max_drawdown"],
                win_rate=0.0 if np.isnan(m["win_rate"]) else m["win_rate"],
                num_trades=m["num_trades"], test_accuracy=float(test_accuracy),
                metadata={
                    "transaction_cost": self.transaction_cost,
                    "confidence_threshold": self.confidence_threshold,
                    "stop_loss": self.stop_loss, "take_profit": self.take_profit,
                    "slippage_bps": self.slippage_bps, "spread_bps": self.spread_bps,
                    "periods_per_year": self.periods_per_year,
                    "min_hold_bars": self.min_hold_bars,
                    **(extra_metadata or {}),
                },
            )
        return m
