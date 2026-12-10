"""
Signal generation and position sizing module

Handles:
    • Trade signal generation (buy / sell / hold) based on model predictions
    • Confidence-based position sizing
    • Per-order stop-loss and take-profit risk management

`model_signals()` is the vectorised version of the live bot's rules
(scripts/run_bot.py) and is what the backtest uses, so the backtest
simulates the same strategy the bot trades:
    BUY  when prob_up > threshold and (trend filter) close > 4h SMA
    SELL when prob_down > threshold, i.e. prob_up < 1 - threshold,
         but not within MIN_HOLD_BARS bars of the BUY (enforced by the engine)
    plus per-order stop-loss / take-profit.
"""
import numpy as np

from config.settings import (
    CONFIDENCE_THRESHOLD, MIN_PCT_ALLOCATION, MAX_PCT_ALLOCATION,
    STOP_LOSS_PCT, TAKE_PROFIT_PCT, USE_TREND_FILTER,
)


def model_signals(prob_up, close=None, macro_sma=None,
                  threshold: float = CONFIDENCE_THRESHOLD,
                  use_trend_filter: bool = USE_TREND_FILTER):
    """
    Vectorised entry / exit rules shared by the backtest and the live bot.

    Returns:
        (entry, exit) boolean numpy arrays.
    """
    p = np.asarray(prob_up, dtype=float)
    entry = p > threshold
    if use_trend_filter:
        if close is None or macro_sma is None:
            raise ValueError("Trend filter needs close and macro_sma")
        c = np.asarray(close, dtype=float)
        sma = np.asarray(macro_sma, dtype=float)
        entry &= c > sma          # NaN SMA (warm-up) compares False → no entry
    exit_ = (1.0 - p) > threshold
    return entry, exit_


class SignalGenerator:
    """Generate trading signals and manage position sizing / risk."""

    def __init__(self, confidence_threshold=CONFIDENCE_THRESHOLD,
                 min_pct=MIN_PCT_ALLOCATION,
                 max_pct=MAX_PCT_ALLOCATION,
                 stop_loss_pct=STOP_LOSS_PCT,
                 take_profit_pct=TAKE_PROFIT_PCT):
        self.confidence_threshold = confidence_threshold
        self.min_pct = min_pct
        self.max_pct = max_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

    def decide_trade(self, probabilities, in_position=False):
        prob_down = probabilities[0][0]
        prob_up = probabilities[0][1]

        if prob_up > self.confidence_threshold:
            return 'buy', prob_up
        elif prob_down > self.confidence_threshold:
            return 'sell', prob_down
        elif in_position and prob_up < self.confidence_threshold:
            # Sell immediately if we own it but confidence drops below threshold
            return 'sell', prob_up
        else:
            return 'hold', max(prob_up, prob_down)

    def calculate_position_size(self, confidence, current_price, equity, fractional=False):
        """
        Calculate the quantity to buy based on confidence and account equity.

        The investment amount is a percentage of equity, scaled linearly
        between MIN_PCT_ALLOCATION and MAX_PCT_ALLOCATION based on how
        far above the confidence threshold the model's prediction is.

        Args:
            confidence: Model prediction probability (0.0 – 1.0)
            current_price: Current price
            equity: Current account equity
            fractional: If True, return fractional qty (for crypto).
                        Otherwise return integer qty (for stocks).

        Returns:
            tuple: (qty: int|float, investment: float)
        """
        scale = (confidence - self.confidence_threshold) / (1.0 - self.confidence_threshold)
        scale = max(0.0, min(1.0, scale))
        # Dynamic dollar limits based on current equity
        current_min_dollars = equity * self.min_pct
        current_max_dollars = equity * self.max_pct
        investment = current_min_dollars + scale * (current_max_dollars - current_min_dollars)
        if fractional:
            qty = round(investment / current_price, 6)  # up to 6 decimal places
        else:
            qty = int(investment / current_price)
        return qty, investment

    def check_stop_loss_take_profit(self, entry_price, current_price):
        """
        Check whether a stop-loss or take-profit condition is triggered.

        SL/TP are evaluated on the *order* entry price, not total portfolio.

        Args:
            entry_price: Price at which the position was opened
            current_price: Current market price

        Returns:
            str or None: 'sell' if SL or TP hit, else None
        """
        if entry_price is None:
            return None

        change = (current_price - entry_price) / entry_price

        if change <= -self.stop_loss_pct:
            print(f"STOP-LOSS triggered ({change:.2%} vs -{self.stop_loss_pct:.1%}) [per-order]")
            return 'sell'
        if change >= self.take_profit_pct:
            print(f"TAKE-PROFIT triggered ({change:.2%} vs +{self.take_profit_pct:.1%}) [per-order]")
            return 'sell'

        return None
