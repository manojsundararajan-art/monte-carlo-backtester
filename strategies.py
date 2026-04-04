"""
strategies.py
=============
Trading strategy framework.

All strategies inherit from :class:`Strategy` and implement two methods:

* ``generate_signals(prices)``  — returns a pd.Series of {-1, 0, +1}
* ``apply_to_path(path)``       — returns the equity curve for a price path

Built-in strategies
-------------------
- BuyAndHold          : Always long, never trades
- SMACrossover        : Golden/death cross on two SMAs
- MomentumStrategy    : Long above n-day high, flat otherwise
- MeanReversionStrategy: Bollinger-band reversion long/short
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Base Strategy
# ---------------------------------------------------------------------------

class Strategy(ABC):
    """
    Abstract base class for all trading strategies.

    Subclasses must implement :meth:`generate_signals`.

    Parameters
    ----------
    transaction_cost : float — One-way cost as a fraction of trade value
                               (e.g. 0.001 = 0.1 %).
    """

    def __init__(self, transaction_cost: float = 0.001):
        if transaction_cost < 0:
            raise ValueError("transaction_cost must be non-negative")
        self.transaction_cost = transaction_cost

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_signals(self, prices: pd.Series) -> pd.Series:
        """
        Compute trading signals for a price series.

        Parameters
        ----------
        prices : pd.Series — Price time series (index = date or int)

        Returns
        -------
        pd.Series of float — Position sizes in {-1, 0, +1}
        """

    # ------------------------------------------------------------------
    # Shared backtest logic
    # ------------------------------------------------------------------

    def apply_to_path(
        self,
        path: np.ndarray,
        initial_capital: float = 10_000.0,
    ) -> np.ndarray:
        """
        Apply the strategy to a single simulated price path.

        Parameters
        ----------
        path            : 1-D array of prices, length T+1
        initial_capital : Starting portfolio value

        Returns
        -------
        np.ndarray of portfolio values, length T+1
        """
        prices = pd.Series(path)
        signals = self.generate_signals(prices)

        # Align signals to prices (signals may be shorter due to lookback)
        pos = signals.reindex(prices.index, fill_value=0.0).values.astype(float)

        n = len(path)
        equity = np.empty(n)
        equity[0] = initial_capital

        cash = initial_capital
        shares = 0.0
        prev_pos = 0.0

        for t in range(1, n):
            price = path[t]
            target = pos[t - 1] if t - 1 < len(pos) else 0.0

            # Rebalance if position changes
            if target != prev_pos:
                # Liquidate current position
                cash += shares * price * (1 - self.transaction_cost)
                # Enter new position
                if target != 0.0:
                    shares = (cash * abs(target)) / price
                    cost = shares * price * self.transaction_cost
                    cash -= shares * price + cost
                    shares *= np.sign(target)
                else:
                    shares = 0.0
                prev_pos = target

            equity[t] = cash + shares * price

        return equity

    def apply_to_paths(
        self,
        paths: np.ndarray,
        initial_capital: float = 10_000.0,
    ) -> np.ndarray:
        """
        Vectorised application to a 2-D paths matrix.

        Parameters
        ----------
        paths           : (n_paths, n_steps+1) array
        initial_capital : Starting capital per path

        Returns
        -------
        np.ndarray of shape (n_paths, n_steps+1) — equity curves
        """
        n_paths = paths.shape[0]
        eq_curves = np.empty_like(paths)
        for i in range(n_paths):
            eq_curves[i] = self.apply_to_path(paths[i], initial_capital)
        return eq_curves

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def __repr__(self) -> str:
        return f"{self.name}(tc={self.transaction_cost:.4f})"


# ---------------------------------------------------------------------------
# Buy-and-Hold
# ---------------------------------------------------------------------------

class BuyAndHold(Strategy):
    """
    Simplest benchmark — always fully long, no rebalancing.

    Parameters
    ----------
    transaction_cost : float — Cost of the initial purchase only.
    """

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        return pd.Series(1.0, index=prices.index)

    def __repr__(self) -> str:
        return f"BuyAndHold(tc={self.transaction_cost:.4f})"


# ---------------------------------------------------------------------------
# SMA Crossover
# ---------------------------------------------------------------------------

class SMACrossover(Strategy):
    """
    Classic dual-moving-average crossover strategy.

    * Long  (+1) when fast SMA > slow SMA (golden cross).
    * Flat  ( 0) when fast SMA < slow SMA (death  cross).

    Optionally allows short positions when ``allow_short=True``.

    Parameters
    ----------
    fast_window      : int   — Fast SMA lookback window
    slow_window      : int   — Slow SMA lookback window
    allow_short      : bool  — Take -1 positions on death cross
    transaction_cost : float — One-way transaction cost fraction
    """

    def __init__(
        self,
        fast_window: int = 20,
        slow_window: int = 50,
        allow_short: bool = False,
        transaction_cost: float = 0.001,
    ):
        super().__init__(transaction_cost)
        if fast_window >= slow_window:
            raise ValueError("fast_window must be < slow_window")
        if fast_window < 1 or slow_window < 1:
            raise ValueError("Window sizes must be positive")
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.allow_short = allow_short

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        fast_ma = prices.rolling(self.fast_window).mean()
        slow_ma = prices.rolling(self.slow_window).mean()

        signal = pd.Series(0.0, index=prices.index)
        signal[fast_ma > slow_ma] = 1.0
        if self.allow_short:
            signal[fast_ma < slow_ma] = -1.0

        return signal.shift(1).fillna(0.0)  # 1-bar execution lag

    def __repr__(self) -> str:
        return (
            f"SMACrossover(fast={self.fast_window}, slow={self.slow_window}, "
            f"short={self.allow_short}, tc={self.transaction_cost:.4f})"
        )


# ---------------------------------------------------------------------------
# Momentum Strategy
# ---------------------------------------------------------------------------

class MomentumStrategy(Strategy):
    """
    Price-momentum breakout strategy.

    * Long  (+1) when today's close > highest close in last ``lookback`` bars.
    * Flat  ( 0) otherwise.

    Optionally go short when below the rolling low.

    Parameters
    ----------
    lookback         : int  — Lookback window for rolling high/low
    allow_short      : bool — Short when price < rolling low
    transaction_cost : float
    """

    def __init__(
        self,
        lookback: int = 20,
        allow_short: bool = False,
        transaction_cost: float = 0.001,
    ):
        super().__init__(transaction_cost)
        if lookback < 1:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self.allow_short = allow_short

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        rolling_high = prices.shift(1).rolling(self.lookback).max()
        rolling_low = prices.shift(1).rolling(self.lookback).min()

        signal = pd.Series(0.0, index=prices.index)
        signal[prices > rolling_high] = 1.0
        if self.allow_short:
            signal[prices < rolling_low] = -1.0

        return signal.shift(1).fillna(0.0)

    def __repr__(self) -> str:
        return (
            f"MomentumStrategy(lookback={self.lookback}, "
            f"short={self.allow_short}, tc={self.transaction_cost:.4f})"
        )


# ---------------------------------------------------------------------------
# Mean Reversion (Bollinger Bands)
# ---------------------------------------------------------------------------

class MeanReversionStrategy(Strategy):
    """
    Bollinger-band mean reversion strategy.

    Signals:
    * Long  (+1) when price crosses *below* the lower band (oversold).
    * Short (-1) when price crosses *above* the upper band (overbought).
    * Flat  ( 0) when price is between the bands (or when ``allow_short=False``).

    Exits position when price crosses back to the middle band (SMA).

    Parameters
    ----------
    window           : int   — Rolling window for mean and std dev
    n_std            : float — Number of standard deviations for bands
    allow_short      : bool  — Take short positions on upper band touch
    transaction_cost : float
    """

    def __init__(
        self,
        window: int = 20,
        n_std: float = 2.0,
        allow_short: bool = True,
        transaction_cost: float = 0.001,
    ):
        super().__init__(transaction_cost)
        if window < 2:
            raise ValueError("window must be >= 2")
        if n_std <= 0:
            raise ValueError("n_std must be positive")
        self.window = window
        self.n_std = n_std
        self.allow_short = allow_short

    def generate_signals(self, prices: pd.Series) -> pd.Series:
        ma = prices.rolling(self.window).mean()
        std = prices.rolling(self.window).std(ddof=1)

        upper = ma + self.n_std * std
        lower = ma - self.n_std * std

        signal = pd.Series(0.0, index=prices.index)
        position = 0.0

        for i in range(len(prices)):
            if pd.isna(ma.iloc[i]):
                signal.iloc[i] = 0.0
                continue

            p = prices.iloc[i]

            if position == 0.0:
                if p < lower.iloc[i]:
                    position = 1.0   # oversold → go long
                elif p > upper.iloc[i] and self.allow_short:
                    position = -1.0  # overbought → go short
            elif position == 1.0:
                if p >= ma.iloc[i]:
                    position = 0.0   # mean reached → exit long
            elif position == -1.0:
                if p <= ma.iloc[i]:
                    position = 0.0   # mean reached → exit short

            signal.iloc[i] = position

        return signal.shift(1).fillna(0.0)

    def __repr__(self) -> str:
        return (
            f"MeanReversionStrategy(window={self.window}, "
            f"n_std={self.n_std}, short={self.allow_short}, "
            f"tc={self.transaction_cost:.4f})"
        )