"""
data.py
=======
Data loading and preprocessing utilities.

Supports:
* Loading OHLCV data from CSV files
* Downloading data via yfinance (optional dependency)
* Computing log returns and basic preprocessing

Usage::

    loader = DataLoader()
    prices = loader.from_csv("data/SPY.csv")
    returns = DataLoader.log_returns(prices)
    mu, sigma = DataLoader.fit_gbm_params(returns)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Utility class for loading and preprocessing price data.
    """

    # ------------------------------------------------------------------
    # CSV loader
    # ------------------------------------------------------------------

    @staticmethod
    def from_csv(
        filepath: Union[str, Path],
        price_col: str = "Close",
        date_col: Optional[str] = "Date",
        sep: str = ",",
    ) -> pd.Series:
        """
        Load a price series from a CSV file.

        Parameters
        ----------
        filepath  : path to CSV
        price_col : column name for adjusted close / price
        date_col  : date column to use as index (None to skip)
        sep       : CSV delimiter

        Returns
        -------
        pd.Series — price series indexed by date
        """
        df = pd.read_csv(filepath, sep=sep)

        if price_col not in df.columns:
            raise KeyError(
                f"Column '{price_col}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        if date_col and date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)

        series = df[price_col].dropna().astype(float)
        if len(series) < 2:
            raise ValueError("Price series must have at least 2 data points")
        return series

    # ------------------------------------------------------------------
    # yfinance loader (optional dependency)
    # ------------------------------------------------------------------

    @staticmethod
    def from_yfinance(
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        period: str = "5y",
        interval: str = "1d",
    ) -> pd.Series:
        """
        Download price data from Yahoo Finance using yfinance.

        Requires: ``pip install yfinance``

        Parameters
        ----------
        ticker   : Yahoo Finance ticker symbol, e.g. "SPY"
        start    : start date string "YYYY-MM-DD" (overrides period)
        end      : end date string "YYYY-MM-DD"
        period   : data period if start/end not provided ("5y", "2y", etc.)
        interval : bar interval ("1d", "1wk", "1mo")

        Returns
        -------
        pd.Series — Adjusted close prices
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError(
                "yfinance is required for this loader. "
                "Install it with: pip install yfinance"
            )

        kwargs = {"interval": interval}
        if start:
            kwargs["start"] = start
            if end:
                kwargs["end"] = end
        else:
            kwargs["period"] = period

        data = yf.download(ticker, progress=False, **kwargs)
        if data.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'")

        # yfinance >= 0.2 may return MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)

        col = "Adj Close" if "Adj Close" in data.columns else "Close"
        return data[col].dropna().astype(float)

    # ------------------------------------------------------------------
    # Return calculations
    # ------------------------------------------------------------------

    @staticmethod
    def log_returns(prices: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """Compute log returns from a price series."""
        prices = np.asarray(prices, dtype=float)
        if len(prices) < 2:
            raise ValueError("Need at least 2 prices")
        return np.diff(np.log(prices))

    @staticmethod
    def simple_returns(prices: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """Compute simple (arithmetic) returns from a price series."""
        prices = np.asarray(prices, dtype=float)
        if len(prices) < 2:
            raise ValueError("Need at least 2 prices")
        return np.diff(prices) / prices[:-1]

    # ------------------------------------------------------------------
    # Parameter estimation
    # ------------------------------------------------------------------

    @staticmethod
    def fit_gbm_params(
        returns: np.ndarray,
        dt: float = 1 / 252,
    ) -> tuple[float, float]:
        """
        Estimate GBM drift (mu) and volatility (sigma) from log returns.

        Returns
        -------
        (mu, sigma) — annualised parameters
        """
        returns = np.asarray(returns, dtype=float)
        sigma = float(np.std(returns, ddof=1) / np.sqrt(dt))
        mu = float(np.mean(returns) / dt + 0.5 * sigma ** 2)
        return mu, sigma

    @staticmethod
    def rolling_params(
        returns: np.ndarray,
        window: int = 63,
        dt: float = 1 / 252,
    ) -> pd.DataFrame:
        """
        Compute rolling GBM parameters over a sliding window.

        Returns
        -------
        DataFrame with columns ['mu', 'sigma']
        """
        returns = pd.Series(returns)
        sigma = returns.rolling(window).std(ddof=1) / np.sqrt(dt)
        mu = returns.rolling(window).mean() / dt + 0.5 * sigma ** 2
        return pd.DataFrame({"mu": mu, "sigma": sigma})

    # ------------------------------------------------------------------
    # Preprocessing utilities
    # ------------------------------------------------------------------

    @staticmethod
    def remove_outliers(
        returns: np.ndarray,
        n_std: float = 4.0,
    ) -> np.ndarray:
        """
        Remove return observations beyond ±n_std standard deviations.

        Parameters
        ----------
        returns : 1-D array of returns
        n_std   : cutoff threshold (default 4-sigma)
        """
        returns = np.asarray(returns, dtype=float)
        mu = np.mean(returns)
        sigma = np.std(returns, ddof=1)
        mask = np.abs(returns - mu) <= n_std * sigma
        n_removed = np.sum(~mask)
        if n_removed > 0:
            warnings.warn(f"Removed {n_removed} outlier(s) beyond ±{n_std}σ")
        return returns[mask]

    @staticmethod
    def split_train_test(
        prices: Union[pd.Series, np.ndarray],
        test_fraction: float = 0.2,
    ) -> tuple:
        """
        Split a price series into train/test sets.

        Returns
        -------
        (train_prices, test_prices)
        """
        prices = np.asarray(prices, dtype=float)
        if not (0 < test_fraction < 1):
            raise ValueError("test_fraction must be in (0, 1)")
        split = int(len(prices) * (1 - test_fraction))
        return prices[:split], prices[split:]

    # ------------------------------------------------------------------
    # Synthetic data generation for testing
    # ------------------------------------------------------------------

    @staticmethod
    def generate_synthetic(
        n_obs: int = 1000,
        mu: float = 0.08,
        sigma: float = 0.18,
        S0: float = 100.0,
        dt: float = 1 / 252,
        seed: Optional[int] = 42,
    ) -> pd.Series:
        """
        Generate synthetic GBM price data as a pd.Series.

        Useful for unit tests and demos without needing real data.
        """
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal(n_obs)
        drift = (mu - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        log_returns = drift + diffusion
        log_prices = np.cumsum(np.insert(log_returns, 0, 0))
        prices = S0 * np.exp(log_prices)

        dates = pd.date_range("2015-01-01", periods=n_obs + 1, freq="B")
        return pd.Series(prices, index=dates, name="Synthetic")