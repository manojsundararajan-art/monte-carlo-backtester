"""
tests/test_data.py
==================
Unit tests for DataLoader utilities.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monte_carlo_backtester.data import DataLoader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_csv(df: pd.DataFrame, tmp_dir: Path, filename: str = "prices.csv") -> Path:
    path = tmp_dir / filename
    df.to_csv(path)
    return path


# ---------------------------------------------------------------------------
# DataLoader.from_csv
# ---------------------------------------------------------------------------

class TestFromCSV:

    def test_basic_read(self, tmp_path):
        df = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=100),
                           "Close": np.linspace(100, 200, 100)})
        path = write_csv(df, tmp_path)
        prices = DataLoader.from_csv(path, price_col="Close", date_col="Date")
        assert isinstance(prices, pd.Series)
        assert len(prices) == 100

    def test_missing_price_column_raises(self, tmp_path):
        df = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=10),
                           "Open": np.ones(10)})
        path = write_csv(df, tmp_path)
        with pytest.raises(KeyError, match="Close"):
            DataLoader.from_csv(path, price_col="Close")

    def test_custom_price_column(self, tmp_path):
        df = pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=50),
                           "Adj Close": np.linspace(50, 100, 50)})
        path = write_csv(df, tmp_path)
        prices = DataLoader.from_csv(path, price_col="Adj Close")
        assert len(prices) == 50

    def test_no_date_column(self, tmp_path):
        df = pd.DataFrame({"Close": np.linspace(100, 150, 30)})
        path = write_csv(df, tmp_path)
        prices = DataLoader.from_csv(path, price_col="Close", date_col=None)
        assert len(prices) == 30

    def test_drops_nan(self, tmp_path):
        vals = list(np.linspace(100, 150, 20)) + [np.nan, np.nan]
        df = pd.DataFrame({"Close": vals})
        path = write_csv(df, tmp_path)
        prices = DataLoader.from_csv(path, price_col="Close", date_col=None)
        assert len(prices) == 20
        assert not prices.isna().any()


# ---------------------------------------------------------------------------
# DataLoader.log_returns / simple_returns
# ---------------------------------------------------------------------------

class TestReturnCalculations:

    def test_log_returns_length(self):
        prices = np.linspace(100, 150, 100)
        rets = DataLoader.log_returns(prices)
        assert len(rets) == 99

    def test_log_returns_known_value(self):
        prices = np.array([100.0, 110.0])
        rets = DataLoader.log_returns(prices)
        expected = np.log(110 / 100)
        assert rets[0] == pytest.approx(expected)

    def test_simple_returns_known_value(self):
        prices = np.array([100.0, 110.0])
        rets = DataLoader.simple_returns(prices)
        assert rets[0] == pytest.approx(0.10)

    def test_simple_returns_length(self):
        prices = np.linspace(100, 200, 252)
        rets = DataLoader.simple_returns(prices)
        assert len(rets) == 251

    def test_too_few_prices_raises(self):
        with pytest.raises(ValueError):
            DataLoader.log_returns(np.array([100.0]))
        with pytest.raises(ValueError):
            DataLoader.simple_returns(np.array([100.0]))

    def test_accepts_pandas_series(self):
        s = pd.Series([100.0, 105.0, 110.0])
        rets = DataLoader.log_returns(s)
        assert len(rets) == 2


# ---------------------------------------------------------------------------
# DataLoader.fit_gbm_params
# ---------------------------------------------------------------------------

class TestFitGBMParams:

    def test_returns_tuple(self):
        returns = np.random.default_rng(0).normal(0.0003, 0.01, size=500)
        mu, sigma = DataLoader.fit_gbm_params(returns)
        assert isinstance(mu, float)
        assert isinstance(sigma, float)

    def test_sigma_positive(self):
        returns = np.random.default_rng(1).normal(0.0, 0.015, size=500)
        _, sigma = DataLoader.fit_gbm_params(returns)
        assert sigma > 0

    def test_approximate_recovery(self):
        """fit_gbm_params should recover true params approximately."""
        np.random.seed(42)
        true_mu, true_sigma, dt = 0.10, 0.20, 1/252
        drift = (true_mu - 0.5 * true_sigma**2) * dt
        returns = np.random.normal(drift, true_sigma * np.sqrt(dt), size=10000)
        mu_hat, sigma_hat = DataLoader.fit_gbm_params(returns, dt=dt)
        assert abs(mu_hat - true_mu) < 0.05
        assert abs(sigma_hat - true_sigma) < 0.03


# ---------------------------------------------------------------------------
# DataLoader.rolling_params
# ---------------------------------------------------------------------------

class TestRollingParams:

    def test_returns_dataframe(self):
        returns = np.random.default_rng(0).normal(0, 0.01, size=300)
        df = DataLoader.rolling_params(returns, window=63)
        assert isinstance(df, pd.DataFrame)
        assert "mu" in df.columns
        assert "sigma" in df.columns

    def test_correct_length(self):
        returns = np.random.default_rng(1).normal(0, 0.01, size=200)
        df = DataLoader.rolling_params(returns, window=30)
        assert len(df) == 200

    def test_first_window_minus_one_nan(self):
        """First window-1 values should be NaN."""
        returns = np.random.default_rng(2).normal(0, 0.01, size=100)
        df = DataLoader.rolling_params(returns, window=20)
        assert df["sigma"].iloc[:19].isna().all()


# ---------------------------------------------------------------------------
# DataLoader.remove_outliers
# ---------------------------------------------------------------------------

class TestRemoveOutliers:

    def test_removes_extreme_values(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0, 0.01, size=500)
        base_with_spike = np.append(base, [10.0, -10.0])  # extreme outliers
        cleaned = DataLoader.remove_outliers(base_with_spike, n_std=4.0)
        assert len(cleaned) < len(base_with_spike)

    def test_preserves_most_values(self):
        rng = np.random.default_rng(1)
        data = rng.normal(0, 0.01, size=1000)
        cleaned = DataLoader.remove_outliers(data, n_std=5.0)
        assert len(cleaned) > 900  # very few outliers beyond 5-sigma


# ---------------------------------------------------------------------------
# DataLoader.split_train_test
# ---------------------------------------------------------------------------

class TestSplitTrainTest:

    def test_split_sizes(self):
        prices = np.linspace(100, 200, 100)
        train, test = DataLoader.split_train_test(prices, test_fraction=0.2)
        assert len(train) == 80
        assert len(test) == 20

    def test_concatenated_equals_original(self):
        prices = np.linspace(100, 200, 100)
        train, test = DataLoader.split_train_test(prices)
        np.testing.assert_array_equal(np.concatenate([train, test]), prices)

    def test_invalid_fraction(self):
        with pytest.raises(ValueError):
            DataLoader.split_train_test(np.ones(100), test_fraction=1.5)
        with pytest.raises(ValueError):
            DataLoader.split_train_test(np.ones(100), test_fraction=0.0)


# ---------------------------------------------------------------------------
# DataLoader.generate_synthetic
# ---------------------------------------------------------------------------

class TestGenerateSynthetic:

    def test_returns_series(self):
        s = DataLoader.generate_synthetic(n_obs=252)
        assert isinstance(s, pd.Series)

    def test_correct_length(self):
        s = DataLoader.generate_synthetic(n_obs=500)
        assert len(s) == 501  # n_obs steps + initial point

    def test_reproducible(self):
        s1 = DataLoader.generate_synthetic(seed=42)
        s2 = DataLoader.generate_synthetic(seed=42)
        pd.testing.assert_series_equal(s1, s2)

    def test_positive_prices(self):
        s = DataLoader.generate_synthetic(n_obs=500, seed=1)
        assert (s > 0).all()

    def test_starts_at_S0(self):
        s = DataLoader.generate_synthetic(n_obs=100, S0=250.0)
        assert s.iloc[0] == pytest.approx(250.0)