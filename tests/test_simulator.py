"""
tests/test_simulator.py
=======================
Unit tests for GBMSimulator, BootstrapSimulator, and GARCHSimulator.
"""

import numpy as np
import pytest

from monte_carlo_backtester.simulator import (
    GBMSimulator,
    BootstrapSimulator,
    GARCHSimulator,
)


# ---------------------------------------------------------------------------
# GBMSimulator
# ---------------------------------------------------------------------------

class TestGBMSimulator:

    def test_output_shape(self):
        sim = GBMSimulator(mu=0.08, sigma=0.20, dt=1/252)
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=500, seed=42)
        assert paths.shape == (500, 253), "Expected (n_paths, n_steps+1)"

    def test_initial_price(self):
        sim = GBMSimulator(mu=0.08, sigma=0.20, dt=1/252)
        paths = sim.simulate(S0=150.0, n_steps=50, n_paths=100, seed=0)
        np.testing.assert_allclose(paths[:, 0], 150.0,
                                   err_msg="First column must equal S0")

    def test_positive_prices(self):
        sim = GBMSimulator(mu=0.05, sigma=0.30, dt=1/252)
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=1000, seed=1)
        assert np.all(paths > 0), "GBM paths must always be positive"

    def test_reproducibility(self):
        sim = GBMSimulator(mu=0.10, sigma=0.20, dt=1/252)
        p1 = sim.simulate(S0=100.0, n_steps=252, n_paths=50, seed=99)
        p2 = sim.simulate(S0=100.0, n_steps=252, n_paths=50, seed=99)
        np.testing.assert_array_equal(p1, p2, err_msg="Same seed must give same paths")

    def test_different_seeds_differ(self):
        sim = GBMSimulator()
        p1 = sim.simulate(S0=100.0, n_steps=100, n_paths=10, seed=1)
        p2 = sim.simulate(S0=100.0, n_steps=100, n_paths=10, seed=2)
        assert not np.array_equal(p1, p2), "Different seeds should give different paths"

    def test_drift_direction(self):
        """High positive drift → mean final price > S0 over many paths."""
        sim = GBMSimulator(mu=1.0, sigma=0.01, dt=1/252)  # extreme drift
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=5000, seed=42)
        mean_final = np.mean(paths[:, -1])
        assert mean_final > 100.0, "High drift should push prices above S0 on average"

    def test_calibration_from_returns(self):
        """from_returns recovers approximate mu and sigma."""
        np.random.seed(42)
        true_mu, true_sigma, dt = 0.10, 0.20, 1/252
        drift = (true_mu - 0.5 * true_sigma**2) * dt
        returns = np.random.normal(drift, true_sigma * np.sqrt(dt), size=5000)
        sim = GBMSimulator.from_returns(returns, dt=dt)
        assert abs(sim.mu - true_mu) < 0.05, "Calibrated mu should be close to true mu"
        assert abs(sim.sigma - true_sigma) < 0.03, "Calibrated sigma should be close to true sigma"

    def test_simulate_returns_shape(self):
        sim = GBMSimulator()
        rets = sim.simulate_returns(n_steps=252, n_paths=100, seed=0)
        assert rets.shape == (100, 252)

    # --- Error cases ---

    def test_invalid_sigma(self):
        with pytest.raises(ValueError, match="sigma"):
            GBMSimulator(sigma=-0.1)

    def test_invalid_dt(self):
        with pytest.raises(ValueError, match="dt"):
            GBMSimulator(dt=0)

    def test_negative_S0(self):
        sim = GBMSimulator()
        with pytest.raises(ValueError, match="S0"):
            sim.simulate(S0=-100.0, n_steps=10, n_paths=5)

    def test_zero_n_steps(self):
        sim = GBMSimulator()
        with pytest.raises(ValueError):
            sim.simulate(S0=100.0, n_steps=0, n_paths=5)

    def test_repr(self):
        sim = GBMSimulator(mu=0.08, sigma=0.20)
        r = repr(sim)
        assert "GBMSimulator" in r

    def test_single_path(self):
        sim = GBMSimulator()
        paths = sim.simulate(S0=100.0, n_steps=10, n_paths=1, seed=0)
        assert paths.shape == (1, 11)

    def test_single_step(self):
        sim = GBMSimulator()
        paths = sim.simulate(S0=100.0, n_steps=1, n_paths=100, seed=0)
        assert paths.shape == (100, 2)


# ---------------------------------------------------------------------------
# BootstrapSimulator
# ---------------------------------------------------------------------------

class TestBootstrapSimulator:

    @pytest.fixture
    def historical_returns(self):
        rng = np.random.default_rng(42)
        return rng.normal(0.0003, 0.012, size=1000)

    def test_output_shape(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=200, seed=0)
        assert paths.shape == (200, 253)

    def test_initial_price(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        paths = sim.simulate(S0=200.0, n_steps=50, n_paths=50, seed=0)
        np.testing.assert_allclose(paths[:, 0], 200.0)

    def test_positive_prices(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=500, seed=0)
        assert np.all(paths > 0)

    def test_reproducibility(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        p1 = sim.simulate(S0=100.0, n_steps=100, n_paths=50, seed=7)
        p2 = sim.simulate(S0=100.0, n_steps=100, n_paths=50, seed=7)
        np.testing.assert_array_equal(p1, p2)

    def test_block_bootstrap(self, historical_returns):
        """Block bootstrap should produce paths of correct shape."""
        sim = BootstrapSimulator(historical_returns, block_size=5)
        paths = sim.simulate(S0=100.0, n_steps=100, n_paths=100, seed=0)
        assert paths.shape == (100, 101)

    def test_block_larger_than_history_fallback(self):
        """If block > history length, should fall back to IID."""
        small_hist = np.random.normal(0, 0.01, size=5)
        sim = BootstrapSimulator(small_hist, block_size=10)
        paths = sim.simulate(S0=100.0, n_steps=20, n_paths=10, seed=0)
        assert paths.shape == (10, 21)

    # --- Error cases ---

    def test_invalid_returns_shape(self):
        with pytest.raises(ValueError):
            BootstrapSimulator(np.ones((10, 10)))

    def test_too_few_returns(self):
        with pytest.raises(ValueError):
            BootstrapSimulator(np.array([0.01]))

    def test_negative_S0(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        with pytest.raises(ValueError):
            sim.simulate(S0=0.0, n_steps=10, n_paths=5)

    def test_repr(self, historical_returns):
        sim = BootstrapSimulator(historical_returns)
        assert "BootstrapSimulator" in repr(sim)


# ---------------------------------------------------------------------------
# GARCHSimulator
# ---------------------------------------------------------------------------

class TestGARCHSimulator:

    def test_output_shape(self):
        sim = GARCHSimulator()
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=100, seed=0)
        assert paths.shape == (100, 253)

    def test_initial_price(self):
        sim = GARCHSimulator()
        paths = sim.simulate(S0=50.0, n_steps=100, n_paths=50, seed=0)
        np.testing.assert_allclose(paths[:, 0], 50.0)

    def test_positive_prices(self):
        sim = GARCHSimulator(alpha=0.10, beta=0.85)
        paths = sim.simulate(S0=100.0, n_steps=252, n_paths=500, seed=1)
        assert np.all(paths > 0)

    def test_reproducibility(self):
        sim = GARCHSimulator()
        p1 = sim.simulate(S0=100.0, n_steps=100, n_paths=50, seed=42)
        p2 = sim.simulate(S0=100.0, n_steps=100, n_paths=50, seed=42)
        np.testing.assert_array_equal(p1, p2)

    def test_stationarity_constraint(self):
        """alpha + beta >= 1 should raise ValueError."""
        with pytest.raises(ValueError, match="stationarity"):
            GARCHSimulator(alpha=0.5, beta=0.6)

    def test_negative_omega(self):
        with pytest.raises(ValueError):
            GARCHSimulator(omega=-1e-6)

    def test_negative_alpha(self):
        with pytest.raises(ValueError):
            GARCHSimulator(alpha=-0.1)

    def test_from_returns(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0003, 0.012, size=2000)
        sim = GARCHSimulator.from_returns(returns)
        assert isinstance(sim, GARCHSimulator)
        assert sim.alpha + sim.beta < 1

    def test_repr(self):
        sim = GARCHSimulator()
        assert "GARCHSimulator" in repr(sim)

    def test_volatility_clustering(self):
        """
        GARCH should produce time-varying volatility.
        Check that rolling std is not constant (unlike pure GBM).
        """
        sim = GARCHSimulator(alpha=0.20, beta=0.75, omega=1e-6)
        paths = sim.simulate(S0=100.0, n_steps=500, n_paths=1, seed=0)
        log_rets = np.diff(np.log(paths[0]))
        # Compute rolling std in two halves
        h = len(log_rets) // 2
        std1 = np.std(log_rets[:h])
        std2 = np.std(log_rets[h:])
        # They should differ (not identical) — GARCH has time-varying vol
        assert not np.isclose(std1, std2, rtol=1e-5), (
            "GARCH volatility should be time-varying"
        )