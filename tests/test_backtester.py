"""
tests/test_backtester.py
========================
Unit tests for Backtester, BacktestResult, and comparison utilities.
"""

import numpy as np
import pytest

from monte_carlo_backtester.backtester import Backtester, BacktestResult
from monte_carlo_backtester.metrics import MetricsReport, MonteCarloStats
from monte_carlo_backtester.simulator import GBMSimulator, BootstrapSimulator
from monte_carlo_backtester.strategies import (
    BuyAndHold,
    MomentumStrategy,
    SMACrossover,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_backtester(n_paths: int = 50, seed: int = 42) -> Backtester:
    sim = GBMSimulator(mu=0.10, sigma=0.20, dt=1 / 252)
    strat = BuyAndHold()
    return Backtester(
        simulator=sim,
        strategy=strat,
        n_paths=n_paths,
        initial_capital=10_000.0,
        seed=seed,
    )


def quick_run(n_paths: int = 50, n_steps: int = 63, seed: int = 0) -> BacktestResult:
    bt = make_backtester(n_paths=n_paths, seed=seed)
    return bt.run(S0=100.0, n_steps=n_steps)


# ---------------------------------------------------------------------------
# Backtester construction
# ---------------------------------------------------------------------------

class TestBacktesterInit:

    def test_defaults(self):
        sim = GBMSimulator()
        bt = Backtester(simulator=sim)
        assert isinstance(bt.strategy, BuyAndHold)
        assert bt.n_paths == 500
        assert bt.initial_capital == 10_000.0

    def test_invalid_n_paths(self):
        sim = GBMSimulator()
        with pytest.raises(ValueError):
            Backtester(simulator=sim, n_paths=0)

    def test_invalid_initial_capital(self):
        sim = GBMSimulator()
        with pytest.raises(ValueError):
            Backtester(simulator=sim, initial_capital=-1000.0)

    def test_repr(self):
        bt = make_backtester()
        r = repr(bt)
        assert "Backtester" in r


# ---------------------------------------------------------------------------
# BacktestResult — structure
# ---------------------------------------------------------------------------

class TestBacktestResultStructure:

    def test_price_paths_shape(self):
        result = quick_run(n_paths=40, n_steps=50)
        assert result.price_paths.shape == (40, 51)

    def test_equity_curves_shape(self):
        result = quick_run(n_paths=40, n_steps=50)
        assert result.equity_curves.shape == (40, 51)

    def test_n_paths_property(self):
        result = quick_run(n_paths=30)
        assert result.n_paths == 30

    def test_n_steps_property(self):
        result = quick_run(n_steps=80)
        assert result.n_steps == 80

    def test_final_values_shape(self):
        result = quick_run(n_paths=30)
        assert result.final_values.shape == (30,)

    def test_final_returns_shape(self):
        result = quick_run(n_paths=30)
        assert result.final_returns.shape == (30,)

    def test_metrics_report_type(self):
        result = quick_run()
        assert isinstance(result.metrics_report, MetricsReport)

    def test_mc_stats_type(self):
        result = quick_run()
        assert isinstance(result.mc_stats, MonteCarloStats)

    def test_elapsed_time_positive(self):
        result = quick_run()
        assert result.elapsed_s > 0

    def test_config_populated(self):
        result = quick_run()
        assert "simulator" in result.config
        assert "strategy" in result.config
        assert "n_paths" in result.config


# ---------------------------------------------------------------------------
# BacktestResult — values
# ---------------------------------------------------------------------------

class TestBacktestResultValues:

    def test_initial_equity_is_capital(self):
        result = quick_run()
        np.testing.assert_allclose(
            result.equity_curves[:, 0],
            10_000.0,
            err_msg="First equity value must equal initial_capital",
        )

    def test_price_paths_start_at_S0(self):
        result = quick_run()
        np.testing.assert_allclose(result.price_paths[:, 0], 100.0)

    def test_equity_curves_positive(self):
        result = quick_run(n_paths=50, n_steps=63)
        assert np.all(result.equity_curves > 0)

    def test_final_returns_distribution(self):
        """With 500 paths, mean final return should be near theoretical."""
        bt = Backtester(
            simulator=GBMSimulator(mu=0.10, sigma=0.20, dt=1 / 252),
            strategy=BuyAndHold(transaction_cost=0.0),
            n_paths=500,
            seed=0,
        )
        result = bt.run(S0=100.0, n_steps=252)
        mean_ret = np.mean(result.final_returns)
        # Theoretical E[S_T/S_0] = exp(mu * T) = exp(0.10) ≈ 1.105
        # With noise, should be between 0.7 and 1.5
        assert 0.5 < 1 + mean_ret < 2.0


# ---------------------------------------------------------------------------
# BacktestResult — output methods
# ---------------------------------------------------------------------------

class TestBacktestResultOutput:

    def test_summary_is_string(self):
        result = quick_run()
        s = result.summary()
        assert isinstance(s, str)
        assert "MONTE CARLO BACKTEST RESULTS" in s

    def test_to_dataframe_shape(self):
        result = quick_run(n_paths=20, n_steps=50)
        df = result.to_dataframe()
        assert df.shape == (51, 20)
        assert "path_0" in df.columns

    def test_percentile_curves_columns(self):
        result = quick_run(n_paths=50, n_steps=63)
        pcts = result.percentile_curves([5, 50, 95])
        assert "p5" in pcts.columns
        assert "p50" in pcts.columns
        assert "p95" in pcts.columns

    def test_percentile_p50_between_p5_p95(self):
        """Median must lie between p5 and p95 at every time step."""
        result = quick_run(n_paths=100, n_steps=100)
        pcts = result.percentile_curves([5, 50, 95])
        assert (pcts["p5"] <= pcts["p50"]).all()
        assert (pcts["p50"] <= pcts["p95"]).all()


# ---------------------------------------------------------------------------
# Backtester.run — reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_same_result(self):
        r1 = quick_run(seed=7)
        r2 = quick_run(seed=7)
        np.testing.assert_array_equal(r1.price_paths, r2.price_paths)
        np.testing.assert_array_equal(r1.equity_curves, r2.equity_curves)

    def test_different_seeds_different_result(self):
        r1 = quick_run(seed=1)
        r2 = quick_run(seed=2)
        assert not np.array_equal(r1.price_paths, r2.price_paths)


# ---------------------------------------------------------------------------
# Backtester.run — benchmark comparison
# ---------------------------------------------------------------------------

class TestBenchmarkComparison:

    def test_run_with_benchmark(self):
        sim = GBMSimulator(mu=0.10, sigma=0.20)
        strat = SMACrossover(fast_window=10, slow_window=30)
        bm_strat = BuyAndHold()
        bt = Backtester(simulator=sim, strategy=strat, n_paths=50, seed=0)
        result = bt.run(S0=100.0, n_steps=100, benchmark_strategy=bm_strat)
        assert not np.isnan(result.metrics_report.beta)
        assert not np.isnan(result.metrics_report.alpha)

    def test_run_without_benchmark(self):
        result = quick_run()
        assert np.isnan(result.metrics_report.beta)


# ---------------------------------------------------------------------------
# Backtester.compare_strategies
# ---------------------------------------------------------------------------

class TestCompareStrategies:

    def test_returns_dict_of_results(self):
        sim = GBMSimulator(mu=0.10, sigma=0.20)
        bt = Backtester(simulator=sim, n_paths=50, seed=0)
        strategies = [
            BuyAndHold(),
            SMACrossover(fast_window=10, slow_window=30),
            MomentumStrategy(lookback=20),
        ]
        results = bt.compare_strategies(strategies, S0=100.0, n_steps=100)
        assert set(results.keys()) == {"BuyAndHold", "SMACrossover", "MomentumStrategy"}

    def test_strategies_share_same_price_paths(self):
        """All strategies in compare_strategies should see identical paths."""
        sim = GBMSimulator(mu=0.08, sigma=0.20)
        bt = Backtester(simulator=sim, n_paths=30, seed=5)
        strategies = [BuyAndHold(), SMACrossover(fast_window=5, slow_window=15)]
        results = bt.compare_strategies(strategies, S0=100.0, n_steps=60)
        paths_bah = results["BuyAndHold"].price_paths
        paths_sma = results["SMACrossover"].price_paths
        np.testing.assert_array_equal(paths_bah, paths_sma)

    def test_results_are_backtest_results(self):
        sim = GBMSimulator()
        bt = Backtester(simulator=sim, n_paths=20, seed=0)
        r = bt.compare_strategies([BuyAndHold()], S0=100.0, n_steps=50)
        assert isinstance(r["BuyAndHold"], BacktestResult)


# ---------------------------------------------------------------------------
# Backtester.walk_forward
# ---------------------------------------------------------------------------

class TestWalkForward:

    def test_returns_list_of_results(self):
        sim = GBMSimulator(mu=0.08, sigma=0.20)
        bt = Backtester(simulator=sim, n_paths=20, seed=0)
        results = bt.walk_forward(
            S0=100.0, total_steps=300, train_steps=100, test_steps=50
        )
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(r, BacktestResult) for r in results)

    def test_each_fold_has_test_steps(self):
        sim = GBMSimulator()
        bt = Backtester(simulator=sim, n_paths=20, seed=0)
        results = bt.walk_forward(
            S0=100.0, total_steps=300, train_steps=100, test_steps=50
        )
        for r in results:
            assert r.n_steps == 50

    def test_insufficient_steps_yields_empty(self):
        sim = GBMSimulator()
        bt = Backtester(simulator=sim, n_paths=10, seed=0)
        results = bt.walk_forward(
            S0=100.0, total_steps=100, train_steps=150, test_steps=50
        )
        assert results == []


# ---------------------------------------------------------------------------
# Different simulators
# ---------------------------------------------------------------------------

class TestWithDifferentSimulators:

    def test_bootstrap_simulator(self):
        rng = np.random.default_rng(0)
        hist = rng.normal(0.0003, 0.012, size=500)
        sim = BootstrapSimulator(hist)
        bt = Backtester(simulator=sim, n_paths=30, seed=0)
        result = bt.run(S0=100.0, n_steps=50)
        assert result.price_paths.shape == (30, 51)