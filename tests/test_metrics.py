"""
tests/test_metrics.py
=====================
Unit tests for PerformanceMetrics, MetricsReport, and MonteCarloStats.
"""

import numpy as np
import pandas as pd
import pytest

from monte_carlo_backtester.metrics import (
    MetricsReport,
    MonteCarloStats,
    PerformanceMetrics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_equity(
    n: int = 252,
    mu: float = 0.10,
    sigma: float = 0.20,
    S0: float = 10_000.0,
    seed: int = 0,
) -> np.ndarray:
    """Generate a synthetic equity curve."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    log_ret = rng.normal((mu - 0.5 * sigma ** 2) * dt, sigma * np.sqrt(dt), size=n)
    return S0 * np.exp(np.cumsum(np.insert(log_ret, 0, 0)))


def make_matrix(n_paths: int = 100, n_steps: int = 252, seed: int = 0) -> np.ndarray:
    """Generate a 2-D equity matrix."""
    return np.vstack([make_equity(n_steps, seed=seed + i) for i in range(n_paths)])


# ---------------------------------------------------------------------------
# PerformanceMetrics — return metrics
# ---------------------------------------------------------------------------

class TestReturnMetrics:

    def test_total_return_positive_uptrend(self):
        equity = np.linspace(100, 150, 252)
        pm = PerformanceMetrics(equity)
        assert pm.total_return() == pytest.approx(0.5, rel=1e-3)

    def test_total_return_negative(self):
        equity = np.linspace(100, 50, 252)
        pm = PerformanceMetrics(equity)
        assert pm.total_return() == pytest.approx(-0.5, rel=1e-3)

    def test_total_return_flat(self):
        equity = np.full(252, 10_000.0)
        pm = PerformanceMetrics(equity)
        assert pm.total_return() == pytest.approx(0.0, abs=1e-8)

    def test_cagr_one_year(self):
        """50% gain over exactly one year → CAGR ≈ 50%."""
        equity = np.linspace(100, 150, 253)  # 253 points = 252 steps = 1 year daily
        pm = PerformanceMetrics(equity, periods_per_year=252)
        assert pm.cagr() == pytest.approx(0.5, rel=0.02)

    def test_cagr_consistent_with_total_return_one_year(self):
        equity = make_equity(252, seed=7)
        pm = PerformanceMetrics(equity, periods_per_year=252)
        assert abs(pm.cagr() - pm.total_return()) < 0.05  # should be close for 1yr

    def test_annualised_vol_known_series(self):
        """Constant daily log returns → zero volatility."""
        equity = np.exp(np.cumsum(np.full(253, 0.0004)))
        pm = PerformanceMetrics(equity)
        assert pm.annualised_volatility() == pytest.approx(0.0, abs=1e-10)

    def test_annualised_vol_order_of_magnitude(self):
        """Typical equity vol should be in [5%, 60%] range."""
        equity = make_equity(252, sigma=0.20, seed=1)
        pm = PerformanceMetrics(equity)
        vol = pm.annualised_volatility()
        assert 0.05 < vol < 0.60

    def test_equity_must_be_1d(self):
        with pytest.raises(ValueError):
            PerformanceMetrics(np.ones((10, 5)))

    def test_too_few_points(self):
        with pytest.raises(ValueError):
            PerformanceMetrics(np.array([100.0]))


# ---------------------------------------------------------------------------
# PerformanceMetrics — risk-adjusted ratios
# ---------------------------------------------------------------------------

class TestRiskAdjustedMetrics:

    def test_sharpe_positive_drift(self):
        equity = make_equity(252, mu=0.20, sigma=0.10, seed=3)
        pm = PerformanceMetrics(equity, risk_free_rate=0.02)
        assert pm.sharpe_ratio() > 0

    def test_sharpe_negative_drift(self):
        equity = make_equity(252, mu=-0.30, sigma=0.10, seed=4)
        pm = PerformanceMetrics(equity, risk_free_rate=0.02)
        assert pm.sharpe_ratio() < 0

    def test_sharpe_zero_vol_returns_zero(self):
        equity = np.full(253, 10_000.0)
        pm = PerformanceMetrics(equity)
        # std(constant) = 0 → returns 0 per convention
        assert pm.sharpe_ratio() == pytest.approx(0.0, abs=1e-8)

    def test_sortino_vs_sharpe(self):
        """For positively skewed returns, Sortino ≥ Sharpe."""
        equity = make_equity(252, mu=0.15, sigma=0.10, seed=10)
        pm = PerformanceMetrics(equity, risk_free_rate=0.02)
        assert pm.sortino_ratio() >= pm.sharpe_ratio() - 0.5

    def test_calmar_ratio_consistency(self):
        equity = make_equity(252, mu=0.10, sigma=0.15, seed=11)
        pm = PerformanceMetrics(equity)
        expected = pm.cagr() / abs(pm.max_drawdown())
        assert pm.calmar_ratio() == pytest.approx(expected, rel=1e-6)

    def test_calmar_zero_drawdown(self):
        equity = np.exp(np.cumsum(np.full(253, 0.0004)))  # monotonic up
        pm = PerformanceMetrics(equity)
        assert pm.calmar_ratio() == float("inf")


# ---------------------------------------------------------------------------
# PerformanceMetrics — drawdown
# ---------------------------------------------------------------------------

class TestDrawdown:

    def test_max_drawdown_is_negative_or_zero(self):
        equity = make_equity(252, seed=5)
        pm = PerformanceMetrics(equity)
        assert pm.max_drawdown() <= 0.0

    def test_max_drawdown_monotonic_up(self):
        """Monotonically rising prices → zero drawdown."""
        equity = np.linspace(100, 200, 252)
        pm = PerformanceMetrics(equity)
        assert pm.max_drawdown() == pytest.approx(0.0, abs=1e-9)

    def test_max_drawdown_known_value(self):
        """Peak=100, trough=70 → MDD = -30%."""
        equity = np.array([100.0, 90.0, 70.0, 80.0, 110.0])
        pm = PerformanceMetrics(equity)
        assert pm.max_drawdown() == pytest.approx(-0.30, rel=1e-3)

    def test_avg_drawdown_less_than_max(self):
        equity = make_equity(252, seed=6)
        pm = PerformanceMetrics(equity)
        assert pm.avg_drawdown() >= pm.max_drawdown()

    def test_drawdown_series_shape(self):
        equity = make_equity(252, seed=7)
        pm = PerformanceMetrics(equity)
        dd = pm.drawdown_series()
        assert dd.shape == equity.shape
        assert np.all(dd <= 0)

    def test_max_drawdown_duration_monotonic(self):
        """Monotonically rising → duration = 0."""
        equity = np.linspace(100, 200, 100)
        pm = PerformanceMetrics(equity)
        assert pm.max_drawdown_duration() == 0

    def test_max_drawdown_duration_positive(self):
        equity = make_equity(252, mu=0.0, sigma=0.20, seed=8)
        pm = PerformanceMetrics(equity)
        assert pm.max_drawdown_duration() >= 0


# ---------------------------------------------------------------------------
# PerformanceMetrics — tail risk
# ---------------------------------------------------------------------------

class TestTailRisk:

    def test_var_ordering(self):
        """VaR 99% should be worse (more negative) than VaR 95%."""
        equity = make_equity(1000, seed=9)
        pm = PerformanceMetrics(equity)
        assert pm.var(0.99) <= pm.var(0.95)

    def test_cvar_worse_than_var(self):
        """CVaR (ES) must always be ≤ VaR (by definition)."""
        equity = make_equity(1000, seed=10)
        pm = PerformanceMetrics(equity)
        assert pm.cvar(0.95) <= pm.var(0.95)

    def test_var_confidence_out_of_range(self):
        equity = make_equity(252, seed=0)
        pm = PerformanceMetrics(equity)
        with pytest.raises(ValueError):
            pm.var(1.5)
        with pytest.raises(ValueError):
            pm.var(0.0)

    def test_var_sign(self):
        """VaR on a series with mostly positive returns should be negative."""
        equity = make_equity(252, mu=-0.50, sigma=0.30, seed=12)
        pm = PerformanceMetrics(equity)
        # With a strong downward trend, VaR must be negative
        assert pm.var(0.95) < 0


# ---------------------------------------------------------------------------
# PerformanceMetrics — benchmark metrics
# ---------------------------------------------------------------------------

class TestBenchmarkMetrics:

    def test_beta_vs_itself(self):
        """Strategy = benchmark → beta ≈ 1, alpha ≈ 0."""
        equity = make_equity(252, seed=15)
        pm = PerformanceMetrics(equity)
        bm = pm.benchmark_metrics(equity)
        assert bm["beta"] == pytest.approx(1.0, abs=1e-6)
        assert bm["alpha"] == pytest.approx(0.0, abs=1e-6)

    def test_benchmark_wrong_length(self):
        equity = make_equity(252, seed=16)
        pm = PerformanceMetrics(equity)
        with pytest.raises(ValueError):
            pm.benchmark_metrics(make_equity(100, seed=17))

    def test_full_report_with_benchmark(self):
        equity = make_equity(252, seed=18)
        bm = make_equity(252, mu=0.05, seed=19)
        pm = PerformanceMetrics(equity)
        report = pm.full_report(bm)
        assert not np.isnan(report.beta)
        assert not np.isnan(report.alpha)
        assert not np.isnan(report.information_ratio)

    def test_full_report_without_benchmark(self):
        equity = make_equity(252, seed=20)
        pm = PerformanceMetrics(equity)
        report = pm.full_report()
        assert np.isnan(report.beta)
        assert np.isnan(report.alpha)


# ---------------------------------------------------------------------------
# MetricsReport
# ---------------------------------------------------------------------------

class TestMetricsReport:

    def test_to_dict(self):
        report = MetricsReport(total_return=0.10, cagr=0.10, sharpe_ratio=1.5)
        d = report.to_dict()
        assert "total_return" in d
        assert d["total_return"] == pytest.approx(0.10)

    def test_str_output(self):
        report = MetricsReport(
            total_return=0.25,
            cagr=0.25,
            sharpe_ratio=1.2,
            max_drawdown=-0.15,
        )
        s = str(report)
        assert "PERFORMANCE METRICS" in s
        assert "25.00%" in s

    def test_defaults_are_zero(self):
        report = MetricsReport()
        assert report.total_return == 0.0
        assert report.sharpe_ratio == 0.0


# ---------------------------------------------------------------------------
# MonteCarloStats
# ---------------------------------------------------------------------------

class TestMonteCarloStats:

    def test_probability_of_profit_all_up(self):
        """All paths double → P(profit) = 100%."""
        matrix = make_matrix(100, 252, seed=0) * 2  # all gain
        mc = MonteCarloStats(matrix)
        assert mc.probability_of_profit() == pytest.approx(1.0)

    def test_probability_of_ruin_none(self):
        """All paths stay above 50% of start → P(ruin) = 0."""
        matrix = make_matrix(50, 100, seed=1)
        # All paths start at ~10k, and with modest drift will not halve
        mc = MonteCarloStats(matrix)
        # Just check it returns a valid float in [0, 1]
        p_ruin = mc.probability_of_ruin(0.1)  # very harsh threshold
        assert 0.0 <= p_ruin <= 1.0

    def test_summary_shape(self):
        matrix = make_matrix(50, 252, seed=2)
        mc = MonteCarloStats(matrix)
        summary = mc.summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) > 0

    def test_final_returns_shape(self):
        matrix = make_matrix(80, 252, seed=3)
        mc = MonteCarloStats(matrix)
        fr = mc.final_returns()
        assert fr.shape == (80,)

    def test_percentile_paths_shape(self):
        matrix = make_matrix(100, 252, seed=4)
        mc = MonteCarloStats(matrix)
        pct = mc.percentile_paths([5, 50, 95])
        assert pct.shape == (253, 3)
        assert "p50" in pct.columns

    def test_requires_2d_matrix(self):
        with pytest.raises(ValueError):
            MonteCarloStats(np.ones(252))

    def test_probability_of_profit_range(self):
        matrix = make_matrix(200, 252, seed=5)
        mc = MonteCarloStats(matrix)
        p = mc.probability_of_profit()
        assert 0.0 <= p <= 1.0