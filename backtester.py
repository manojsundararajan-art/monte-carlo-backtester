"""
backtester.py
=============
Core Monte Carlo backtesting engine.

Ties together simulators, strategies, and metrics into a single
:class:`Backtester` object.

Typical usage::

    from monte_carlo_backtester import (
        GBMSimulator, SMACrossover, Backtester
    )

    sim    = GBMSimulator(mu=0.10, sigma=0.20)
    strat  = SMACrossover(fast_window=10, slow_window=30)
    bt     = Backtester(simulator=sim, strategy=strat, n_paths=1000)

    result = bt.run(S0=100, n_steps=252, initial_capital=10_000)
    print(result.summary())
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from monte_carlo_backtester.simulator import BaseSimulator
from monte_carlo_backtester.strategies import Strategy, BuyAndHold
from monte_carlo_backtester.metrics import (
    MetricsReport,
    MonteCarloStats,
    PerformanceMetrics,
)


# ---------------------------------------------------------------------------
# BacktestResult
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """
    Container for all outputs of a :class:`Backtester` run.

    Attributes
    ----------
    price_paths    : (n_paths, n_steps+1) array of simulated prices
    equity_curves  : (n_paths, n_steps+1) array of portfolio values
    metrics_report : Median-path :class:`MetricsReport`
    mc_stats       : :class:`MonteCarloStats` over all paths
    elapsed_s      : Wall-clock seconds for the run
    config         : Dict of run configuration
    """

    price_paths: np.ndarray
    equity_curves: np.ndarray
    metrics_report: MetricsReport
    mc_stats: MonteCarloStats
    elapsed_s: float
    config: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def n_paths(self) -> int:
        return self.price_paths.shape[0]

    @property
    def n_steps(self) -> int:
        return self.price_paths.shape[1] - 1

    @property
    def final_values(self) -> np.ndarray:
        return self.equity_curves[:, -1]

    @property
    def final_returns(self) -> np.ndarray:
        return self.mc_stats.final_returns()

    # ------------------------------------------------------------------
    # Summary output
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Human-readable summary of the backtest results."""
        fr = self.final_returns
        rets_pct = fr * 100

        lines = [
            "",
            "╔══════════════════════════════════════════════════════╗",
            "║        MONTE CARLO BACKTEST RESULTS                  ║",
            "╠══════════════════════════════════════════════════════╣",
            f"║  Paths simulated      : {self.n_paths:<28}║",
            f"║  Steps per path       : {self.n_steps:<28}║",
            f"║  Elapsed time         : {self.elapsed_s:<.2f}s{'':<25}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  FINAL RETURN DISTRIBUTION                           ║",
            f"║  Mean                 : {np.mean(rets_pct):+.2f}%{'':<23}║",
            f"║  Median               : {np.median(rets_pct):+.2f}%{'':<23}║",
            f"║  Std Dev              : {np.std(rets_pct):.2f}%{'':<24}║",
            f"║  5th  percentile      : {np.percentile(rets_pct, 5):+.2f}%{'':<23}║",
            f"║  95th percentile      : {np.percentile(rets_pct, 95):+.2f}%{'':<23}║",
            "╠══════════════════════════════════════════════════════╣",
            f"║  P(profit)            : {self.mc_stats.probability_of_profit()*100:.1f}%{'':<25}║",
            f"║  P(ruin <50%)         : {self.mc_stats.probability_of_ruin(0.5)*100:.1f}%{'':<25}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  MEDIAN PATH METRICS                                 ║",
            f"║  Total Return         : {self.metrics_report.total_return*100:+.2f}%{'':<23}║",
            f"║  CAGR                 : {self.metrics_report.cagr*100:+.2f}%{'':<23}║",
            f"║  Sharpe Ratio         : {self.metrics_report.sharpe_ratio:.4f}{'':<24}║",
            f"║  Max Drawdown         : {self.metrics_report.max_drawdown*100:.2f}%{'':<24}║",
            f"║  VaR  95%             : {self.metrics_report.var_95*100:.2f}%{'':<24}║",
            "╚══════════════════════════════════════════════════════╝",
        ]
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Return a DataFrame where each column is an equity curve.
        Columns are named 'path_0', 'path_1', ...
        """
        cols = [f"path_{i}" for i in range(self.n_paths)]
        return pd.DataFrame(self.equity_curves.T, columns=cols)

    def percentile_curves(
        self, percentiles: Sequence[int] = (5, 25, 50, 75, 95)
    ) -> pd.DataFrame:
        """Return percentile equity curves (time steps as index)."""
        return self.mc_stats.percentile_paths(percentiles)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:
    """
    Monte Carlo backtesting engine.

    Parameters
    ----------
    simulator        : :class:`BaseSimulator` subclass
    strategy         : :class:`Strategy` subclass
    n_paths          : int   — Number of Monte Carlo paths
    initial_capital  : float — Starting portfolio value
    risk_free_rate   : float — Annualised risk-free rate for Sharpe etc.
    periods_per_year : int   — 252 (daily), 52 (weekly), 12 (monthly)
    seed             : int, optional — Reproducibility seed
    """

    def __init__(
        self,
        simulator: BaseSimulator,
        strategy: Optional[Strategy] = None,
        n_paths: int = 500,
        initial_capital: float = 10_000.0,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252,
        seed: Optional[int] = None,
    ):
        if n_paths < 1:
            raise ValueError("n_paths must be >= 1")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")

        self.simulator = simulator
        self.strategy = strategy or BuyAndHold()
        self.n_paths = n_paths
        self.initial_capital = initial_capital
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self.seed = seed

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(
        self,
        S0: float,
        n_steps: int,
        benchmark_strategy: Optional[Strategy] = None,
    ) -> BacktestResult:
        """
        Run the Monte Carlo backtest.

        Parameters
        ----------
        S0                 : float — Initial asset price
        n_steps            : int   — Number of time steps (bars)
        benchmark_strategy : optional strategy to use as benchmark
                             (defaults to BuyAndHold)

        Returns
        -------
        :class:`BacktestResult`
        """
        t0 = time.perf_counter()

        # 1. Simulate price paths
        price_paths = self.simulator.simulate(
            S0=S0,
            n_steps=n_steps,
            n_paths=self.n_paths,
            seed=self.seed,
        )

        # 2. Apply strategy to all paths
        equity_curves = self.strategy.apply_to_paths(
            price_paths, self.initial_capital
        )

        # 3. Build aggregate MC stats
        mc_stats = MonteCarloStats(
            equity_curves,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
        )

        # 4. Compute detailed metrics on the median path
        median_path = self._median_path(equity_curves)
        pm = PerformanceMetrics(
            median_path,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
        )

        # Optional benchmark comparison
        if benchmark_strategy is not None:
            bm_curves = benchmark_strategy.apply_to_paths(
                price_paths, self.initial_capital
            )
            bm_median = self._median_path(bm_curves)
            report = pm.full_report(benchmark_equity=bm_median)
        else:
            report = pm.full_report()

        elapsed = time.perf_counter() - t0

        config = {
            "simulator": repr(self.simulator),
            "strategy": repr(self.strategy),
            "n_paths": self.n_paths,
            "n_steps": n_steps,
            "S0": S0,
            "initial_capital": self.initial_capital,
            "risk_free_rate": self.risk_free_rate,
            "periods_per_year": self.periods_per_year,
            "seed": self.seed,
        }

        return BacktestResult(
            price_paths=price_paths,
            equity_curves=equity_curves,
            metrics_report=report,
            mc_stats=mc_stats,
            elapsed_s=elapsed,
            config=config,
        )

    # ------------------------------------------------------------------
    # Walk-forward Monte Carlo backtest
    # ------------------------------------------------------------------

    def walk_forward(
        self,
        S0: float,
        total_steps: int,
        train_steps: int,
        test_steps: int,
    ) -> list[BacktestResult]:
        """
        Rolling walk-forward backtest.

        Parameters
        ----------
        S0           : Initial price
        total_steps  : Total number of steps
        train_steps  : Length of each training window (currently unused,
                       reserved for strategy fitting extensions)
        test_steps   : Length of each out-of-sample test window

        Returns
        -------
        list of :class:`BacktestResult` — one per fold
        """
        results = []
        step = 0
        fold = 0
        while step + train_steps + test_steps <= total_steps:
            out_steps = test_steps
            seed = None if self.seed is None else self.seed + fold
            bt = Backtester(
                simulator=self.simulator,
                strategy=self.strategy,
                n_paths=self.n_paths,
                initial_capital=self.initial_capital,
                risk_free_rate=self.risk_free_rate,
                periods_per_year=self.periods_per_year,
                seed=seed,
            )
            r = bt.run(S0=S0, n_steps=out_steps)
            results.append(r)
            # Move starting price forward (use median final price as next S0)
            S0 = float(np.median(r.price_paths[:, -1]))
            step += test_steps
            fold += 1
        return results

    # ------------------------------------------------------------------
    # Comparison runner — test multiple strategies on same paths
    # ------------------------------------------------------------------

    def compare_strategies(
        self,
        strategies: Sequence[Strategy],
        S0: float,
        n_steps: int,
    ) -> dict[str, BacktestResult]:
        """
        Run multiple strategies on identical simulated price paths.

        Returns a dict mapping strategy.name → BacktestResult.
        """
        # Simulate paths once
        price_paths = self.simulator.simulate(
            S0=S0,
            n_steps=n_steps,
            n_paths=self.n_paths,
            seed=self.seed,
        )

        results = {}
        for strat in strategies:
            t0 = time.perf_counter()
            eq = strat.apply_to_paths(price_paths, self.initial_capital)
            mc_stats = MonteCarloStats(eq, self.risk_free_rate, self.periods_per_year)
            median_eq = self._median_path(eq)
            pm = PerformanceMetrics(median_eq, self.risk_free_rate, self.periods_per_year)
            report = pm.full_report()
            elapsed = time.perf_counter() - t0

            results[strat.name] = BacktestResult(
                price_paths=price_paths,
                equity_curves=eq,
                metrics_report=report,
                mc_stats=mc_stats,
                elapsed_s=elapsed,
                config={"strategy": repr(strat)},
            )

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _median_path(equity_curves: np.ndarray) -> np.ndarray:
        """Return the median equity curve across all paths."""
        return np.median(equity_curves, axis=0)

    def __repr__(self) -> str:
        return (
            f"Backtester(simulator={self.simulator!r}, "
            f"strategy={self.strategy!r}, n_paths={self.n_paths})"
        )