"""
metrics.py
==========
Performance and risk analytics for backtesting results.

All functions accept a 1-D equity curve (or 2-D matrix of curves for
Monte Carlo batch analysis).

Key metrics
-----------
- Total return, CAGR
- Sharpe ratio, Sortino ratio, Calmar ratio
- Maximum drawdown, average drawdown
- Value at Risk (VaR), Conditional VaR (CVaR / Expected Shortfall)
- Win rate, profit factor, average win/loss
- Beta, alpha, information ratio vs. benchmark
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Dataclass for storing a full metrics report
# ---------------------------------------------------------------------------

@dataclass
class MetricsReport:
    """Container for a complete set of performance metrics."""

    # Return metrics
    total_return: float = 0.0
    cagr: float = 0.0
    annualised_vol: float = 0.0

    # Risk-adjusted
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    # Drawdown
    max_drawdown: float = 0.0
    avg_drawdown: float = 0.0
    max_drawdown_duration: int = 0   # bars in worst drawdown

    # Tail risk
    var_95: float = 0.0
    cvar_95: float = 0.0
    var_99: float = 0.0
    cvar_99: float = 0.0

    # Trade stats (populated if signals are available)
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0

    # Benchmark-relative (populated when benchmark provided)
    beta: float = float("nan")
    alpha: float = float("nan")
    information_ratio: float = float("nan")

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def __str__(self) -> str:
        lines = [
            "=" * 50,
            "  PERFORMANCE METRICS REPORT",
            "=" * 50,
            f"  Total Return        : {self.total_return*100:+.2f}%",
            f"  CAGR                : {self.cagr*100:+.2f}%",
            f"  Annualised Vol      : {self.annualised_vol*100:.2f}%",
            "-" * 50,
            f"  Sharpe Ratio        : {self.sharpe_ratio:.4f}",
            f"  Sortino Ratio       : {self.sortino_ratio:.4f}",
            f"  Calmar Ratio        : {self.calmar_ratio:.4f}",
            "-" * 50,
            f"  Max Drawdown        : {self.max_drawdown*100:.2f}%",
            f"  Avg Drawdown        : {self.avg_drawdown*100:.2f}%",
            f"  Max DD Duration     : {self.max_drawdown_duration} bars",
            "-" * 50,
            f"  VaR  (95%)          : {self.var_95*100:.2f}%",
            f"  CVaR (95%)          : {self.cvar_95*100:.2f}%",
            f"  VaR  (99%)          : {self.var_99*100:.2f}%",
            f"  CVaR (99%)          : {self.cvar_99*100:.2f}%",
        ]
        if not np.isnan(self.beta):
            lines += [
                "-" * 50,
                f"  Beta                : {self.beta:.4f}",
                f"  Alpha (ann.)        : {self.alpha*100:+.2f}%",
                f"  Information Ratio   : {self.information_ratio:.4f}",
            ]
        lines.append("=" * 50)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core analytics class
# ---------------------------------------------------------------------------

class PerformanceMetrics:
    """
    Compute performance metrics from an equity curve.

    Parameters
    ----------
    equity_curve : array-like — Portfolio value time series
    risk_free_rate : float    — Annualised risk-free rate (default 0.05 = 5%)
    periods_per_year : int    — Trading periods per year (252 daily, 52 weekly)
    """

    def __init__(
        self,
        equity_curve: Union[np.ndarray, pd.Series],
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252,
    ):
        self.equity = np.asarray(equity_curve, dtype=float)
        if self.equity.ndim != 1:
            raise ValueError("equity_curve must be 1-D")
        if len(self.equity) < 2:
            raise ValueError("Need at least 2 data points")
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self._log_returns = np.diff(np.log(self.equity))

    # ------------------------------------------------------------------
    # Return metrics
    # ------------------------------------------------------------------

    def total_return(self) -> float:
        """Total return as a decimal (e.g. 0.25 = +25%)."""
        return (self.equity[-1] / self.equity[0]) - 1.0

    def cagr(self) -> float:
        """Compound annual growth rate."""
        n_years = len(self.equity) / self.periods_per_year
        if n_years <= 0:
            return 0.0
        ratio = self.equity[-1] / self.equity[0]
        if ratio <= 0:
            return -1.0
        return ratio ** (1 / n_years) - 1.0

    def annualised_volatility(self) -> float:
        """Annualised standard deviation of log returns."""
        return float(np.std(self._log_returns, ddof=1) * np.sqrt(self.periods_per_year))

    # ------------------------------------------------------------------
    # Risk-adjusted ratios
    # ------------------------------------------------------------------

    def sharpe_ratio(self) -> float:
        """Annualised Sharpe ratio (excess return over risk-free rate)."""
        excess_daily = self._log_returns - self.risk_free_rate / self.periods_per_year
        if np.std(excess_daily, ddof=1) == 0:
            return 0.0
        return float(
            np.mean(excess_daily) / np.std(excess_daily, ddof=1) * np.sqrt(self.periods_per_year)
        )

    def sortino_ratio(self) -> float:
        """Sortino ratio (penalises only downside deviation)."""
        excess_daily = self._log_returns - self.risk_free_rate / self.periods_per_year
        downside = excess_daily[excess_daily < 0]
        if len(downside) == 0 or np.std(downside, ddof=1) == 0:
            return float("inf")
        downside_std = np.std(downside, ddof=1) * np.sqrt(self.periods_per_year)
        ann_excess = np.mean(excess_daily) * self.periods_per_year
        return float(ann_excess / downside_std)

    def calmar_ratio(self) -> float:
        """Calmar ratio = CAGR / |Max Drawdown|."""
        mdd = abs(self.max_drawdown())
        if mdd == 0:
            return float("inf")
        return self.cagr() / mdd

    # ------------------------------------------------------------------
    # Drawdown analysis
    # ------------------------------------------------------------------

    def drawdown_series(self) -> np.ndarray:
        """Return time series of drawdown from running peak (fraction)."""
        running_max = np.maximum.accumulate(self.equity)
        return (self.equity - running_max) / running_max

    def max_drawdown(self) -> float:
        """Maximum drawdown as a fraction (negative number)."""
        return float(np.min(self.drawdown_series()))

    def avg_drawdown(self) -> float:
        """Average drawdown over all underwater periods (fraction)."""
        dd = self.drawdown_series()
        below_zero = dd[dd < 0]
        if len(below_zero) == 0:
            return 0.0
        return float(np.mean(below_zero))

    def max_drawdown_duration(self) -> int:
        """Number of bars in the longest drawdown period."""
        dd = self.drawdown_series()
        max_dur = 0
        cur_dur = 0
        for d in dd:
            if d < 0:
                cur_dur += 1
                max_dur = max(max_dur, cur_dur)
            else:
                cur_dur = 0
        return max_dur

    # ------------------------------------------------------------------
    # Tail risk
    # ------------------------------------------------------------------

    def var(self, confidence: float = 0.95) -> float:
        """Historical Value at Risk at given confidence level (negative %)."""
        if not (0 < confidence < 1):
            raise ValueError("confidence must be in (0, 1)")
        return float(np.percentile(self._log_returns, (1 - confidence) * 100))

    def cvar(self, confidence: float = 0.95) -> float:
        """Conditional VaR (Expected Shortfall) — mean of tail losses."""
        cutoff = self.var(confidence)
        tail = self._log_returns[self._log_returns <= cutoff]
        if len(tail) == 0:
            return cutoff
        return float(np.mean(tail))

    # ------------------------------------------------------------------
    # Trade statistics (requires a signal/returns vector)
    # ------------------------------------------------------------------

    def trade_stats(self, returns: Optional[np.ndarray] = None) -> dict:
        """
        Win rate, profit factor, average win/loss.

        Parameters
        ----------
        returns : optional 1-D array of per-trade returns.
                  Defaults to period log returns.
        """
        r = returns if returns is not None else self._log_returns
        r = np.asarray(r)
        wins = r[r > 0]
        losses = r[r < 0]

        win_rate = len(wins) / len(r) if len(r) > 0 else 0.0
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
        total_win = float(np.sum(wins)) if len(wins) > 0 else 0.0
        total_loss = float(abs(np.sum(losses))) if len(losses) > 0 else 0.0
        profit_factor = total_win / total_loss if total_loss > 0 else float("inf")

        return {
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
        }

    # ------------------------------------------------------------------
    # Benchmark-relative metrics
    # ------------------------------------------------------------------

    def benchmark_metrics(
        self, benchmark_equity: np.ndarray
    ) -> dict:
        """
        Compute alpha, beta, and information ratio vs. a benchmark.

        Parameters
        ----------
        benchmark_equity : 1-D array of benchmark equity curve (same length)
        """
        bm = np.asarray(benchmark_equity, dtype=float)
        if len(bm) != len(self.equity):
            raise ValueError("Benchmark must have same length as equity curve")

        strat_ret = self._log_returns
        bm_ret = np.diff(np.log(bm))

        if np.std(bm_ret, ddof=1) == 0:
            return {"beta": 0.0, "alpha": 0.0, "information_ratio": 0.0}

        cov_matrix = np.cov(strat_ret, bm_ret, ddof=1)
        beta = cov_matrix[0, 1] / cov_matrix[1, 1]
        alpha_daily = np.mean(strat_ret) - beta * np.mean(bm_ret)
        alpha_ann = alpha_daily * self.periods_per_year

        active_ret = strat_ret - bm_ret
        te = np.std(active_ret, ddof=1) * np.sqrt(self.periods_per_year)
        ir = (np.mean(active_ret) * self.periods_per_year) / te if te > 0 else 0.0

        return {"beta": float(beta), "alpha": float(alpha_ann), "information_ratio": float(ir)}

    # ------------------------------------------------------------------
    # Convenience: full report
    # ------------------------------------------------------------------

    def full_report(
        self,
        benchmark_equity: Optional[np.ndarray] = None,
    ) -> MetricsReport:
        """Compute and return a :class:`MetricsReport` with all metrics."""
        ts = self.trade_stats()
        report = MetricsReport(
            total_return=self.total_return(),
            cagr=self.cagr(),
            annualised_vol=self.annualised_volatility(),
            sharpe_ratio=self.sharpe_ratio(),
            sortino_ratio=self.sortino_ratio(),
            calmar_ratio=self.calmar_ratio(),
            max_drawdown=self.max_drawdown(),
            avg_drawdown=self.avg_drawdown(),
            max_drawdown_duration=self.max_drawdown_duration(),
            var_95=self.var(0.95),
            cvar_95=self.cvar(0.95),
            var_99=self.var(0.99),
            cvar_99=self.cvar(0.99),
            win_rate=ts["win_rate"],
            profit_factor=ts["profit_factor"],
            avg_win=ts["avg_win"],
            avg_loss=ts["avg_loss"],
        )
        if benchmark_equity is not None:
            bm = self.benchmark_metrics(benchmark_equity)
            report.beta = bm["beta"]
            report.alpha = bm["alpha"]
            report.information_ratio = bm["information_ratio"]
        return report


# ---------------------------------------------------------------------------
# Monte Carlo aggregate statistics
# ---------------------------------------------------------------------------

class MonteCarloStats:
    """
    Aggregate metrics across many simulated equity curves.

    Parameters
    ----------
    equity_matrix : 2-D array (n_paths, n_steps+1)
    risk_free_rate   : float
    periods_per_year : int
    """

    def __init__(
        self,
        equity_matrix: np.ndarray,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252,
    ):
        self.matrix = np.asarray(equity_matrix, dtype=float)
        if self.matrix.ndim != 2:
            raise ValueError("equity_matrix must be 2-D")
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

    def _all_reports(self) -> list[MetricsReport]:
        reports = []
        for row in self.matrix:
            try:
                pm = PerformanceMetrics(row, self.risk_free_rate, self.periods_per_year)
                reports.append(pm.full_report())
            except Exception:
                pass
        return reports

    def summary(self) -> pd.DataFrame:
        """
        Return a DataFrame with percentile statistics across all paths.

        Columns: metric name
        Rows: [mean, std, p5, p25, p50, p75, p95]
        """
        reports = self._all_reports()
        if not reports:
            return pd.DataFrame()

        rows = [r.to_dict() for r in reports]
        df = pd.DataFrame(rows)

        numeric = df.select_dtypes(include=[float, int])
        percentiles = [0.05, 0.25, 0.50, 0.75, 0.95]
        stats = numeric.describe(percentiles=percentiles)
        return stats

    def final_returns(self) -> np.ndarray:
        """Array of total returns for each simulated path."""
        return (self.matrix[:, -1] / self.matrix[:, 0]) - 1.0

    def probability_of_profit(self) -> float:
        """Fraction of paths with positive total return."""
        return float(np.mean(self.final_returns() > 0))

    def probability_of_ruin(self, ruin_threshold: float = 0.5) -> float:
        """
        Fraction of paths where equity falls below ``ruin_threshold``
        times the initial capital at any point.
        """
        min_equity = np.min(self.matrix, axis=1)
        ruin_level = self.matrix[:, 0] * ruin_threshold
        return float(np.mean(min_equity < ruin_level))

    def percentile_paths(
        self, percentiles: Sequence[int] = (5, 25, 50, 75, 95)
    ) -> pd.DataFrame:
        """
        Return selected percentile equity curves.

        Returns DataFrame with columns = percentile labels, rows = time steps.
        """
        result = {}
        for p in percentiles:
            result[f"p{p}"] = np.percentile(self.matrix, p, axis=0)
        return pd.DataFrame(result)