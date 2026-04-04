"""
Monte Carlo Backtester
======================
A flexible, production-grade Monte Carlo backtesting framework for quantitative
trading strategy analysis and risk simulation.

Modules
-------
simulator   : Path simulation engines (GBM, Bootstrap, GARCH)
strategies  : Strategy base class and built-in strategies
backtester  : Core backtesting engine
metrics     : Performance & risk analytics
data        : Data loading and preprocessing utilities
visualizer  : Plotting and reporting utilities
"""

from monte_carlo_backtester.simulator import (
    GBMSimulator,
    BootstrapSimulator,
    GARCHSimulator,
)
from monte_carlo_backtester.strategies import (
    Strategy,
    BuyAndHold,
    SMACrossover,
    MomentumStrategy,
    MeanReversionStrategy,
)
from monte_carlo_backtester.backtester import Backtester, BacktestResult
from monte_carlo_backtester.metrics import PerformanceMetrics
from monte_carlo_backtester.data import DataLoader

__version__ = "1.0.0"
__author__ = "Monte Carlo Backtester Contributors"

__all__ = [
    # Simulators
    "GBMSimulator",
    "BootstrapSimulator",
    "GARCHSimulator",
    # Strategies
    "Strategy",
    "BuyAndHold",
    "SMACrossover",
    "MomentumStrategy",
    "MeanReversionStrategy",
    # Core
    "Backtester",
    "BacktestResult",
    "PerformanceMetrics",
    "DataLoader",
]