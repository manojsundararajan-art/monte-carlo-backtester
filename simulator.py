"""
simulator.py
============
Monte Carlo path simulation engines.

Provides three simulation paradigms:
  - GBMSimulator     : Geometric Brownian Motion (analytical / parametric)
  - BootstrapSimulator: Historical bootstrap resampling (non-parametric)
  - GARCHSimulator   : GARCH(1,1) volatility clustering model

All simulators share the same interface::

    sim = GBMSimulator(mu=0.08, sigma=0.18, dt=1/252)
    paths = sim.simulate(S0=100.0, n_steps=252, n_paths=1000, seed=42)
    # paths.shape == (1000, 253)  [n_paths x (n_steps + 1)]
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseSimulator:
    """Abstract base simulator — all simulators inherit from this."""

    def simulate(
        self,
        S0: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Simulate price paths.

        Parameters
        ----------
        S0      : float  — Initial price / portfolio value
        n_steps : int    — Number of time steps to simulate
        n_paths : int    — Number of independent paths
        seed    : int, optional — Random seed for reproducibility

        Returns
        -------
        np.ndarray of shape (n_paths, n_steps + 1)
        """
        raise NotImplementedError

    @staticmethod
    def _make_rng(seed: Optional[int]) -> np.random.Generator:
        return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Geometric Brownian Motion
# ---------------------------------------------------------------------------

class GBMSimulator(BaseSimulator):
    """
    Geometric Brownian Motion simulator.

    dS = mu * S * dt + sigma * S * dW

    The exact solution is used::

        S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)

    where Z ~ N(0,1).

    Parameters
    ----------
    mu    : float — Annualised drift (e.g. 0.08 = 8 % p.a.)
    sigma : float — Annualised volatility (e.g. 0.18 = 18 %)
    dt    : float — Time step size in years (1/252 for daily, 1/52 weekly)
    """

    def __init__(self, mu: float = 0.08, sigma: float = 0.18, dt: float = 1 / 252):
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.mu = mu
        self.sigma = sigma
        self.dt = dt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate(
        self,
        S0: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Return simulated price paths of shape (n_paths, n_steps+1)."""
        if S0 <= 0:
            raise ValueError("S0 must be positive")
        if n_steps <= 0 or n_paths <= 0:
            raise ValueError("n_steps and n_paths must be positive integers")

        rng = self._make_rng(seed)
        Z = rng.standard_normal((n_paths, n_steps))

        drift = (self.mu - 0.5 * self.sigma ** 2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt) * Z

        log_returns = drift + diffusion                   # (n_paths, n_steps)
        log_cum = np.cumsum(log_returns, axis=1)          # (n_paths, n_steps)

        # Prepend column of zeros (t=0)
        log_cum = np.hstack([np.zeros((n_paths, 1)), log_cum])
        paths = S0 * np.exp(log_cum)                      # (n_paths, n_steps+1)
        return paths

    def simulate_returns(
        self,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Return log-return matrix of shape (n_paths, n_steps)."""
        rng = self._make_rng(seed)
        Z = rng.standard_normal((n_paths, n_steps))
        drift = (self.mu - 0.5 * self.sigma ** 2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt) * Z
        return drift + diffusion

    # ------------------------------------------------------------------
    # Calibration from historical returns
    # ------------------------------------------------------------------

    @classmethod
    def from_returns(cls, returns: np.ndarray, dt: float = 1 / 252) -> "GBMSimulator":
        """
        Calibrate GBM parameters from a 1-D array of log returns.

        Parameters
        ----------
        returns : array-like of log returns
        dt      : time step (years) corresponding to those returns
        """
        returns = np.asarray(returns, dtype=float)
        mean_log_ret = np.mean(returns)
        std_log_ret = np.std(returns, ddof=1)

        sigma = std_log_ret / np.sqrt(dt)
        mu = mean_log_ret / dt + 0.5 * sigma ** 2
        return cls(mu=mu, sigma=sigma, dt=dt)

    def __repr__(self) -> str:
        return (
            f"GBMSimulator(mu={self.mu:.4f}, sigma={self.sigma:.4f}, dt={self.dt:.6f})"
        )


# ---------------------------------------------------------------------------
# Bootstrap (Historical Resampling)
# ---------------------------------------------------------------------------

class BootstrapSimulator(BaseSimulator):
    """
    Non-parametric bootstrap simulator — resamples historical log returns.

    Instead of fitting a parametric model, each simulated step draws
    a random historical return (with replacement), preserving the full
    empirical return distribution including fat tails and skew.

    Parameters
    ----------
    historical_returns : array-like — 1-D array of historical log returns
    block_size         : int — Block size for block-bootstrap (1 = IID)
    """

    def __init__(
        self,
        historical_returns: np.ndarray,
        block_size: int = 1,
    ):
        self.historical_returns = np.asarray(historical_returns, dtype=float)
        if self.historical_returns.ndim != 1:
            raise ValueError("historical_returns must be 1-D")
        if len(self.historical_returns) < 2:
            raise ValueError("Need at least 2 historical returns")
        self.block_size = max(1, int(block_size))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate(
        self,
        S0: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Return simulated price paths of shape (n_paths, n_steps+1)."""
        if S0 <= 0:
            raise ValueError("S0 must be positive")

        rng = self._make_rng(seed)
        returns_matrix = self._draw_returns(n_paths, n_steps, rng)

        log_cum = np.cumsum(returns_matrix, axis=1)
        log_cum = np.hstack([np.zeros((n_paths, 1)), log_cum])
        return S0 * np.exp(log_cum)

    def _draw_returns(
        self, n_paths: int, n_steps: int, rng: np.random.Generator
    ) -> np.ndarray:
        hist = self.historical_returns
        n_hist = len(hist)

        if self.block_size == 1:
            idx = rng.integers(0, n_hist, size=(n_paths, n_steps))
            return hist[idx]

        # Block bootstrap
        n_blocks = int(np.ceil(n_steps / self.block_size))
        max_start = n_hist - self.block_size
        if max_start <= 0:
            # Fall back to IID if history too short for blocks
            idx = rng.integers(0, n_hist, size=(n_paths, n_steps))
            return hist[idx]

        starts = rng.integers(0, max_start, size=(n_paths, n_blocks))
        result = np.empty((n_paths, n_blocks * self.block_size))
        for p in range(n_paths):
            blocks = [hist[s : s + self.block_size] for s in starts[p]]
            result[p] = np.concatenate(blocks)
        return result[:, :n_steps]

    def __repr__(self) -> str:
        return (
            f"BootstrapSimulator(n_hist={len(self.historical_returns)}, "
            f"block_size={self.block_size})"
        )


# ---------------------------------------------------------------------------
# GARCH(1,1) Simulator
# ---------------------------------------------------------------------------

class GARCHSimulator(BaseSimulator):
    """
    GARCH(1,1) simulator with volatility clustering.

    Variance equation::

        sigma^2_t = omega + alpha * epsilon^2_{t-1} + beta * sigma^2_{t-1}

    Returns::

        r_t = mu_r * dt + sigma_t * sqrt(dt) * Z_t,   Z_t ~ N(0,1)

    Parameters
    ----------
    mu_r   : float — Mean return per time step
    omega  : float — GARCH constant (long-run variance weight)
    alpha  : float — ARCH term (reaction to shocks)
    beta   : float — GARCH term (variance persistence)
    dt     : float — Time step size in years
    """

    def __init__(
        self,
        mu_r: float = 0.0003,
        omega: float = 1e-6,
        alpha: float = 0.10,
        beta: float = 0.85,
        dt: float = 1 / 252,
    ):
        if alpha < 0 or beta < 0 or omega <= 0:
            raise ValueError("omega > 0 and alpha, beta >= 0 required")
        if alpha + beta >= 1:
            raise ValueError("alpha + beta must be < 1 for stationarity")
        self.mu_r = mu_r
        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        self.dt = dt
        # Long-run variance
        self.var_lr = omega / (1 - alpha - beta)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate(
        self,
        S0: float,
        n_steps: int,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Return simulated price paths of shape (n_paths, n_steps+1)."""
        if S0 <= 0:
            raise ValueError("S0 must be positive")

        rng = self._make_rng(seed)
        Z = rng.standard_normal((n_paths, n_steps))

        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = S0

        var = np.full(n_paths, self.var_lr)

        for t in range(n_steps):
            sigma_t = np.sqrt(var * self.dt)
            r_t = self.mu_r * self.dt + sigma_t * Z[:, t]
            paths[:, t + 1] = paths[:, t] * np.exp(r_t)

            eps_sq = (Z[:, t] * sigma_t) ** 2
            var = self.omega + self.alpha * eps_sq + self.beta * var

        return paths

    @classmethod
    def from_returns(
        cls,
        returns: np.ndarray,
        dt: float = 1 / 252,
        n_iter: int = 100,
    ) -> "GARCHSimulator":
        """
        Simple moment-matching calibration from historical returns.
        For production use, consider arch/statsmodels MLE fitting.
        """
        returns = np.asarray(returns, dtype=float)
        mu_r = float(np.mean(returns))
        var = float(np.var(returns, ddof=1))

        # Rough moment calibration: assume alpha=0.10, beta=0.85
        alpha, beta = 0.10, 0.85
        omega = var * (1 - alpha - beta)
        return cls(mu_r=mu_r, omega=max(omega, 1e-9), alpha=alpha, beta=beta, dt=dt)

    def __repr__(self) -> str:
        return (
            f"GARCHSimulator(mu_r={self.mu_r:.6f}, omega={self.omega:.2e}, "
            f"alpha={self.alpha:.4f}, beta={self.beta:.4f})"
        )