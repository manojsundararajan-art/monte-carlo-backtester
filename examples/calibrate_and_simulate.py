#!/usr/bin/env python3
"""
examples/calibrate_and_simulate.py
====================================
Demonstrates how to calibrate GBM parameters from historical data
(synthetic or real via yfinance) and run a Monte Carlo backtest.

Run:
    python examples/calibrate_and_simulate.py
    python examples/calibrate_and_simulate.py --ticker AAPL  # needs yfinance
"""

import argparse
import numpy as np

from monte_carlo_backtester import (
    GBMSimulator,
    BootstrapSimulator,
    BuyAndHold,
    SMACrossover,
    Backtester,
)
from monte_carlo_backtester.data import DataLoader


def main(ticker: str | None = None, n_paths: int = 500, seed: int = 0):
    print("=" * 60)
    print("  CALIBRATE & SIMULATE EXAMPLE")
    print("=" * 60)

    # ── 1. Load price data ──────────────────────────────────────────────
    if ticker:
        print(f"\nDownloading {ticker} from Yahoo Finance…")
        prices = DataLoader.from_yfinance(ticker, period="5y")
    else:
        print("\nUsing synthetic GBM price data (mu=0.08, sigma=0.18)…")
        prices = DataLoader.generate_synthetic(
            n_obs=1260,  # 5 years of daily data
            mu=0.08,
            sigma=0.18,
            S0=100.0,
            seed=42,
        )

    print(f"  Loaded {len(prices)} price observations")
    print(f"  Price range: ${prices.min():.2f} – ${prices.max():.2f}")

    # ── 2. Compute returns ──────────────────────────────────────────────
    log_rets = DataLoader.log_returns(prices.values)
    print(f"  Daily log return: mean={np.mean(log_rets)*252:.4f} ann., "
          f"vol={np.std(log_rets)*np.sqrt(252):.4f} ann.")

    # ── 3. Train / test split ───────────────────────────────────────────
    train_prices, test_prices = DataLoader.split_train_test(prices.values, test_fraction=0.2)
    train_returns = DataLoader.log_returns(train_prices)
    S0_test = float(test_prices[0])
    n_test  = len(test_prices) - 1

    print(f"\nTrain: {len(train_prices)} obs, Test: {len(test_prices)} obs")

    # ── 4. Calibrate GBM from training data ────────────────────────────
    gbm_sim = GBMSimulator.from_returns(train_returns, dt=1/252)
    print(f"\nCalibrated GBM: {gbm_sim}")

    # ── 5. Bootstrap simulator using training history ───────────────────
    boot_sim = BootstrapSimulator(train_returns, block_size=5)
    print(f"Bootstrap sim : {boot_sim}")

    # ── 6. Run GBM backtest on test window ─────────────────────────────
    print(f"\nRunning {n_paths} paths over {n_test} test steps…\n")

    for sim_name, sim in [("GBM", gbm_sim), ("Bootstrap", boot_sim)]:
        bt = Backtester(
            simulator=sim,
            strategy=SMACrossover(fast_window=10, slow_window=30),
            n_paths=n_paths,
            initial_capital=10_000.0,
            seed=seed,
        )
        result = bt.run(S0=S0_test, n_steps=n_test)

        m  = result.metrics_report
        mc = result.mc_stats
        print(f"  [{sim_name}] CAGR={m.cagr*100:+.2f}%  "
              f"Sharpe={m.sharpe_ratio:.3f}  "
              f"MaxDD={m.max_drawdown*100:.2f}%  "
              f"P(profit)={mc.probability_of_profit()*100:.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=None,
                        help="Yahoo Finance ticker (e.g. SPY). Requires yfinance.")
    parser.add_argument("--paths", type=int, default=500)
    parser.add_argument("--seed",  type=int, default=0)
    args = parser.parse_args()
    main(ticker=args.ticker, n_paths=args.paths, seed=args.seed)