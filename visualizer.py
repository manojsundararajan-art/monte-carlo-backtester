"""
visualizer.py
=============
Plotting and visualisation utilities for Monte Carlo backtest results.

All functions return ``matplotlib.figure.Figure`` objects so they can be
displayed in Jupyter notebooks, saved to disk, or embedded in reports.

Requires: matplotlib, seaborn
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False


def _require_mpl():
    if not _HAS_MPL:  # pragma: no cover
        raise ImportError(
            "matplotlib and seaborn are required for visualisation. "
            "Install them with: pip install matplotlib seaborn"
        )


PALETTE = {
    "bg": "#0f1117",
    "surface": "#1a1d2e",
    "accent": "#00d4aa",
    "warn": "#ff6b6b",
    "neutral": "#8892b0",
    "p5":  "#ff6b6b",
    "p25": "#ffa94d",
    "p50": "#00d4aa",
    "p75": "#74c0fc",
    "p95": "#b197fc",
}


def _setup_style():
    """Configure a dark, clean matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["surface"],
        "axes.edgecolor":    "#2a2d3e",
        "axes.labelcolor":   PALETTE["neutral"],
        "xtick.color":       PALETTE["neutral"],
        "ytick.color":       PALETTE["neutral"],
        "text.color":        "#ccd6f6",
        "grid.color":        "#2a2d3e",
        "grid.linestyle":    "--",
        "grid.linewidth":    0.6,
        "axes.grid":         True,
        "legend.facecolor":  PALETTE["surface"],
        "legend.edgecolor":  "#2a2d3e",
        "font.family":       "monospace",
    })


# ---------------------------------------------------------------------------
# Plot 1: Fan chart of equity curves
# ---------------------------------------------------------------------------

def plot_equity_fan(
    equity_curves: np.ndarray,
    percentiles: Sequence[int] = (5, 25, 50, 75, 95),
    initial_capital: float = 10_000.0,
    title: str = "Monte Carlo Equity Curve Fan",
    max_sample_paths: int = 200,
    figsize: tuple = (14, 7),
) -> "plt.Figure":
    """
    Fan chart showing percentile equity curve bands.

    Plots a random sample of individual paths in the background plus
    solid lines for each requested percentile.

    Parameters
    ----------
    equity_curves    : (n_paths, n_steps+1) array
    percentiles      : tuple of integer percentiles to highlight
    initial_capital  : used for y-axis normalisation label
    title            : plot title
    max_sample_paths : number of individual ghost paths to draw
    figsize          : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    fig, ax = plt.subplots(figsize=figsize)
    n_paths, n_steps = equity_curves.shape[0], equity_curves.shape[1] - 1
    x = np.arange(n_steps + 1)

    # Ghost paths
    sample_idx = np.random.choice(
        n_paths, size=min(max_sample_paths, n_paths), replace=False
    )
    for i in sample_idx:
        ax.plot(
            x,
            equity_curves[i],
            color=PALETTE["neutral"],
            alpha=0.04,
            linewidth=0.6,
        )

    # Percentile bands
    pct_colors = {5: PALETTE["p5"], 25: PALETTE["p25"], 50: PALETTE["p50"],
                  75: PALETTE["p75"], 95: PALETTE["p95"]}

    curves = {p: np.percentile(equity_curves, p, axis=0) for p in percentiles}

    # Shaded IQR band
    if 25 in curves and 75 in curves:
        ax.fill_between(x, curves[25], curves[75], alpha=0.12,
                        color=PALETTE["accent"])

    for p in percentiles:
        lw = 2.5 if p == 50 else 1.2
        ls = "-" if p == 50 else "--"
        ax.plot(
            x, curves[p],
            color=pct_colors.get(p, PALETTE["neutral"]),
            linewidth=lw, linestyle=ls,
            label=f"p{p}",
            zorder=5,
        )

    # Horizontal break-even line
    ax.axhline(initial_capital, color="#ffffff", linewidth=0.8,
               linestyle=":", alpha=0.4, label="Break-even")

    ax.set_title(title, fontsize=14, pad=12, color="#ccd6f6")
    ax.set_xlabel("Trading Days", fontsize=11)
    ax.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"${v:,.0f}"
    ))
    ax.legend(framealpha=0.8, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 2: Final return distribution histogram
# ---------------------------------------------------------------------------

def plot_return_distribution(
    equity_curves: np.ndarray,
    title: str = "Final Return Distribution",
    figsize: tuple = (12, 6),
) -> "plt.Figure":
    """
    Histogram of final path returns with VaR/CVaR markers.

    Parameters
    ----------
    equity_curves : (n_paths, n_steps+1) array
    title         : plot title
    figsize       : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    final_returns = (equity_curves[:, -1] / equity_curves[:, 0] - 1) * 100

    fig, ax = plt.subplots(figsize=figsize)

    # KDE + histogram
    sns.histplot(
        final_returns,
        bins=60,
        kde=True,
        ax=ax,
        color=PALETTE["accent"],
        alpha=0.55,
        line_kws={"lw": 2.0},
    )

    # VaR / CVaR markers
    var95 = np.percentile(final_returns, 5)
    cvar95 = np.mean(final_returns[final_returns <= var95])
    median = np.median(final_returns)

    ax.axvline(var95,  color=PALETTE["warn"],   linewidth=1.8,
               linestyle="--", label=f"VaR 95%:  {var95:+.2f}%")
    ax.axvline(cvar95, color="#ff4444", linewidth=1.8,
               linestyle="-.",  label=f"CVaR 95%: {cvar95:+.2f}%")
    ax.axvline(median, color=PALETTE["p50"],  linewidth=1.8,
               linestyle="-",   label=f"Median:   {median:+.2f}%")
    ax.axvline(0,      color="#ffffff", linewidth=0.8,
               linestyle=":",   alpha=0.4, label="Break-even")

    ax.set_title(title, fontsize=14, pad=12, color="#ccd6f6")
    ax.set_xlabel("Total Return (%)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(framealpha=0.8, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 3: Drawdown time series
# ---------------------------------------------------------------------------

def plot_drawdown(
    equity_curve: np.ndarray,
    title: str = "Drawdown — Median Path",
    figsize: tuple = (14, 5),
) -> "plt.Figure":
    """
    Drawdown chart for a single equity curve (use median path).

    Parameters
    ----------
    equity_curve : 1-D array
    title        : plot title
    figsize      : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100

    fig, ax = plt.subplots(figsize=figsize)

    ax.fill_between(
        np.arange(len(drawdown)),
        drawdown,
        0,
        color=PALETTE["warn"],
        alpha=0.35,
    )
    ax.plot(drawdown, color=PALETTE["warn"], linewidth=1.0)

    mdd = np.min(drawdown)
    mdd_idx = int(np.argmin(drawdown))
    ax.annotate(
        f"MDD: {mdd:.2f}%",
        xy=(mdd_idx, mdd),
        xytext=(mdd_idx + max(5, len(drawdown) // 20), mdd * 0.7),
        arrowprops={"arrowstyle": "->", "color": PALETTE["warn"]},
        color=PALETTE["warn"],
        fontsize=9,
    )
    ax.axhline(0, color="#ffffff", linewidth=0.6, linestyle=":")

    ax.set_title(title, fontsize=14, pad=12, color="#ccd6f6")
    ax.set_xlabel("Trading Days", fontsize=11)
    ax.set_ylabel("Drawdown (%)", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 4: Rolling Sharpe ratio
# ---------------------------------------------------------------------------

def plot_rolling_sharpe(
    equity_curve: np.ndarray,
    window: int = 63,
    risk_free_rate: float = 0.05,
    periods_per_year: int = 252,
    title: str = "Rolling Sharpe Ratio (63-day)",
    figsize: tuple = (14, 5),
) -> "plt.Figure":
    """
    Rolling Sharpe ratio for a single equity curve.

    Parameters
    ----------
    equity_curve     : 1-D array
    window           : rolling window in bars
    risk_free_rate   : annualised risk-free rate
    periods_per_year : trading periods per year
    title            : plot title
    figsize          : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    log_ret = pd.Series(np.diff(np.log(equity_curve)))
    rf_daily = risk_free_rate / periods_per_year
    excess = log_ret - rf_daily

    rolling_mean = excess.rolling(window).mean()
    rolling_std  = excess.rolling(window).std(ddof=1)
    sharpe = (rolling_mean / rolling_std * np.sqrt(periods_per_year)).fillna(0)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(sharpe))

    ax.fill_between(x, sharpe, 0,
                    where=(sharpe >= 0), color=PALETTE["accent"], alpha=0.3)
    ax.fill_between(x, sharpe, 0,
                    where=(sharpe < 0),  color=PALETTE["warn"],   alpha=0.3)
    ax.plot(x, sharpe, color=PALETTE["accent"], linewidth=1.2)
    ax.axhline(0, color="#ffffff", linewidth=0.6, linestyle=":")
    ax.axhline(1, color=PALETTE["neutral"], linewidth=0.6, linestyle="--", alpha=0.5)

    ax.set_title(title, fontsize=14, pad=12, color="#ccd6f6")
    ax.set_xlabel("Trading Days", fontsize=11)
    ax.set_ylabel("Rolling Sharpe", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 5: Strategy comparison bar chart
# ---------------------------------------------------------------------------

def plot_strategy_comparison(
    results: dict,
    metrics: Sequence[str] = ("cagr", "sharpe_ratio", "max_drawdown", "calmar_ratio"),
    figsize: tuple = (14, 8),
) -> "plt.Figure":
    """
    Bar chart comparing multiple strategy results on key metrics.

    Parameters
    ----------
    results : dict — {strategy_name: BacktestResult}
    metrics : metric names from MetricsReport
    figsize : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    strategy_names = list(results.keys())
    n_metrics = len(metrics)

    colors = [PALETTE["accent"], PALETTE["p75"], PALETTE["p25"], PALETTE["warn"]]
    metric_labels = {
        "cagr": "CAGR (%)",
        "sharpe_ratio": "Sharpe Ratio",
        "max_drawdown": "Max Drawdown (%)",
        "calmar_ratio": "Calmar Ratio",
        "total_return": "Total Return (%)",
        "sortino_ratio": "Sortino Ratio",
        "annualised_vol": "Ann. Volatility (%)",
    }

    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]

    for ax, metric, color in zip(axes, metrics, colors * 10):
        values = []
        for name in strategy_names:
            report = results[name].metrics_report
            val = getattr(report, metric, 0.0)
            # Convert to % where applicable
            if metric in ("cagr", "total_return", "max_drawdown",
                          "annualised_vol", "var_95", "cvar_95"):
                val = val * 100
            values.append(val)

        bars = ax.barh(strategy_names, values, color=color, alpha=0.8)
        ax.axvline(0, color="#ffffff", linewidth=0.6, linestyle=":")

        for bar, val in zip(bars, values):
            ax.text(
                val + (max(values, default=1) * 0.02),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                va="center", fontsize=8, color="#ccd6f6",
            )

        ax.set_title(metric_labels.get(metric, metric), fontsize=10, color="#ccd6f6")
        ax.tick_params(labelsize=8)

    fig.suptitle("Strategy Comparison", fontsize=14, color="#ccd6f6", y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 6: Full dashboard
# ---------------------------------------------------------------------------

def plot_dashboard(
    result,
    title: str = "Monte Carlo Backtest Dashboard",
    figsize: tuple = (18, 12),
) -> "plt.Figure":
    """
    Combined 4-panel dashboard for a single :class:`BacktestResult`.

    Panels:
    1. Equity fan chart
    2. Final return distribution
    3. Median path drawdown
    4. Rolling Sharpe (median path)

    Parameters
    ----------
    result  : BacktestResult
    title   : figure super-title
    figsize : matplotlib figsize

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    _setup_style()

    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=16, color="#ccd6f6", y=1.01)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    median_eq = np.median(result.equity_curves, axis=0)

    # --- Panel 1: Fan chart
    ax1 = fig.add_subplot(gs[0, :])
    n_paths, n_steps_p1 = result.equity_curves.shape
    x = np.arange(n_steps_p1)
    pcts = [5, 25, 50, 75, 95]
    pct_colors = [PALETTE["p5"], PALETTE["p25"], PALETTE["p50"],
                  PALETTE["p75"], PALETTE["p95"]]
    curves = {p: np.percentile(result.equity_curves, p, axis=0) for p in pcts}

    sample_idx = np.random.choice(n_paths, size=min(150, n_paths), replace=False)
    for i in sample_idx:
        ax1.plot(x, result.equity_curves[i], color=PALETTE["neutral"],
                 alpha=0.04, linewidth=0.5)

    if 25 in curves and 75 in curves:
        ax1.fill_between(x, curves[25], curves[75], alpha=0.12,
                         color=PALETTE["accent"])
    for p, c in zip(pcts, pct_colors):
        lw, ls = (2.5, "-") if p == 50 else (1.0, "--")
        ax1.plot(x, curves[p], color=c, linewidth=lw, linestyle=ls, label=f"p{p}")

    ic = result.config.get("initial_capital", result.equity_curves[0, 0])
    ax1.axhline(ic, color="#ffffff", linewidth=0.7, linestyle=":", alpha=0.4)
    ax1.set_title("Equity Curve Fan Chart", fontsize=11, color="#ccd6f6")
    ax1.set_xlabel("Steps"); ax1.set_ylabel("Portfolio Value ($)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"${v:,.0f}"))
    ax1.legend(fontsize=8, framealpha=0.8)

    # --- Panel 2: Return distribution
    ax2 = fig.add_subplot(gs[1, 0])
    final_returns = (result.equity_curves[:, -1] / result.equity_curves[:, 0] - 1) * 100
    sns.histplot(final_returns, bins=50, kde=True, ax=ax2, color=PALETTE["accent"],
                 alpha=0.5, line_kws={"lw": 1.5})
    var95 = np.percentile(final_returns, 5)
    ax2.axvline(var95, color=PALETTE["warn"], lw=1.5, ls="--",
                label=f"VaR95: {var95:.1f}%")
    ax2.axvline(np.median(final_returns), color=PALETTE["p50"], lw=1.5,
                label=f"Med: {np.median(final_returns):.1f}%")
    ax2.axvline(0, color="#ffffff", lw=0.7, ls=":", alpha=0.4)
    ax2.set_title("Final Return Distribution", fontsize=11, color="#ccd6f6")
    ax2.set_xlabel("Total Return (%)"); ax2.set_ylabel("Count")
    ax2.legend(fontsize=8, framealpha=0.8)

    # --- Panel 3: Drawdown
    ax3 = fig.add_subplot(gs[1, 1])
    running_max = np.maximum.accumulate(median_eq)
    dd = (median_eq - running_max) / running_max * 100
    ax3.fill_between(np.arange(len(dd)), dd, 0, color=PALETTE["warn"], alpha=0.35)
    ax3.plot(dd, color=PALETTE["warn"], lw=1.0)
    ax3.axhline(0, color="#ffffff", lw=0.6, ls=":")
    ax3.set_title("Drawdown — Median Path", fontsize=11, color="#ccd6f6")
    ax3.set_xlabel("Steps"); ax3.set_ylabel("Drawdown (%)")

    fig.tight_layout()
    return fig