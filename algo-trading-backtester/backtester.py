"""
Algorithmic Trading Backtester
-------------------------------
Backtests rule-based signals (moving-average momentum + RSI mean-reversion)
against a buy-and-hold baseline, reporting Sharpe ratio and max drawdown.

Note: uses a simulated GBM price series since this sandbox has no internet
access to a live market data API. Swap `generate_price_series()` for a
yfinance pull locally to backtest on a real ticker.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_price_series(days=1260, s0=100, mu=0.08, sigma=0.22, seed=42):
    """Simulate a daily price series via Geometric Brownian Motion (~5yrs)."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), days)
    prices = s0 * np.exp(np.cumsum(shocks))
    dates = pd.bdate_range("2021-01-01", periods=days)
    return pd.Series(prices, index=dates, name="close")


def momentum_signal(price, fast=20, slow=50):
    """Long when fast MA > slow MA, flat otherwise."""
    fast_ma = price.rolling(fast).mean()
    slow_ma = price.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(int)


def rsi(price, window=14):
    delta = price.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = -delta.clip(upper=0).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def mean_reversion_signal(price, window=14, oversold=30, overbought=70):
    """Long when RSI < oversold, flat when RSI > overbought, else hold prior."""
    r = rsi(price, window)
    signal = pd.Series(np.nan, index=price.index)
    signal[r < oversold] = 1
    signal[r > overbought] = 0
    return signal.ffill().fillna(0)


def backtest(price, signal, cost_bps=5):
    """Apply next-day execution and a per-trade transaction cost."""
    returns = price.pct_change()
    position = signal.shift(1).fillna(0)  # trade on next day's open
    turnover = position.diff().abs().fillna(0)
    strat_returns = position * returns - turnover * (cost_bps / 10000)
    equity = (1 + strat_returns).cumprod()
    return strat_returns, equity


def performance_stats(returns, label):
    ann_return = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0
    equity = (1 + returns).cumprod()
    drawdown = (equity / equity.cummax() - 1).min()
    print(f"{label:20s} | Ann. Return: {ann_return:6.2%} | Sharpe: {sharpe:5.2f} | Max DD: {drawdown:7.2%}")
    return sharpe, drawdown


if __name__ == "__main__":
    price = generate_price_series()

    mom_sig = momentum_signal(price)
    mr_sig = mean_reversion_signal(price)
    bh_sig = pd.Series(1, index=price.index)  # buy and hold

    mom_ret, mom_eq = backtest(price, mom_sig)
    mr_ret, mr_eq = backtest(price, mr_sig)
    bh_ret, bh_eq = backtest(price, bh_sig, cost_bps=0)

    print(f"Backtest window: {price.index[0].date()} to {price.index[-1].date()} "
          f"({len(price)} trading days)\n")
    performance_stats(mom_ret, "Momentum (20/50 MA)")
    performance_stats(mr_ret, "Mean Reversion (RSI)")
    performance_stats(bh_ret, "Buy & Hold")

    plt.figure(figsize=(10, 5.5))
    plt.plot(mom_eq, label="Momentum (20/50 MA)", color="#2563eb")
    plt.plot(mr_eq, label="Mean Reversion (RSI)", color="#059669")
    plt.plot(bh_eq, label="Buy & Hold", color="#6b7280", linestyle="--")
    plt.title("Strategy Equity Curves vs Buy & Hold")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/backtester_equity_curves.png", dpi=150)
    print("\nSaved chart to backtester_equity_curves.png")
