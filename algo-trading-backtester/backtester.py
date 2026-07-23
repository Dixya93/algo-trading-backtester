"""
Algorithmic Trading Backtester
--------------------------------
This tests two simple trading rules against a "just buy and hold" baseline,
using simulated price data (since I didn't have live market data access
when I built this).

The 4 things this code does, in order:
  1. Create a fake but realistic stock price history
  2. Build two trading signals: Momentum and Mean Reversion
  3. Simulate what would happen if you actually followed each signal
  4. Score each strategy using Sharpe ratio and max drawdown
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ===================================================================
# STEP 1: Create the fake price history
# ===================================================================
# We use something called Geometric Brownian Motion (GBM) - it's the
# standard way to simulate a stock price: small random daily moves,
# with a slight upward drift on average (like the market usually has).

def make_fake_prices(days=1260, start_price=100, drift=0.08, volatility=0.22, seed=42):
    rng = np.random.default_rng(seed)
    dt = 1 / 252  # one trading day, as a fraction of a year (252 trading days/year)

    # Each day's random % move (this is the "random walk" part)
    daily_shocks = rng.normal(
        (drift - 0.5 * volatility**2) * dt,
        volatility * np.sqrt(dt),
        days
    )

    prices = start_price * np.exp(np.cumsum(daily_shocks))
    dates = pd.bdate_range("2021-01-01", periods=days)
    return pd.Series(prices, index=dates, name="price")


price = make_fake_prices()


# ===================================================================
# STEP 2: Build the two trading signals
# ===================================================================

# --- Signal A: Momentum (20-day vs 50-day moving average) ---
# If the SHORT-term average price is above the LONG-term average,
# the stock is trending up -> we hold it. Otherwise -> we stay in cash.
def momentum_signal(price, fast=20, slow=50):
    fast_avg = price.rolling(fast).mean()
    slow_avg = price.rolling(slow).mean()
    return (fast_avg > slow_avg).astype(int)


# --- Signal B: Mean Reversion (using RSI) ---
# RSI measures whether a stock has been going up or down "too much"
# recently. Below 30 = oversold (likely to bounce back -> buy).
# Above 70 = overbought (likely to pull back -> get out).
def calculate_rsi(price, window=14):
    change = price.diff()
    avg_gain = change.clip(lower=0).rolling(window).mean()
    avg_loss = -change.clip(upper=0).rolling(window).mean()
    return 100 - (100 / (1 + avg_gain / avg_loss))


def mean_reversion_signal(price, window=14, buy_below=30, sell_above=70):
    rsi = calculate_rsi(price, window)
    signal = pd.Series(np.nan, index=price.index)
    signal[rsi < buy_below] = 1     # oversold -> buy
    signal[rsi > sell_above] = 0    # overbought -> sell
    return signal.ffill().fillna(0)  # hold previous decision until told otherwise


# ===================================================================
# STEP 3: Simulate actually following a signal
# ===================================================================
def backtest(price, signal, transaction_cost=0.0005):
    """
    signal: 1 means "hold the stock today", 0 means "hold cash today"

    Two realism rules, both important:
      - We act on YESTERDAY's signal, not today's (you can't trade on
        information before it exists - this avoids "look-ahead bias")
      - Every time we switch between stock and cash, it costs a little
        money (a real trading fee), so we don't overstate returns
    """
    daily_return = price.pct_change()
    position = signal.shift(1).fillna(0)
    switched_position = position.diff().abs().fillna(0)

    strategy_daily_return = position * daily_return - switched_position * transaction_cost
    growth_of_one_dollar = (1 + strategy_daily_return).cumprod()

    return strategy_daily_return, growth_of_one_dollar


# ===================================================================
# STEP 4: Score each strategy
# ===================================================================
def summarize(daily_returns, label):
    annual_return = daily_returns.mean() * 252
    annual_volatility = daily_returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0

    growth = (1 + daily_returns).cumprod()
    max_drawdown = (growth / growth.cummax() - 1).min()

    print(f"{label:20s} | Annual Return: {annual_return:6.2%} | "
          f"Sharpe: {sharpe_ratio:5.2f} | Max Drawdown: {max_drawdown:7.2%}")


if __name__ == "__main__":
    # Build all three signals: momentum, mean-reversion, and plain buy-and-hold
    mom_signal = momentum_signal(price)
    rev_signal = mean_reversion_signal(price)
    hold_signal = pd.Series(1, index=price.index)  # always holding = buy and hold

    # Run the backtest for each
    mom_returns, mom_growth = backtest(price, mom_signal)
    rev_returns, rev_growth = backtest(price, rev_signal)
    hold_returns, hold_growth = backtest(price, hold_signal, transaction_cost=0)

    print(f"Backtest period: {price.index[0].date()} to {price.index[-1].date()} "
          f"({len(price)} trading days)\n")
    summarize(mom_returns, "Momentum")
    summarize(rev_returns, "Mean Reversion")
    summarize(hold_returns, "Buy & Hold")

    # Plot how $1 would have grown under each strategy
    plt.figure(figsize=(10, 5.5))
    plt.plot(mom_growth, label="Momentum (20/50 MA)", color="#2563eb")
    plt.plot(rev_growth, label="Mean Reversion (RSI)", color="#059669")
    plt.plot(hold_growth, label="Buy & Hold", color="#6b7280", linestyle="--")
    plt.title("Strategy Equity Curves vs Buy & Hold")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/backtester_equity_curves.png", dpi=150)
    print("\nChart saved.")
