# Algorithmic Trading Backtester

A Python backtesting engine that tests rule-based trading signals — a
moving-average momentum crossover and an RSI mean-reversion strategy —
against a buy-and-hold baseline, reporting Sharpe ratio and max drawdown.

![Equity Curves](outputs/backtester_equity_curves.png)

## How it works

- Signal 1: 20/50-day moving-average crossover (momentum) — long when the
  fast average is above the slow average.
- Signal 2: RSI(14) mean-reversion — long when RSI < 30, flat when RSI > 70.
- Trades execute on the next day's price (not same-day) to avoid look-ahead
  bias, and a 5 bps transaction cost is applied per trade to avoid
  overstating returns.
- Performance is benchmarked using annualized return, Sharpe ratio, and
  maximum drawdown against a buy-and-hold baseline.

## Key results (1,260 trading days, simulated 5-year series)

| Strategy | Ann. Return | Sharpe | Max Drawdown |
|---|---|---|---|
| Momentum (20/50 MA) | -8.41% | -0.61 | -41.52% |
| Mean Reversion (RSI) | 7.09% | 0.45 | -31.09% |
| Buy & Hold | -1.26% | -0.06 | -38.57% |

Momentum underperformed in this backtest — likely due to whipsaws in a
choppy, non-trending simulated series combined with transaction costs on
frequent crossovers. Mean-reversion outperformed both alternatives on a
risk-adjusted basis.

## Limitations

Prices are simulated via Geometric Brownian Motion, not real historical
data, since the build environment lacked market data API access. Swap
`generate_price_series()` for a real ticker (e.g. via yFinance) to backtest
on actual market history — results will likely differ from the simulated
run above.

## Run it

```bash
pip install -r requirements.txt
python backtester.py
```
