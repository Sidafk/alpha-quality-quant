# alpha-quality-quant
Quant research and paper-trading pipeline for Indian midcaps. It ranks stocks by regression alpha
divided by downside residual volatility, applies a momentum gate and a liquidity filter, and tracks
a two-stock portfolio. The same scoring code drives the live scanner and the backtest engine.

Backtest results, including costs, a walk-forward test and known biases, are in
[alpha-quality-repo/README.md](alpha-quality-repo/README.md#2-backtest-results). In short: before
costs the signal is strong, but at its turnover it does not beat the Nifty Midcap 50 after costs,
and the universe is survivorship-biased.
