# Quantitative Research System (Alpha Quality)

This module contains the mathematical foundation and backtesting engines used to validate the Alpha Quality thesis. The research focuses on isolating idiosyncratic Alpha while strictly mitigating selection and hindsight biases.

## 1. Mathematical Methodology
The strategy identifies equities that exhibit consistent excess returns relative to the Nifty 50 benchmark. We use **Ordinary Least Squares (OLS) Regression** to decompose daily returns:

$$R_{p,t} = \alpha + \beta R_{m,t} + \epsilon_t$$

The "Alpha Quality Score" is defined as the intercept ($\alpha$) divided by the **Downside Residual Volatility** ($\sigma_{\epsilon(downside)}$). This ensures we capture smooth, persistent trends rather than high-beta volatility.

## 2. Backtest Engine
`engine.py` simulates the V8 rules exactly as `src/scanner_v8_final.py` and `src/manager.py` apply them:
the score from `src/alpha_score.py`, a one-day signal lag, cash and share accounting, fees, slippage,
T+1 settlement of sale proceeds, and no trading on circuit-locked days. `walk_forward()` re-chooses
the smoothing window (12/24/48/60 days) each quarter from the previous two years only.

Results and caveats (including survivorship bias) are in the main README, section 2.

## 3. Files in this Directory
*   `backtest_v8.py`: Runs the engine. Prints a table of variants and the walk-forward, and saves a chart to `research/output/`.
*   `engine.py`: The simulation engine.
*   `overfitting.py`: Probability of Backtest Overfitting (CSCV) and the Deflated Sharpe Ratio.
*   `robustness_v8.py`: Runs 180 variants under both fee models, PBO, Deflated Sharpe, a random-pick control and returns by year.
*   `wfa_v5_autonomous.py`, `backtest_v5_reality_check.py`, `backtest_grand_championship.py`: **Legacy.** Each tests different rules from V8 and has its own copy of the scoring maths. Kept for history; do not quote their numbers for V8.
