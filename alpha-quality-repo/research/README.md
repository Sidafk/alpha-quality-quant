# Quantitative Research System (Alpha Quality)

This module contains the mathematical foundation and backtesting engines used to validate the Alpha Quality thesis. The research focuses on isolating idiosyncratic Alpha while strictly mitigating selection and hindsight biases.

## 1. Mathematical Methodology
The strategy identifies equities that exhibit consistent excess returns relative to the Nifty 50 benchmark. We use **Ordinary Least Squares (OLS) Regression** to decompose daily returns:

$$R_{p,t} = \alpha + \beta R_{m,t} + \epsilon_t$$

The "Alpha Quality Score" is defined as the intercept ($\alpha$) divided by the **Downside Residual Volatility** ($\sigma_{\epsilon(downside)}$). This ensures we capture smooth, persistent trends rather than high-beta volatility.

## 2. Walk-Forward Optimization (WFA)
To ensure the strategy is robust and not "curve-fitted," we employed a **Walk-Forward Analysis** (WFA) from 2015 to 2025.

*   **Training Window:** 24 months (used to identify optimal smoothing parameters: 12d to 60d).
*   **Testing Window:** 3 months (Out-of-Sample).
*   **Result:** The strategy achieved a **15.8% CAGR** in this strictly autonomous, out-of-sample environment.

## 3. Files in this Directory
*   `wfa_v5_autonomous.py`: The core WFA engine for parameter re-calibration.
*   `backtest_championship.py`: Historical simulation (2010–2025) comparing all strategy versions.
*   `backtest_reality.py`: Friction-adjusted backtest accounting for 0.4% sell fees and T+1 delays.
