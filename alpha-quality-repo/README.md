# Alpha Quality: Quantitative Midcap Strategy

A Python-based quantitative research project and automated trading pipeline focused on isolating high-consistency excess returns (Alpha) in the Indian Midcap equity market.

## 1. The Mathematical Thesis

The core objective of this strategy is to identify equities that exhibit **consistent outperformance** relative to the benchmark (Nifty 50), rather than those driven by sheer volatility or market-wide beta.

### The Linear Regression Framework
We decompose a stock's returns using the Capital Asset Pricing Model (CAPM) logic via ordinary least squares (OLS) regression:

$$R_{i,t} = \alpha_i + \beta_i R_{m,t} + \epsilon_{i,t}$$

Where:
*   $R_{i,t}$: Daily return of the stock.
*   $R_{m,t}$: Daily return of the Benchmark (Nifty 50).
*   **$\alpha$ (Alpha):** The intercept—representing the idiosyncratic return independent of the market.
*   **$\beta$ (Beta):** The slope—representing sensitivity to market movements.
*   **$\epsilon$ (Residual):** The "error term" or the portion of returns not explained by the market.

### Why it Works: The "Alpha Quality" Score
Standard momentum strategies often fail because they capture "High Beta" or "Lucky Jump" stocks. To solve this, we define a **Quality Metric** that rewards smooth trends and penalizes erratic behavior.

$$Score = \frac{\alpha}{\sigma_{\epsilon(downside)}}$$

1.  **Isolating Alpha:** By focusing on the intercept ($\alpha$), we ensure we are buying stocks that go up even when the market is flat.
2.  **Sortino-Based Risk Adjustment:** Instead of using total residual volatility, we use **Downside Residual Volatility** ($\sigma_{\epsilon(downside)}$). 
    *   **The Logic:** If a stock has a "positive surprise" (a massive green candle above the trend line), it increases total volatility but is actually a good thing for a trader. 
    *   **The Math:** We only penalize residuals where $\epsilon_t < 0$. This allows the strategy to stay in "explosive" upside trends while exiting quickly when the "smoothness" of the trend breaks to the downside.

---

## 2. Research & Validation

### Walk-Forward Optimization (WFA)
To avoid the common pitfall of **Hindsight Bias**, the strategy was validated using a **Walk-Forward Analysis (WFA)** from 2015 to 2025.

*   **Process:** The system "acts" as if it is in the past. It looks at the previous 24 months of data to find the optimal smoothing window (12d to 60d) and applies it to the *next* 3 months.
*   **Results:** In this strictly out-of-sample environment, the strategy achieved a **15.8% CAGR**.
*   **Comparison:** While "hindsight-optimized" backtests (picking one fixed window for 10 years) show 54% CAGR, the WFA result is the **realistic, honest performance** expected in a live environment.

### Real-World Friction
The research includes a "Reality Check" module that models:
*   **Slippage:** 0.1% per trade.
*   **Fees:** 0.1% Buy / 0.4% Sell (inclusive of taxes/STT).
*   **Settlement:** T+1 capital lock simulation.

---

## 3. System Architecture

The project is organized into a modular pipeline:

*   **`src/`**: Core logic including `scanner_v8_final.py` (The Production Model).
*   **`research/`**: Backtesting engines and WFA modules used to validate the thesis.
*   **`monitoring/`**: Sharpe decay tracking, portfolio drift, and P&L dashboard.
*   **`quant_cli.py`**: A unified Command Line Interface for daily operations:
    1.  **Universe Ingestion:** Fetching liquid Midcaps (>₹10Cr volume).
    2.  **Ranking Engine:** OLS regression engine for ~100 tickers.
    3.  **Health Monitor:** Tracking Sharpe decay and portfolio drift.

## 4. How to Use

### Requirements
```bash
pip install -r requirements.txt
```

### Execution
Run the CLI to access all modules:
```bash
python quant_cli.py
```

---

## 5. Disclaimer
This project is for **educational and research purposes only**. Quantitative trading involves significant risk. Historical performance, especially out-of-sample WFA results, does not guarantee future returns.
