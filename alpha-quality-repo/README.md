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

### The "Alpha Quality" Score
Standard momentum strategies often fail because they capture "High Beta" or "Lucky Jump" stocks. To solve this, we define a **Quality Metric** that rewards smooth trends and penalizes erratic behavior.

$$Score = \frac{\alpha}{\sigma_{\epsilon(downside)}}$$

1.  **Isolating Alpha:** By focusing on the intercept ($\alpha$), we ensure we are buying stocks that go up even when the market is flat.
2.  **Sortino-Based Risk Adjustment:** Instead of using total residual volatility, we use **Downside Residual Volatility** ($\sigma_{\epsilon(downside)}$). 
    *   **The Logic:** If a stock has a "positive surprise" (a massive green candle above the trend line), it increases total volatility but is actually a good thing for a trader. 
    *   **The Math:** We only penalize residuals where $\epsilon_t < 0$. This allows the strategy to stay in "explosive" upside trends while exiting quickly when the "smoothness" of the trend breaks to the downside.

---

## 2. Backtest Results

All numbers come from `python research/backtest_v8.py --end 2026-12-24`, which runs the
**same code the live scanner uses** (`src/alpha_score.py`) through one engine
(`research/engine.py`). Period: 2015-01-01 to 2026-12-23. Capital ₹1 lakh, top 2 stocks,
equal weight, trades at the close on the previous day's scan.

| V8 strategy | CAGR | Max drawdown | Sharpe |
|---|---|---|---|
| Fixed 48-day smoothing, original fee model, T+1 | 8.5% | −47% | 0.46 |
| Fixed 48-day smoothing, lower-fee estimate, T+0 | 21.1% | −44% | 0.77 |
| Walk-forward (window re-chosen each quarter), original fees, T+1 | −4.1% | −73% | −0.06 |
| Walk-forward, lower-fee estimate, T+0 | 14.3% | −47% | 0.59 |
| *Nifty Midcap 50 (price index, no dividends)* | *14.9%* | *−49%* | *0.79* |
| *Nifty 50 (price index, no dividends)* | *9.7%* | *−38%* | *0.67* |

**Original fee model:** 0.1% buy, 0.4% on profitable sells / 0.1% on losing sells, 0.1% slippage,
sale proceeds locked until the next day. **Lower-fee estimate:** about 0.12% per side, 0.05%
slippage, proceeds reusable the same day. It is an unverified estimate; check your broker's
contract notes. Neither includes short-term capital gains tax.

### What the numbers say
* **Turnover decides the result.** The top-2 list changes on about 27% of trading days
  (median holding 5 days, ~68 round trips a year). Without any costs the same signals give
  35.6% CAGR, so costs absorb most of the edge.
* **The fixed 48-day window was chosen by looking back at history.** The walk-forward, which
  re-chooses the window using only past data, is the fairer test. It roughly matches the
  Midcap 50 index at low fees and loses money at the original fees.
* **The results are optimistic (survivorship bias).** `master_universe.txt` is *today's*
  Nifty Midcap 100. Stocks that left the index or were delisted are missing, and 34 of the
  100 have no price history before 2015. A clean test needs point-in-time index membership,
  which this repo does not have.
* **Circuit locks matter.** In 2020 PATANJALI closed at its +5% limit for months, which made
  its score about 1,000 times a typical one. Those days could not be bought. Ignoring locks
  adds about 4 points of CAGR.

### About the earlier 15.8% figure
Earlier versions of this README quoted a 15.8% out-of-sample CAGR from
`research/wfa_v5_autonomous.py`. That script does reproduce it (15.7% on the same data), but it
tests different rules from the V8 scanner (a 200-day market filter and no momentum gate), lets
sale proceeds be reused the same day, ignores circuit locks, and uses the same survivorship-biased
universe. On the V8 rules as traded the figure is the one in the table above.

---

## 3. System Architecture

*   **`src/alpha_score.py`**: The score, smoothing, momentum gate and top-2 pick. Shared by the live scanner and the backtests.
*   **`src/scanner_v8_final.py`**: Daily scan. Writes `scan_results_v8.csv`.
*   **`src/manager.py`**: Paper portfolio. Account `v8_final` (menu 8) trades the V8 scan and skips stocks that failed the gate.
*   **`src/update_universe.py`**: Liquidity filter (>₹10 Cr average daily turnover). Reads `master_universe.txt` and writes `liquid_universe.txt`, which the scanners use when it exists.
*   **`research/engine.py`, `research/backtest_v8.py`**: The backtest above.
*   **`monitoring/`**: Health monitor (drift from the scan, concentration, 60-day Sharpe of current holdings) and a P&L dashboard.
*   **`quant_cli.py`**: Menu for the daily workflow.
*   Scanners v1–v6 and the other `research/` scripts are earlier versions, kept for history.

## 4. How to Use

```bash
pip install -r requirements.txt
python quant_cli.py                    # daily workflow menu
python research/backtest_v8.py         # reproduce the results table (downloads prices once)
python -m pytest tests                 # run the tests
```

## 5. Disclaimer
This project is for **educational and research purposes only**. It is not investment advice. The backtests above are survivorship-biased and do not show an edge over the midcap index after costs. Past performance does not guarantee future returns.
