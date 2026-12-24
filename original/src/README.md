# Automated Strategy Pipeline

This module implements the "Alpha Quality" trading lifecycle, moving from raw market data to optimized execution signals. It is designed for reliability and minimal slippage.

## 1. Data Ingestion & Liquidity Gate
The pipeline begins by filtering the Nifty Midcap 100 universe (`master_universe.txt`) for **Liquidity Constraints**. Only stocks with average daily turnover above **₹10 Crores** pass; they are written to `liquid_universe.txt`, and the master list is never modified. This ensures the strategy can be executed in a live environment without significant market impact or slippage.

## 2. Automated Ranking Engine
The ranking engine (`scanner_v8_final.py`, maths in `alpha_score.py`) runs rolling 21-day OLS regressions across the liquid universe and averages the score over 48 days. Stocks whose 10-day return is below −5% fail the momentum gate. The top 2 gate-passing stocks are the targets.

## 3. Simulation-Based Execution
The system is designed for a **Market-on-Close (MOC) Execution style** through a manual rebalancing module.
*   **Execution Logic:** Orders are calculated shortly before market close, and the `manager.py` module tracks simulated holdings, cash, and P&L.
*   **Charges:** The manager deducts about 0.15% on sells. You enter the actual fill prices.

## 4. Key Components
*   `scanner_v8_final.py`: The production-grade ranking engine.
*   `alpha_score.py`: The score, smoothing, gate and pick, shared with the backtests.
*   `import_csv_universe.py`: Rebuilds `master_universe.txt` from NSE's `ind_niftymidcap100list.csv` (download it from niftyindices.com).
*   `update_universe.py`: Filtering logic for volume and liquidity constraints.
*   `manager.py`: Rebalancing and order sizing. Account `v8_final` trades the V8 scan.
*   `scanner_v1_legacy.py` … `scanner_v6.py`: Earlier versions, kept for comparison.
