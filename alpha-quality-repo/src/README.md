# Automated Strategy Pipeline

This module implements the "Alpha Quality" trading lifecycle, moving from raw market data to optimized execution signals. It is designed for reliability and minimal slippage.

## 1. Data Ingestion & Liquidity Gate
The pipeline begins by filtering the Nifty Midcap 100 universe for **Liquidity Constraints**. Only stocks with a daily volume exceeding **₹10 Crores** are considered. This ensures the strategy can be executed in a live environment without significant market impact or slippage.

## 2. Automated Ranking Engine
The ranking engine (`scanner_v8_final.py`) performs vectorized OLS regressions across the liquid universe. It uses an **adaptive smoothing window** (determined by the Research module) to calculate the "Alpha Quality Score" for each ticker, selecting the Top 2 candidates for the portfolio.

## 3. Simulation-Based Execution
The system is designed for a **Market-on-Close (MOC) Execution style** through a manual rebalancing module.
*   **Execution Logic:** Orders are calculated shortly before market close, and the `manager.py` module tracks simulated holdings, cash, and P&L.
*   **Friction Modeling:** The simulation accounts for 0.1% slippage and 0.4% combined transaction costs (STT, Brokerage, and Exchange fees) to ensure performance metrics are realistic.

## 4. Key Components
*   `scanner_v8_final.py`: The production-grade ranking engine.
*   `import_universe.py`: Module for fetching the latest index constituents.
*   `update_universe.py`: Filtering logic for volume and liquidity constraints.
*   `manager.py`: Core logic for rebalancing and order sizing.
