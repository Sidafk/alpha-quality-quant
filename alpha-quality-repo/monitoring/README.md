# Risk & Performance Monitoring

This module provides the necessary "Safety Railings" for the Alpha Quality strategy. It monitors the divergence between theoretical performance and live execution.

## 1. Portfolio Health Monitoring
Active strategies often suffer from **Alpha Decay** as market conditions shift. The `health_monitor.py` script tracks:
*   **Sharpe Ratio Decay:** Monitoring if the strategy's risk-adjusted return is trending below historical benchmarks.
*   **Portfolio Drift:** Measuring the distance between the "Target Portfolio" (the ideal scanner picks) and the "Actual Portfolio" (current holdings).

## 2. Risk Metrics
The monitoring system maintains a continuous record of the **2.17 Sortino Ratio**, specifically tracking downside-only volatility to ensure the strategy exits "broken trends" quickly. This was critical for navigating high-volatility events like the 2020 market crash.

## 3. Real-Time Dashboard
The system generates a daily summary of P&L, sector concentration, and risk alerts, allowing for proactive human intervention if a strategy begins to drift significantly from its research-validated parameters.

## 4. Key Components
*   `health_monitor.py`: The primary engine for tracking drift and Sharpe decay.
*   `track_performance.py`: Dashboard logic for P&L visualization and historical tracking.
