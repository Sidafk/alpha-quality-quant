# Risk & Performance Monitoring

This module provides the necessary "Safety Railings" for the Alpha Quality strategy. It monitors the divergence between theoretical performance and live execution.

## 1. Portfolio Health Monitoring
Active strategies often suffer from **Alpha Decay** as market conditions shift. The `health_monitor.py` script tracks:
*   **Sharpe Check:** 60-day Sharpe of the positions you hold now, weighted by value, against the Nifty 50. There is no daily equity log yet, so this replays current holdings rather than measuring your realised record.
*   **Portfolio Drift:** Holdings in the `v8_final` account compared with the latest V8 picks (gate-passing only).

## 2. Risk Metrics
Concentration alert when one stock exceeds 60% of the account. Backtest risk figures (drawdown, Sharpe, Sortino) come from `research/backtest_v8.py`, not from this module.

## 3. Real-Time Dashboard
The system generates a daily summary of P&L, sector concentration, and risk alerts, allowing for proactive human intervention if a strategy begins to drift significantly from its research-validated parameters.

## 4. Key Components
*   `health_monitor.py`: The primary engine for tracking drift and Sharpe decay.
*   `track_performance.py`: Dashboard logic for P&L visualization and historical tracking.
