"""LEGACY - kept for history. These rules differ from the V8 scanner
(see research/README.md); use research/backtest_v8.py for V8 results.
"""
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os
import warnings
from datetime import datetime, timedelta

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_FILE = os.path.join(ROOT, "master_universe.txt")
BENCHMARK = "^NSEI"
LOOKBACK_DAYS = 21
WINDOWS_TO_TEST = [12, 24, 48, 60]  # The "Parameter Set"
START_DATE = "2015-01-01"
END_DATE = "2025-03-01"

# RIGOROUS PARAMETERS
SLIPPAGE = 0.001
FEE_BUY = 0.001
FEE_SELL_PROFIT = 0.004
CIRCUIT_LIMIT = 0.18

# ==========================================
# 2. CORE ENGINE
# ==========================================
def calculate_sortino_alpha_vectorized(stock_rets, bench_rets):
    if len(stock_rets) < LOOKBACK_DAYS: return np.nan
    try:
        beta, alpha = np.polyfit(bench_rets, stock_rets, 1)
        expected = alpha + beta * bench_rets
        residuals = stock_rets - expected
        downside = residuals.copy()
        downside[downside > 0] = 0
        d_vol = np.std(downside)
        return alpha / d_vol if d_vol > 0.00001 else alpha / 0.0001
    except:
        return np.nan

def run_simulation_segment(prices, all_scores, window_size, start_idx, end_idx, initial_capital, current_holdings, available_cash):
    """Runs a specific segment of time with a FIXED window_size"""
    
    # 200-Day SMA for Market Regime Filter
    bench_sma = prices[BENCHMARK].rolling(200).mean()
    smoothed_scores = all_scores.rolling(window=window_size, min_periods=window_size//2).mean()

    dates = prices.index[start_idx:end_idx]
    equity_curve = []
    
    for date in dates:
        # 1. Update Portfolio Value
        total_value = available_cash
        for ticker, shares in current_holdings.items():
            curr_price = prices.loc[date, ticker]
            if pd.isna(curr_price):
                 curr_price = prices.iloc[:prices.index.get_loc(date)].loc[:, ticker].dropna().iloc[-1]
            total_value += shares * curr_price
        
        equity_curve.append(total_value)

        # 2. Regime Filter
        is_market_ok = prices.loc[date, BENCHMARK] > bench_sma.loc[date]
        
        # 3. Decision Logic
        day_scores = smoothed_scores.loc[date].dropna()
        day_scores = day_scores.drop(BENCHMARK, errors='ignore')
        
        valid_universe = prices.loc[date, day_scores.index]
        day_scores = day_scores[valid_universe > 20] # Min Price
        
        if is_market_ok and not day_scores.empty:
            target_tickers = day_scores.sort_values(ascending=False).head(2).index.tolist()
        else:
            target_tickers = []

        # 4. Execution
        if set(target_tickers) != set(current_holdings.keys()):
            # Sell
            to_sell = [t for t in current_holdings.keys() if t not in target_tickers]
            for t in to_sell:
                p_exit = prices.loc[date, t]
                daily_move = (p_exit / prices.iloc[prices.index.get_loc(date)-1][t]) - 1
                if abs(daily_move) > CIRCUIT_LIMIT: continue
                available_cash += current_holdings[t] * p_exit * (1 - SLIPPAGE - FEE_SELL_PROFIT)
                del current_holdings[t]

            # Buy
            to_buy = [t for t in target_tickers if t not in current_holdings.keys()]
            if to_buy and available_cash > 1000:
                alloc = (available_cash * 0.99) / len(to_buy)
                for t in to_buy:
                    p_entry = prices.loc[date, t]
                    daily_move = (p_entry / prices.iloc[prices.index.get_loc(date)-1][t]) - 1
                    if abs(daily_move) > CIRCUIT_LIMIT: continue
                    gross_p = p_entry * (1 + SLIPPAGE + FEE_BUY)
                    shares = alloc // gross_p
                    if shares > 0:
                        current_holdings[t] = shares
                        available_cash -= shares * gross_p

    return equity_curve, current_holdings, available_cash

# ==========================================
# 3. AUTONOMOUS WALK-FORWARD WRAPPER
# ==========================================
def run_autonomous_wfa(prices):
    print("\n[PRE-CALC] Generating Base Alpha Scores...")
    returns = prices.pct_change()
    bench_ret = returns[BENCHMARK]
    all_scores = pd.DataFrame(index=prices.index, columns=prices.columns)
    
    for stock in prices.columns:
        if stock == BENCHMARK: continue
        s_rets = returns[stock].values
        b_rets = bench_ret.values
        scores = np.full(len(prices), np.nan)
        for i in range(150, len(prices)):
            scores[i] = calculate_sortino_alpha_vectorized(s_rets[i-21:i], b_rets[i-21:i])
        all_scores[stock] = scores

    # WFA SETUP
    # Train: 2 Years | Test: 1 Quarter (63 trading days approx)
    TRAIN_WINDOW = 252 * 2
    TEST_WINDOW = 63
    
    start_idx = prices.index.get_loc(prices.loc[START_DATE:].index[0])
    current_idx = start_idx
    
    total_equity = []
    total_dates = []
    
    capital = 100000.0
    holdings = {}
    cash = capital
    
    param_history = []
    
    print(f"\n[WFA] Starting Autonomous Loop from {prices.index[start_idx].date()}...")
    
    while current_idx < len(prices) - TEST_WINDOW:
        # A. OPTIMIZATION PHASE (Look Back)
        train_start = current_idx - TRAIN_WINDOW
        if train_start < 0: train_start = 0
        
        best_param = 48 # Default
        best_metric = -999
        
        for p_test in WINDOWS_TO_TEST:
            # Quick Simulation on Training Data
            # Note: For speed, we use a simplified metric (Total Return on Training)
            eq_train, _, _ = run_simulation_segment(prices, all_scores, p_test, train_start, current_idx, 100000, {}, 100000)
            if len(eq_train) > 0:
                ret = eq_train[-1] / eq_train[0]
                if ret > best_metric:
                    best_metric = ret
                    best_param = p_test
        
        param_history.append((prices.index[current_idx], best_param))
        
        # B. EXECUTION PHASE (Look Forward)
        forward_end = current_idx + TEST_WINDOW
        eq_forward, holdings, cash = run_simulation_segment(prices, all_scores, best_param, current_idx, forward_end, cash, holdings, cash)
        
        total_equity.extend(eq_forward)
        total_dates.extend(prices.index[current_idx:forward_end])
        
        print(f"  -> Q-Period ending {prices.index[forward_end].date()}: Selected Smoothing={best_param}d")
        
        current_idx = forward_end

    return pd.Series(total_equity, index=total_dates), param_history

if __name__ == "__main__":
    # Reuse data from master universe
    with open(os.path.join(ROOT, "master_universe.txt"), 'r') as f:
        tickers = [line.strip() for line in f if line.strip()]
    if BENCHMARK not in tickers: tickers.append(BENCHMARK)
    
    start_dt = datetime.strptime(START_DATE, "%Y-%m-%d") - timedelta(days=500)
    data = yf.download(tickers, start=start_dt.strftime("%Y-%m-%d"), end=END_DATE, interval="1d", auto_adjust=True, progress=False)
    p = data['Close'].dropna(axis=1, how='all')
    
    eq_wfa, params = run_autonomous_wfa(p)
    
    # Final Metrics
    ret_total = (eq_wfa.iloc[-1] / eq_wfa.iloc[0]) - 1
    cagr = ((1 + ret_total) ** (252 / len(eq_wfa))) - 1
    
    print("\n" + "="*40)
    print(f"AUTONOMOUS WFA RESULTS")
    print("="*40)
    print(f"Final CAGR: {cagr*100:.2f}%")
    print(f"Total Return: {ret_total*100:.2f}%")
    print(f"Parameters selected: {[p[1] for p in params]}")
    print("="*40)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(eq_wfa, label='Autonomous WFA (Adaptive V5)', color='green')
    plt.title('Walk-Forward Optimization: Adaptive Smoothing')
    plt.yscale('log')
    plt.grid(True)
    plt.savefig(os.path.join(ROOT, "wfa_v5_results.png"))
    print("Chart saved to 'wfa_v5_results.png'")
