"""LEGACY - kept for history. These rules differ from the V8 scanner
(see research/README.md); use research/backtest_v8.py for V8 results.
"""
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os
import warnings

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# =====================
# CONFIGURATION
# =====================
INPUT_FILE = os.path.join(ROOT, "master_universe.txt")
BENCHMARK = "^NSEI"
LOOKBACK_DAYS = 21
SMOOTHING_WINDOW = 48
START_DATE = "2010-01-01"
END_DATE = "2025-01-01"

# FEES (Aggressive Reality)
# Buy: ~0.1% (STT + Exchange + Stamp)
# Sell (Loss): ~0.1% (STT + Exchange)
# Sell (Profit): ~0.4% (0.2% Brokerage + 18% GST on that + STT + Exchange)
FEE_BUY = 0.001
FEE_SELL_LOSS = 0.001
FEE_SELL_PROFIT = 0.004

# =====================
# DATA & CALCS
# =====================
def get_stock_list():
    if not os.path.exists(INPUT_FILE): return []
    with open(INPUT_FILE, 'r') as f:
        stocks = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    if BENCHMARK not in stocks: stocks.append(BENCHMARK)
    return list(set(stocks))

def calculate_daily_alpha_scores(price_df, benchmark_series):
    """Calculates Raw Alpha Scores"""
    scores_dict = {}
    returns_df = price_df.pct_change()
    bench_ret = benchmark_series.pct_change()
    
    print("Calculating Alpha Scores...")
    for stock in price_df.columns:
        if stock == BENCHMARK: continue
        
        df_combined = pd.concat([returns_df[stock], bench_ret], axis=1).dropna()
        if len(df_combined) < LOOKBACK_DAYS * 2: continue
            
        s_vals = df_combined.iloc[:, 0].values
        b_vals = df_combined.iloc[:, 1].values
        dates = df_combined.index
        
        stock_scores = []
        stock_dates = []
        
        for i in range(LOOKBACK_DAYS, len(df_combined)):
            window_s = s_vals[i-LOOKBACK_DAYS:i]
            window_b = b_vals[i-LOOKBACK_DAYS:i]
            
            try:
                beta, alpha = np.polyfit(window_b, window_s, 1)
                expected = alpha + beta * window_b
                residuals = window_s - expected
                res_copy = residuals.copy()
                res_copy[res_copy > 0] = 0
                down_vol = np.std(res_copy)
                
                score = alpha / down_vol if down_vol > 0 else alpha / 0.0001
                stock_scores.append(score)
                stock_dates.append(dates[i])
            except:
                stock_scores.append(np.nan)
                stock_dates.append(dates[i])
        
        scores_dict[stock] = pd.Series(stock_scores, index=stock_dates, name=stock)

    return pd.DataFrame(scores_dict)

def run_reality_simulation(raw_scores, prices, mode="ideal"):
    """
    Modes:
    - ideal: Instant switching, 0% fees
    - real: T+1 settlement delay, Asymmetric Fees
    """
    period_scores = raw_scores.loc[START_DATE:END_DATE]
    period_prices = prices.loc[START_DATE:END_DATE]
    
    # Smooth Scores
    smoothed = period_scores.rolling(window=SMOOTHING_WINDOW, min_periods=SMOOTHING_WINDOW).mean()
    
    dates = smoothed.index
    start_idx = 0
    for i in range(len(dates)):
        if not pd.isna(smoothed.iloc[i].max()):
            start_idx = i
            break
            
    valid_dates = dates[start_idx:]
    
    capital = 100000.0
    equity_curve = [capital]
    date_curve = [valid_dates[0]]
    
    current_holdings = [] # List of tickers
    pending_cash = 0.0    # Cash from selling (available T+1)
    
    # Track Entry Prices for Profit Calc
    entry_prices = {}
    
    for i in range(1, len(valid_dates)):
        curr_date = valid_dates[i]
        prev_date = valid_dates[i-1]
        
        # 1. Update Portfolio Value (Mark-to-Market)
        daily_ret = 0.0
        
        # Calculate holdings value
        holdings_value = 0.0
        if current_holdings:
            try:
                # Value = Capital allocated to holdings * (today_price / prev_entry_price) ??
                # Simpler: Capital tracks total equity.
                # If invested: Capital moves with stock.
                p_now = period_prices.loc[curr_date, current_holdings]
                p_prev = period_prices.loc[prev_date, current_holdings]
                rets = (p_now / p_prev) - 1
                avg_ret = rets.mean()
                if np.isnan(avg_ret): avg_ret = 0.0
                
                # Apply return only to Invested Capital (if T+1, some might be cash)
                # For simplicity in "ideal", 100% invested.
                # In "real", we might be 0% invested for a day.
                
                if mode == "ideal":
                    capital *= (1 + avg_ret)
                else:
                    # In Real mode, if we have holdings, they grow/shrink.
                    # Cash component stays flat.
                    invested_amt = capital - pending_cash # Crude approximation
                    gain = invested_amt * avg_ret
                    capital += gain
            except:
                pass
            
        # 2. Check for Signals
        try:
            day_scores = smoothed.loc[curr_date].dropna()
            if not day_scores.empty:
                vals = day_scores.values
                if len(vals) >= 2:
                    top_indices = np.argsort(vals)[-2:]
                    target_holdings = day_scores.index[top_indices].tolist()
                else:
                    target_holdings = day_scores.index.tolist()
            else:
                target_holdings = []
        except:
            target_holdings = []
            
        # 3. Execute Trades
        if set(target_holdings) != set(current_holdings):
            
            # SELL LOGIC
            stocks_to_sell = [s for s in current_holdings if s not in target_holdings]
            
            if stocks_to_sell:
                # We are selling.
                
                # Apply Fees
                if mode == "real":
                    for stock in stocks_to_sell:
                        # Calculate Trade Return
                        try:
                            exit_p = period_prices.loc[curr_date, stock]
                            ent_p = entry_prices.get(stock, exit_p)
                            trade_ret = (exit_p / ent_p) - 1
                            
                            # Fee Logic
                            if trade_ret > 0:
                                fee = FEE_SELL_PROFIT
                            else:
                                fee = FEE_SELL_LOSS
                                
                            # Deduct Fee from Capital (approx proportional)
                            # Assuming 50% alloc per stock
                            capital -= (capital * 0.5 * fee)
                        except:
                            pass
                
                # T+1 Logic
                if mode == "real":
                    # We sold today. Cash is NOT available for buying today.
                    # We go to 100% Cash (or 50% if swapping 1).
                    # effectively, we miss the "Buy" for today.
                    # We just empty holdings and wait for next loop to buy.
                    current_holdings = [s for s in current_holdings if s not in stocks_to_sell]
                    # The "Buy" will happen tomorrow because target_holdings will persist
                    # actually, loop continues. next day, target might change.
                    # Simple T+1 model: Force 1 day out of market.
                    target_holdings = current_holdings # Don't buy new stuff today
            
            # BUY LOGIC
            stocks_to_buy = [s for s in target_holdings if s not in current_holdings]
            
            if stocks_to_buy:
                # Apply Buy Fees
                if mode == "real":
                    for stock in stocks_to_buy:
                        capital -= (capital * 0.5 * FEE_BUY)
                    
                # Update Holdings
                current_holdings = target_holdings
                
                # Record Entry Prices
                for stock in current_holdings:
                    if stock not in entry_prices:
                        try:
                            entry_prices[stock] = period_prices.loc[curr_date, stock]
                        except:
                            pass
        
        # In Real Mode, if we sold everything, next loop start implies T+1 passed.
        # So we don't need explicit 'pending_cash' variable if we just skipped the buy logic above.
        # But 'target_holdings = current_holdings' above effectively skipped the buy.
        
        equity_curve.append(capital)
        date_curve.append(curr_date)
                
    equity_df = pd.DataFrame({'Equity': equity_curve}, index=date_curve)
    
    n_years = (date_curve[-1] - date_curve[0]).days / 365.25
    total_ret = (capital / 100000.0) - 1
    cagr = (1 + total_ret) ** (1 / n_years) - 1
    
    return cagr * 100, total_ret * 100, equity_df

# =====================
# MAIN
# =====================
def main():
    print("=== V5 REALITY CHECK: FEES & SETTLEMENT (2010-2025) ===")
    print(f"Buy Fee: {FEE_BUY*100}% | Sell Profit Fee: {FEE_SELL_PROFIT*100}%")
    print("Settlement: T+1 (Real) vs Instant (Ideal)")
    
    tickers = get_stock_list()
    data = yf.download(tickers, start="2009-01-01", end="2025-01-01", interval="1d", auto_adjust=True, progress=False)
    if 'Close' in data.columns: prices = data['Close']
    else: prices = data
    prices = prices.dropna(axis=1, how='all').ffill()
    
    raw_scores = calculate_daily_alpha_scores(prices, prices[BENCHMARK])
    
    print("\nRunning Simulation...")
    
    # 1. Ideal
    print("  -> Simulating V5 Ideal (No Friction)...")
    cagr_ideal, ret_ideal, eq_ideal = run_reality_simulation(raw_scores, prices, mode="ideal")
    
    # 2. Real
    print("  -> Simulating V5 Real (High Friction)...")
    cagr_real, ret_real, eq_real = run_reality_simulation(raw_scores, prices, mode="real")
    
    print("\n" + "="*60)
    print(f"{ 'METRIC':<20} | { 'V5 IDEAL':<15} | { 'V5 REALITY':<15}")
    print("="*60)
    print(f"{ 'CAGR':<20} | {cagr_ideal:<14.1f}% | {cagr_real:<14.1f}%")
    print(f"{ 'Total Return':<20} | {ret_ideal:<14.0f}% | {ret_real:<14.0f}%")
    print("="*60)
    
    loss_pct = (cagr_ideal - cagr_real)
    print(f"\nREALITY IMPACT: Friction cost you {loss_pct:.1f}% in annual CAGR.")
    
    if cagr_real > 25.0:
        print("[PASS] Strategy is ROBUST. Even with massive fees/delays, it prints money.")
    else:
        print("[FAIL] Strategy is FRAGILE. Fees/Settlement killed the edge.")

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(eq_ideal, label='V5 Ideal')
    plt.plot(eq_real, label='V5 Real (T+1 & Fees)')
    plt.title('The Reality Gap: Friction vs Frictionless')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(ROOT, "v5_reality_check.png"))
    print("Chart saved to 'v5_reality_check.png'")

if __name__ == "__main__":
    main()
