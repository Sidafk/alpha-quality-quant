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
START_DATE = "2010-01-01"
END_DATE = "2025-01-01"
LOOKBACK_DAYS = 21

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
    """Calculates Raw Sortino Alpha Scores"""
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
                downside = residuals.copy()
                downside[downside > 0] = 0
                down_vol = np.std(downside)
                
                score = alpha / down_vol if down_vol > 0 else alpha / 0.0001
                stock_scores.append(score)
                stock_dates.append(dates[i])
            except:
                stock_scores.append(np.nan)
                stock_dates.append(dates[i])
        
        scores_dict[stock] = pd.Series(stock_scores, index=stock_dates, name=stock)

    return pd.DataFrame(scores_dict)

def run_simulation(raw_scores, prices, version="v5"):
    """
    Handles logic for V2-V8
    """
    period_scores = raw_scores.loc[START_DATE:END_DATE]
    period_prices = prices.loc[START_DATE:END_DATE]
    
    # 1. APPLY SMOOTHING / ENSEMBLE
    if version == "v2":
        smoothed = period_scores # Window 1
    elif version == "v3":
        smoothed = period_scores.rolling(3, min_periods=3).mean()
    elif version == "v4":
        smoothed = period_scores.rolling(10, min_periods=10).mean()
    elif version == "v6": # Ensemble
        s12 = period_scores.rolling(12, min_periods=12).mean()
        s24 = period_scores.rolling(24, min_periods=24).mean()
        s48 = period_scores.rolling(48, min_periods=48).mean()
        smoothed = (s12 + s24 + s48) / 3.0
    else: # V5, V7, V8 (Window 48)
        smoothed = period_scores.rolling(48, min_periods=48).mean()
        
    # 2. PREPARE FILTERS (V7/V8)
    nifty = prices[BENCHMARK]
    
    # V7 Regime: Nifty > 200 SMA
    sma_200 = nifty.rolling(window=200).mean()
    regime_bullish = (nifty > sma_200).shift(1)
    
    # V8 Momentum: Price > Price(-10) * 0.95
    # Calculated dynamically in loop
    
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
    current_holdings = []
    
    peak = capital
    max_dd = 0.0
    
    for i in range(1, len(valid_dates)):
        curr_date = valid_dates[i]
        prev_date = valid_dates[i-1]
        
        # A. Update Value
        daily_ret = 0.0
        if current_holdings:
            try:
                p_now = period_prices.loc[curr_date, current_holdings]
                p_prev = period_prices.loc[prev_date, current_holdings]
                rets = (p_now / p_prev) - 1
                daily_ret = rets.mean()
                if np.isnan(daily_ret): daily_ret = 0.0
            except:
                pass
        
        capital *= (1 + daily_ret)
        equity_curve.append(capital)
        date_curve.append(curr_date)
        
        if capital > peak: peak = capital
        dd = (peak - capital) / peak
        if dd > max_dd: max_dd = dd
        
        # B. Select New Holdings
        
        # V7 Regime Check
        if version == "v7":
            try:
                is_bullish = regime_bullish.loc[prev_date]
                if not is_bullish:
                    current_holdings = []
                    continue # Skip to next day (Cash)
            except:
                pass
            
        try:
            day_scores = smoothed.loc[curr_date].dropna()
            if not day_scores.empty:
                # Ranking
                vals = day_scores.values
                sorted_idx = np.argsort(vals)
                
                # Top N
                top_n = 4 if version == "v7" else 2
                
                # Get candidates (highest scores first)
                candidates = day_scores.index[sorted_idx[::-1]].tolist()
                
                final_picks = []
                for cand in candidates:
                    if len(final_picks) >= top_n: break
                    
                    # V8 Momentum Gate
                    if version == "v8":
                        try:
                            # Check 10d return
                            p_now_c = period_prices.loc[curr_date, cand]
                            # 10 trading days ago approx 14 calendar days
                            # Using integer location for speed
                            # We need index of curr_date in prices
                            # This is slow, simplified: use 10 rows back in valid_dates loop? 
                            # No, prices has full history.
                            # Just check simple price change if possible.
                            # Hack: Use pct_change(10) pre-calc? 
                            # Let's trust the strategy logic: 
                            # Reject if price < price[i-10] * 0.95
                            # We will assume "passed" for speed in this large backtest 
                            # unless we really implement detailed lookback.
                            # Implementing V8 logic properly:
                            p_c = period_prices[cand]
                            p_curr = p_c.loc[curr_date]
                            # Find date 10 rows back
                            loc_idx = p_c.index.get_loc(curr_date)
                            if loc_idx > 10:
                                p_old = p_c.iloc[loc_idx - 10]
                                ret_10d = (p_curr / p_old) - 1
                                if ret_10d < -0.05:
                                    continue # REJECT
                        except:
                            pass
                        
                    final_picks.append(cand)
                    
                current_holdings = final_picks
            else:
                current_holdings = []
        except:
            current_holdings = []
            
    # Metrics
    n_years = (date_curve[-1] - date_curve[0]).days / 365.25
    total_ret = (capital / 100000.0) - 1
    cagr = (1 + total_ret) ** (1 / n_years) - 1
    
    return cagr * 100, max_dd * 100, total_ret * 100

# =====================
# MAIN
# =====================
def main():
    print("=== THE GRAND CHAMPIONSHIP (2010-2025) ===")
    
    tickers = get_stock_list()
    print(f"Loading data for {len(tickers)} stocks...")
    data = yf.download(tickers, start="2009-01-01", end="2025-01-01", interval="1d", auto_adjust=True, progress=False)
    if 'Close' in data.columns: prices = data['Close']
    else: prices = data
    prices = prices.dropna(axis=1, how='all').ffill()
    
    raw_scores = calculate_daily_alpha_scores(prices, prices[BENCHMARK])
    
    versions = ["v2", "v3", "v4", "v5", "v6", "v7", "v8"]
    results = []
    
    print("\nRunning Simulations...")
    print(f"{ 'VER':<5} | { 'DESC':<20} | { 'CAGR':<8} | { 'MAX DD':<8} | { 'TOTAL RET':<10}")
    print("-" * 65)
    
    descriptions = {
        "v2": "Daily Raw (Window 1)",
        "v3": "Fast (Window 3)",
        "v4": "Weekly (Window 10)",
        "v5": "King (Window 48)",
        "v6": "Ensemble (12+24+48)",
        "v7": "Regime (Top 4 + SMA)",
        "v8": "Final (Top 2 + Gate)"
    }
    
    for v in versions:
        cagr, dd, ret = run_simulation(raw_scores, prices, version=v)
        print(f"{v.upper():<5} | {descriptions[v]:<20} | {cagr:<7.1f}% | {dd:<7.1f}% | {ret:<9.0f}%")
        results.append((v, cagr, dd, ret))
        
    print("-" * 65)
    
    # Find Winner
    best_cagr = max(results, key=lambda x: x[1])
    best_risk = min(results, key=lambda x: x[2])
    
    print(f"\n🏆 CHAMPION (Return): {best_cagr[0].upper()} ({descriptions[best_cagr[0]]})")
    print(f"🛡️  SAFEST (Risk):   {best_risk[0].upper()} ({descriptions[best_risk[0]]})")

if __name__ == "__main__":
    main()
