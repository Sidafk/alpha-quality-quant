import pandas as pd
import numpy as np
import yfinance as yf
import warnings
import os

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# =====================
# CONFIGURATION
# =====================
from universe import universe_file
INPUT_FILE = universe_file()
LOOKBACK_DAYS = 21
REGRESSION_BENCHMARK = "^NSEI"  # Nifty 50
MIN_HISTORY_BARS = 60

# =====================
# HELPER FUNCTIONS
# =====================
def get_stock_list():
    global INPUT_FILE
    INPUT_FILE = universe_file()  # re-check: the liquid list may have been made this session
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found.")
        return []
    
    with open(INPUT_FILE, 'r') as f:
        stocks = [line.strip() for line in f if line.strip()]
    
    if REGRESSION_BENCHMARK not in stocks:
        stocks.append(REGRESSION_BENCHMARK)
        
    return list(set(stocks))

def calculate_sortino_alpha_score(stock_ret, bench_ret):
    try:
        # 1. Linear Regression
        beta, alpha = np.polyfit(bench_ret, stock_ret, 1)
        
        # 2. Residuals
        expected_ret = alpha + beta * bench_ret
        residuals = stock_ret - expected_ret
        
        # 3. DOWNSIDE VOLATILITY (Sortino Logic)
        downside_residuals = residuals.copy()
        downside_residuals[downside_residuals > 0] = 0 
        
        downside_vol = np.std(downside_residuals)
        
        if downside_vol > 0:
            return alpha / downside_vol
        else:
            return alpha / 0.0001
    except:
        return -999

# =====================
# MAIN ENGINE
# =====================
def main():
    print("=== QUANT SCANNER V4 (Smoothed Robust Logic) ===")
    
    # 1. Load Universe
    tickers = get_stock_list()
    if not tickers: return
    
    print(f"Loaded {len(tickers)} symbols from {INPUT_FILE}...")
    
    # 2. Download Data
    print("Downloading Data (1 Year)...")
    df = pd.DataFrame()
    
    try:
        raw_df = yf.download(tickers, period="1y", interval="1d", auto_adjust=True, progress=True)
        
        if not raw_df.empty:
            if 'Close' in raw_df.columns:
                 df = raw_df['Close']
            elif isinstance(raw_df.columns, pd.MultiIndex) and 'Close' in raw_df.columns.levels[0]:
                 df = raw_df['Close']
            else:
                 df = raw_df
                 
    except Exception as e:
        print(f"Batch download error: {e}")
        return
        
    if df.empty or REGRESSION_BENCHMARK not in df.columns:
        print("CRITICAL: No data or Benchmark missing.")
        return

    # Basic Cleaning
    df = df.dropna(how='all')
    df = df.dropna(axis=1, how='all')
    
    # 3. Analyze
    print("\nCalculating Robust Smoothed Scores...")
    results = []
    
    last_date = df.index[-1]
    print(f"Analysis Date: {last_date.date()}")
    
    # EXACT V3 DATA SLICING
    history = df.tail(LOOKBACK_DAYS + 10) 
    returns = history.pct_change() 
    
    if REGRESSION_BENCHMARK not in returns.columns:
        print("Benchmark missing in returns.")
        return
        
    bench_series = returns[REGRESSION_BENCHMARK].dropna()
    
    # Check if benchmark has enough data (Matches V3 check)
    if len(bench_series) < LOOKBACK_DAYS:
         print(f"Benchmark has insufficient data: {len(bench_series)} days")
         # We'll allow it if it's close, but V3 had this strict check.
         # However, we need at least some data.

    for ticker in tickers:
        if ticker == REGRESSION_BENCHMARK: continue
        if ticker not in returns.columns: continue
            
        stock_ret = returns[ticker]
        
        # EXACT V3 ALIGNMENT
        aligned = pd.concat([stock_ret, bench_series], axis=1).dropna()
        
        # EXACT V3 THRESHOLD
        if len(aligned) < LOOKBACK_DAYS * 0.8:
            continue
            
        # === WINDOW A: TODAY (Full V3 Aligned Set) ===
        s_ret_A = aligned.iloc[:, 0]
        b_ret_A = aligned.iloc[:, 1]
        score_A = calculate_sortino_alpha_score(s_ret_A, b_ret_A)
        
        # === WINDOW B: YESTERDAY (Drop the last day) ===
        if len(aligned) > 5: # Sanity check to ensure we can drop 1
            aligned_B = aligned.iloc[:-1]
            s_ret_B = aligned_B.iloc[:, 0]
            b_ret_B = aligned_B.iloc[:, 1]
            score_B = calculate_sortino_alpha_score(s_ret_B, b_ret_B)
        else:
            score_B = score_A
            
        if score_A == -999: continue
        if score_B == -999: score_B = score_A # Fallback if only today is valid
            
        # === SMOOTHING ===
        final_score = (score_A + score_B) / 2.0
        
        # Recent return for context (V3 style)
        recent_perf = (1 + s_ret_A).prod() - 1
        
        results.append({
            "Symbol": ticker,
            "Alpha_Quality_Score": round(final_score, 4),
            "Raw_Score_Today": round(score_A, 4),
            "Raw_Score_Yest": round(score_B, 4),
            "21d_Return": round(recent_perf * 100, 2)
        })
        
    # 4. Rank and Save
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values(by="Alpha_Quality_Score", ascending=False)
        results_df.to_csv(os.path.join(ROOT, "scan_results_v4.csv"), index=False)
        
        print("\nTOP 10 PICKS (Smoothed + Robust):")
        print(results_df.head(10).to_string(index=False))
        print("\nFull results saved to 'scan_results_v4.csv'")
    else:
        print("No valid results found.")

if __name__ == "__main__":
    main()