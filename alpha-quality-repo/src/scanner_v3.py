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
    print("=== QUANT SCANNER V3 (Sortino Alpha) ===")
    
    # 1. Load Universe
    tickers = get_stock_list()
    if not tickers: return
    
    print(f"Loaded {len(tickers)} symbols from {INPUT_FILE}...")
    
    # 2. Download Data
    print("Downloading Data (1 Year)...")
    df = pd.DataFrame()
    
    try:
        # Download without group_by for easier MultiIndex handling
        raw_df = yf.download(tickers, period="1y", interval="1d", auto_adjust=True, progress=True)
        
        if not raw_df.empty:
            # Robust Column Parsing
            if 'Close' in raw_df.columns:
                 df = raw_df['Close']
            elif isinstance(raw_df.columns, pd.MultiIndex) and 'Close' in raw_df.columns.levels[0]:
                 df = raw_df['Close']
            else:
                 # Fallback: maybe it's already Close data?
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
    print("\nCalculating Sortino Alpha Scores...")
    results = []
    
    last_date = df.index[-1]
    print(f"Analysis Date: {last_date.date()}")
    print(f"Total Rows: {len(df)}")
    print(f"Index Tail: {df.index[-5:]}")
    
    # Grab extra buffer to ensure we have enough valid days
    history = df.tail(LOOKBACK_DAYS + 10) 
    # Don't dropna() globally, it kills valid days if 1 stock is missing
    returns = history.pct_change() 
    
    # We still need the benchmark to be valid
    if REGRESSION_BENCHMARK not in returns.columns:
        print("Benchmark missing in returns.")
        return
        
    bench_series = returns[REGRESSION_BENCHMARK].dropna()
    # We need at least 21 days of benchmark data
    if len(bench_series) < LOOKBACK_DAYS:
         print(f"Benchmark has insufficient data: {len(bench_series)} days")
         return

    for ticker in tickers:
        if ticker == REGRESSION_BENCHMARK: continue
        if ticker not in returns.columns: continue
            
        stock_ret = returns[ticker]
        
        # Align Stock and Benchmark (Drop days where EITHER is missing)
        aligned = pd.concat([stock_ret, bench_series], axis=1).dropna()
        
        if len(aligned) < LOOKBACK_DAYS * 0.8: # Allow slight missing data
            continue
            
        s_ret = aligned.iloc[:, 0]
        b_ret = aligned.iloc[:, 1]
            
        score = calculate_sortino_alpha_score(s_ret, b_ret)
        
        # Recent return for context
        recent_perf = (1 + s_ret).prod() - 1
        
        results.append({
            "Symbol": ticker,
            "Alpha_Quality_Score": round(score, 4),
            "21d_Return": round(recent_perf * 100, 2)
        })
        
    # 4. Rank and Save
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values(by="Alpha_Quality_Score", ascending=False)
        results_df.to_csv(os.path.join(ROOT, "scan_results_v3.csv"), index=False)
        
        print("\nTOP 10 PICKS (Sortino Logic):")
        print(results_df.head(10).to_string(index=False))
        print("\nFull results saved to 'scan_results_v3.csv'")
    else:
        print("No valid results found.")

if __name__ == "__main__":
    main()