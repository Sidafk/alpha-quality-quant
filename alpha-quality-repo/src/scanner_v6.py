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
    print("=== QUANT SCANNER V6 (Ensemble 12/24/48) ===")
    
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
    print("\nCalculating Ensemble Scores (12+24+48)...")
    results = []
    
    last_date = df.index[-1]
    print(f"Analysis Date: {last_date.date()}")
    
    # Grab extra buffer to ensure we have enough valid days for 48-day smoothing
    # We need Lookback (21) + Lag (48) + Safety
    history = df.tail(LOOKBACK_DAYS + 60)
    returns = history.pct_change() 
    
    if REGRESSION_BENCHMARK not in returns.columns:
        print("Benchmark missing in returns.")
        return
        
    bench_series = returns[REGRESSION_BENCHMARK].dropna()
    
    # Check if benchmark has enough data (Matches V3 check)
    if len(bench_series) < LOOKBACK_DAYS:
         print(f"Benchmark has insufficient data: {len(bench_series)} days")

    for ticker in tickers:
        if ticker == REGRESSION_BENCHMARK: continue
        if ticker not in returns.columns: continue
            
        stock_ret = returns[ticker]
        
        # Align Stock and Benchmark (Drop days where EITHER is missing)
        aligned = pd.concat([stock_ret, bench_series], axis=1).dropna()
        
        # Check Length for 48-day lag
        if len(aligned) < LOOKBACK_DAYS + 48:
            continue
            
        # === 48-DAY SMOOTHING LOOP ===
        past_scores = []
        
        # Calculate score for Today (lag=0) ... up to 47 days ago
        for lag in range(48):
            # Define window: from -(21 + lag) to -lag
            start_idx = -(LOOKBACK_DAYS + lag)
            end_idx = -lag if lag > 0 else None
            
            subset = aligned.iloc[start_idx:end_idx]
            
            # Sanity check window size
            if len(subset) < LOOKBACK_DAYS * 0.8:
                continue
                
            s_ret_sub = subset.iloc[:, 0]
            b_ret_sub = subset.iloc[:, 1]
            
            score = calculate_sortino_alpha_score(s_ret_sub, b_ret_sub)
            if score != -999:
                past_scores.append(score)
        
        if not past_scores:
            continue
            
        # === ENSEMBLE ===
        # past_scores[0] is Today, past_scores[11] is 12 days ago, etc. 
        
        # 12-Day Score
        s12_count = min(12, len(past_scores))
        score_12 = np.mean(past_scores[:s12_count])
        
        # 24-Day Score
        s24_count = min(24, len(past_scores))
        score_24 = np.mean(past_scores[:s24_count])
        
        # 48-Day Score
        s48_count = len(past_scores) # Should be ~48
        score_48 = np.mean(past_scores[:s48_count])
        
        final_score = (score_12 + score_24 + score_48) / 3.0
        
        # Recent return for context (Last 21 days raw)
        recent_perf = (1 + aligned.iloc[-LOOKBACK_DAYS:, 0]).prod() - 1
        
        results.append({
            "Symbol": ticker,
            "Alpha_Quality_Score": round(final_score, 4),
            "Scores_Count": len(past_scores),
            "Score_12": round(score_12, 4),
            "Score_24": round(score_24, 4),
            "Score_48": round(score_48, 4),
            "21d_Return": round(recent_perf * 100, 2)
        })
        
    # 4. Rank and Save
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values(by="Alpha_Quality_Score", ascending=False)
        results_df.to_csv(os.path.join(ROOT, "scan_results_v6.csv"), index=False)
        
        print("\nTOP 10 PICKS (Ensemble 12/24/48):")
        print(results_df.head(10).to_string(index=False))
        print("\nFull results saved to 'scan_results_v6.csv'")
    else:
        print("No valid results found.")

if __name__ == "__main__":
    main()
