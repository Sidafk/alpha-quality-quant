import pandas as pd
import numpy as np
import yfinance as yf
import warnings
import os
from datetime import datetime

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

# =====================
# CONFIGURATION
# =====================
from universe import universe_file
INPUT_FILE = universe_file()
PORTFOLIO_FILE = os.path.join(ROOT, "portfolio.json") # Optional: For tracking current holdings
BENCHMARK = "^NSEI"
LOOKBACK_DAYS = 21
SMOOTHING_WINDOW = 48    # The V5 "Sweet Spot"
MOMENTUM_GATE_PCT = -0.05 # Reject if 10-day return is worse than -5%
TOP_N = 2                 # The Winner (Aggressive)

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
        stocks = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    if BENCHMARK not in stocks: stocks.append(BENCHMARK)
    return list(set(stocks))

def calculate_sortino_alpha_score(stock_ret, bench_ret):
    try:
        if len(stock_ret) < 10: return -999
        beta, alpha = np.polyfit(bench_ret, stock_ret, 1)
        expected = alpha + beta * bench_ret
        residuals = stock_ret - expected
        downside = residuals.copy()
        downside[downside > 0] = 0 
        down_vol = np.std(downside)
        if down_vol > 0: return alpha / down_vol
        else: return alpha / 0.0001
    except:
        return -999

# =====================
# MAIN ENGINE
# =====================
def main():
    print("="*60)
    print(f"   ALPHA QUALITY V8: THE GOLD STANDARD   ")
    print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # 1. Load Data
    tickers = get_stock_list()
    print(f"Scanning {len(tickers)} stocks...")
    
    try:
        # Need Lookback + Smoothing + Buffer
        # 21 + 48 + 20 = ~90 trading days. Fetching 1y is safe.
        df = yf.download(tickers, period="1y", interval="1d", auto_adjust=True, progress=True)
        
        if 'Close' in df.columns: prices = df['Close']
        else: prices = df
        
        prices = prices.dropna(axis=1, how='all')
    except Exception as e:
        print(f"Error: {e}")
        return

    if BENCHMARK not in prices.columns:
        print("Error: Benchmark data missing.")
        return

    # 2. Calculate Metrics
    print("\nProcessing Algorithms...")
    results = []
    
    returns = prices.pct_change()
    bench_ret = returns[BENCHMARK].dropna()
    
    # Pre-calculate data needed for loop
    # Slice last part to speed up
    analysis_slice = returns.tail(LOOKBACK_DAYS + SMOOTHING_WINDOW + 10)
    bench_slice = bench_ret.loc[analysis_slice.index]
    
    for ticker in tickers:
        if ticker == BENCHMARK: continue
        if ticker not in prices.columns: continue
            
        # A. Alpha Score (Smoothed)
        # We need to construct the 48-day history of scores
        # This can be slow if not vectorized, but for 100 stocks it's fine.
        
        # Get aligned data
        s_ret = analysis_slice[ticker]
        b_ret = bench_slice
        
        aligned = pd.concat([s_ret, b_ret], axis=1).dropna()
        if len(aligned) < LOOKBACK_DAYS + SMOOTHING_WINDOW: continue
        
        past_scores = []
        for lag in range(SMOOTHING_WINDOW):
            # Window: - (21+lag) to -lag
            start = -(LOOKBACK_DAYS + lag)
            end = -lag if lag > 0 else None
            
            sub = aligned.iloc[start:end]
            if len(sub) < LOOKBACK_DAYS: continue
            
            score = calculate_sortino_alpha_score(sub.iloc[:,0], sub.iloc[:,1])
            if score != -999: past_scores.append(score)
            
        if not past_scores: continue
        final_score = np.mean(past_scores)
        
        # B. Momentum Gate (Safety Check)
        # Price today vs Price 10 days ago
        try:
            p_now = prices[ticker].iloc[-1]
            p_10d = prices[ticker].iloc[-11]
            mom_10d = (p_now / p_10d) - 1
        except:
            mom_10d = 0.0
            
        gate_pass = mom_10d > MOMENTUM_GATE_PCT
        
        results.append({
            "Symbol": ticker,
            "Alpha_Score": round(final_score, 4),
            "Mom_10d": round(mom_10d * 100, 2),
            "Gate_Pass": "PASS" if gate_pass else "FAIL",
            "Price": round(prices[ticker].iloc[-1], 2)
        })
        
    # 3. Output
    res_df = pd.DataFrame(results)
    if res_df.empty:
        print("No results.")
        return
        
    res_df = res_df.sort_values(by="Alpha_Score", ascending=False)
    
    # Save CSV
    res_df.to_csv(os.path.join(ROOT, "scan_results_v8.csv"), index=False)
    
    print("\n" + "-"*60)
    print(f"TOP {TOP_N} CANDIDATES (Aggressive)")
    print("-" * 60)
    
    # Filter for Gate Pass
    valid_candidates = res_df[res_df['Gate_Pass'] == "PASS"]
    top_picks = valid_candidates.head(TOP_N)
    
    print(f"{ 'SYMBOL':<15} { 'SCORE':<10} { '10D MOM%':<10} { 'PRICE':<10}")
    print("-" * 60)
    for _, row in top_picks.iterrows():
        print(f"{row['Symbol']:<15} {row['Alpha_Score']:<10} {row['Mom_10d']:<10} {row['Price']:<10}")
        
    print("-" * 60)
    
    # REJECTED ELITES (High Score but Crashed)
    rejected = res_df[(res_df['Gate_Pass'] == "FAIL") & (res_df['Alpha_Score'] > top_picks['Alpha_Score'].min())]
    if not rejected.empty:
        print("\n[!] WARNING: HIGH ALPHA STOCKS REJECTED (FALLING KNIVES):")
        for _, row in rejected.iterrows():
            print(f"    {row['Symbol']} (Score: {row['Alpha_Score']}, Mom: {row['Mom_10d']} %)")
            
    print("\nEXECUTION PROTOCOL:")
    print("1. MARKET ORDERS: Place MOC (Market on Close) or 3:20 PM orders.")
    print("2. SETTLEMENT: If selling today, funds available T+1 (Tomorrow).")
    print("3. REALITY: Expect 40% CAGR, not 60%. Friction is real.")
    print("="*60)

if __name__ == "__main__":
    main()
