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
# Strategy parameters live in alpha_score.py, shared with the backtests.
from alpha_score import (BENCHMARK, LOOKBACK_DAYS, SMOOTHING_WINDOW, MOMENTUM_GATE_PCT,
                         TOP_N, window_score, smoothed_scores, momentum)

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
    """Kept for compatibility; -999 if the score cannot be computed."""
    score = window_score(stock_ret, bench_ret)
    return -999 if np.isnan(score) else score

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
    final_scores = smoothed_scores(returns).iloc[-1]
    mom = momentum(prices).iloc[-1]

    # Skip stocks with too few recent aligned days (e.g. suspended)
    recent = returns.tail(LOOKBACK_DAYS + SMOOTHING_WINDOW + 10)
    aligned_days = recent.notna().mul(recent[BENCHMARK].notna(), axis=0).sum()

    for ticker in tickers:
        if ticker == BENCHMARK or ticker not in prices.columns:
            continue
        if aligned_days.get(ticker, 0) < LOOKBACK_DAYS + SMOOTHING_WINDOW:
            continue
        final_score = final_scores.get(ticker, np.nan)
        if pd.isna(final_score):
            continue

        # Momentum gate: 10-day price return must beat MOMENTUM_GATE_PCT
        mom_10d = mom.get(ticker, np.nan)
        gate_pass = bool(mom_10d > MOMENTUM_GATE_PCT)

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
    print("3. REALITY: Backtests show no edge over the midcap index after costs;")
    print("   see README section 2 before trading real money.")
    print("="*60)

if __name__ == "__main__":
    main()
