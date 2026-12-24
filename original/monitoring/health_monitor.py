import pandas as pd
import numpy as np
import yfinance as yf
import json
import os
import sys
import warnings
from datetime import datetime, timedelta

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from manager import select_targets  # same gate-aware selection the manager trades on

warnings.filterwarnings('ignore')

# ==========================================
# CONFIGURATION
# ==========================================
PORTFOLIO_FILE = os.path.join(ROOT, "portfolio.json")
SCAN_RESULTS = os.path.join(ROOT, "scan_results_v8.csv")
BENCHMARK = "^NSEI"
V8_TARGET_HOLDINGS = 2
HEALTH_THRESHOLD_SHARPE = 0.5  # Below this, Alpha is decaying
MAX_CONCENTRATION_PCT = 0.6    # 60% max per stock

def get_live_data(tickers):
    try:
        data = yf.download(tickers + [BENCHMARK], period="60d", interval="1d", progress=False)['Close']
        return data.ffill()
    except:
        return None

def calculate_rolling_metrics(prices, weights):
    """60-day annualised Sharpe of the held portfolio vs the benchmark.

    weights: {symbol: fraction of invested value}. Only those columns enter
    the portfolio return; the benchmark is scored separately. This replays
    today's holdings over the window (there is no daily equity log yet), so
    it measures what you hold, not your realised track record.
    Returns (None, bench_sharpe) when nothing is held.
    """
    returns = prices.pct_change().dropna(how="all")
    rf_daily = 0.07 / 252  # 7% risk-free rate approx

    def sharpe_of(r):
        r = r.dropna() - rf_daily
        if len(r) < 2 or r.std() == 0:
            return None
        return round((r.mean() / r.std()) * np.sqrt(252), 2)

    b_sharpe = sharpe_of(returns[BENCHMARK]) if BENCHMARK in returns else None
    held = {s: w for s, w in weights.items() if s in returns.columns and s != BENCHMARK}
    if not held:
        return None, b_sharpe
    total = sum(held.values())
    strat_ret = sum(returns[s].fillna(0) * (w / total) for s, w in held.items())
    return sharpe_of(strat_ret), b_sharpe

def main():
    print("="*60)
    print(f"   ALPHA QUALITY V8: STRATEGY HEALTH MONITOR   ")
    print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # 1. Load Live Portfolio
    if not os.path.exists(PORTFOLIO_FILE):
        print("[!] No portfolio.json found. Please run manager.py first.")
        return
        
    with open(PORTFOLIO_FILE, 'r') as f:
        pfs = json.load(f)
    
    # Monitor the V8 account; older portfolio files without one fall back to v5.
    if "v8_final" in pfs:
        strat_key = "v8_final"
    else:
        strat_key = "v5_robust" if "v5_robust" in pfs else list(pfs.keys())[0]
        print(f"[!] No v8_final account yet (run Manage Portfolio once); monitoring {strat_key}.")
    live_holdings = pfs[strat_key].get("holdings", {})
    cash = pfs[strat_key].get("cash", 0)
    
    # 2. Load Theoretical Targets (From latest Scan)
    if not os.path.exists(SCAN_RESULTS):
        print("[!] No scan_results_v8.csv found. Run scanner_v8_final.py first.")
        theoretical_picks = []
    else:
        scan_df = pd.read_csv(SCAN_RESULTS)
        theoretical_picks = select_targets(scan_df, V8_TARGET_HOLDINGS)

    # 3. Analyze Drift
    current_symbols = list(live_holdings.keys())
    drift_stocks = [s for s in current_symbols if s not in theoretical_picks]
    missing_stocks = [s for s in theoretical_picks if s not in current_symbols]

    # 4. Market Data & Performance Decay
    all_tickers = list(set(current_symbols + theoretical_picks))
    prices = get_live_data(all_tickers)
    
    # 5. Position values (also the weights for the Sharpe calc)
    total_val = cash
    stock_values = {}
    for s, data in live_holdings.items():
        ltp = prices[s].iloc[-1] if prices is not None and s in prices else data['price']
        val = data['qty'] * ltp
        stock_values[s] = val
        total_val += val

    sharpe, b_sharpe = (None, None)
    if prices is not None:
        sharpe, b_sharpe = calculate_rolling_metrics(prices, stock_values)

    alerts = []
    if total_val > 0:
        for s, val in stock_values.items():
            pct = val / total_val
            if pct > MAX_CONCENTRATION_PCT:
                alerts.append(f"CONCENTRATION RISK: {s} is {pct*100:.1f}% of portfolio!")

    if sharpe is not None and sharpe < HEALTH_THRESHOLD_SHARPE:
        alerts.append(f"ALPHA DECAY: Rolling Sharpe ({sharpe}) is below threshold ({HEALTH_THRESHOLD_SHARPE})")
    
    if drift_stocks:
        alerts.append(f"DRIFT: Holding {len(drift_stocks)} stocks not in Top 2 list.")

    # 6. Final Health Score
    health_score = 100
    health_score -= len(drift_stocks) * 15
    health_score -= len(missing_stocks) * 10
    if sharpe is not None and b_sharpe is not None and sharpe < b_sharpe: health_score -= 20
    if any("CONCENTRATION" in a for a in alerts): health_score -= 30
    health_score = max(0, health_score)

    # 7. Output Dashboard
    print(f"\n[1] PORTFOLIO DRIFT ANALYSIS")
    print(f"    Current Holdings: {', '.join(current_symbols) if current_symbols else 'CASH'}")
    print(f"    Theoretical V8:   {', '.join(theoretical_picks)}")
    if drift_stocks:   print(f"    [!] Sell Needed:  {', '.join(drift_stocks)}")
    if missing_stocks: print(f"    [!] Buy Needed:   {', '.join(missing_stocks)}")

    print(f"\n[2] PERFORMANCE TRACKER (current holdings, last 60d)")
    if sharpe is None:
        print("    Strategy Sharpe:  n/a (no holdings)")
    else:
        print(f"    Strategy Sharpe:  {sharpe} {'[OK]' if sharpe >= HEALTH_THRESHOLD_SHARPE else '[WEAK]'}")
    print(f"    Benchmark Sharpe: {b_sharpe if b_sharpe is not None else 'n/a'}")
    if sharpe is not None and b_sharpe is not None:
        print(f"    Sharpe vs Bench:  {round(sharpe - b_sharpe, 2)}")

    print(f"\n[3] RISK & ALERTS")
    if not alerts:
        print("    [SAFE] No critical risks detected.")
    else:
        for a in alerts:
            print(f"    [!] {a}")

    print(f"\n" + "="*40)
    color = "\033[92m" if health_score > 70 else "\033[93m" if health_score > 40 else "\033[91m"
    reset = "\033[0m"
    print(f"    FINAL STRATEGY HEALTH: {color}{health_score}/100{reset}")
    print("="*40)

if __name__ == "__main__":
    main()
