import pandas as pd
import json
import yfinance as yf
import os
from tabulate import tabulate

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PORTFOLIO_FILE = os.path.join(ROOT, "portfolio.json")
BENCHMARK = "^NSEI"

def get_live_prices(tickers):
    if not tickers: return {}
    try:
        data = yf.download(tickers + [BENCHMARK], period="5d", progress=False)['Close']
        data = data.ffill()
        if len(tickers) == 1:
             # Fix for scalar/series ambiguity with single ticker
             # If data is a Series (1 ticker), iloc[-1] is the price.
             # If data is DataFrame, it handles differently. 
             # yf.download with 1 ticker returns a DataFrame with columns Open,High,Low,Close...
             # yf.download with 'Close' selected returns Series if 1 ticker? No, usually DataFrame unless configured.
             # Let's be robust.
             if isinstance(data, pd.Series):
                 return {tickers[0]: data.iloc[-1]}
             else:
                 return {tickers[0]: data.iloc[-1].item()}
        else:
             return data.iloc[-1].to_dict()
    except Exception as e:
        print(f"Data Error: {e}")
        return {}

def show_comparison(pfs):
    strategies = ["v8_final", "v2_classic", "v3_sortino", "v4_smooth", "v5_robust", "v6_ensemble"]
    all_tickers = []
    
    # 1. Collect all tickers
    for strat in strategies:
        if strat in pfs and "holdings" in pfs[strat]:
            all_tickers.extend(list(pfs[strat]["holdings"].keys()))
    
    all_tickers = list(set(all_tickers))
    live_prices = get_live_prices(all_tickers)
    
    summary_data = []
    
    for strat in strategies:
        if strat not in pfs: continue
        
        pf_data = pfs[strat]
        if "holdings" in pf_data:
            holdings = pf_data["holdings"]
            cash = pf_data.get("cash", 0.0)
            initial = pf_data.get("initial_capital", 100000.0)
        else:
            holdings = pf_data
            cash = 0.0
            initial = 100000.0
            
        curr_holdings_val = 0
        for ticker, entry in holdings.items():
            qty = entry['qty']
            price = live_prices.get(ticker, entry['price']) # Fallback
            curr_holdings_val += qty * price
            
        total_val = cash + curr_holdings_val
        pnl_abs = total_val - initial
        pnl_pct = (pnl_abs / initial) * 100
        
        summary_data.append([
            strat.upper(),
            f"₹{total_val:,.2f}",
            f"{pnl_pct:+.2f}%",
            f"₹{pnl_abs:+,.2f}",
            f"₹{cash:,.2f}",
            len(holdings)
        ])
        
    print("\n=== STRATEGY COMPARISON ===")
    print(tabulate(summary_data, headers=["Strategy", "Net Worth", "Return %", "P&L", "Cash", "Holdings"], tablefmt="fancy_grid"))

def main():
    if not os.path.exists(PORTFOLIO_FILE):
        print("No portfolio found.")
        return

    with open(PORTFOLIO_FILE, 'r') as f:
        pfs = json.load(f)

    print("\n=== SELECT DASHBOARD ===")
    print("8. V8 Final (production model)")
    print("1. V2 Classic")
    print("2. V3 Sortino")
    print("3. V4 Smoothed")
    print("4. V5 Robust (48d)")
    print("5. V6 Ensemble")
    print("6. ALL (Comparison View)")
    choice = input("Choice: ").strip()
    
    if choice == "6":
        show_comparison(pfs)
        return
    
    if choice == "8":
        strat = "v8_final"
    elif choice == "1":
        strat = "v2_classic"
    elif choice == "2":
        strat = "v3_sortino"
    elif choice == "3":
        strat = "v4_smooth"
    elif choice == "4":
        strat = "v5_robust"
    elif choice == "5":
        strat = "v6_ensemble"
    else:
        print("Invalid choice")
        return
    
    if strat not in pfs:
        print(f"Strategy {strat} not found.")
        return
        
    pf_data = pfs[strat]
    
    # Handle New Structure vs Old Structure Compatibility
    if "holdings" in pf_data:
        holdings = pf_data["holdings"]
        cash = pf_data.get("cash", 0.0)
        initial_cap = pf_data.get("initial_capital", 100000.0)
    else:
        # Fallback for old structure (though manager.py should have migrated it)
        holdings = pf_data
        cash = 0.0
        initial_cap = 100000.0

    if not holdings:
        print(f"Portfolio {strat} has no holdings. Cash: ₹{cash:,.2f}")
        return

    tickers = list(holdings.keys())
    print(f"\n=== LIVE DASHBOARD: {strat.upper()} ===")

    try:
        data = yf.download(tickers + [BENCHMARK], period="5d", progress=False)['Close']
        data = data.ffill()
        if len(tickers) == 1:
             # Fix for scalar/series ambiguity with single ticker
             current_prices = {tickers[0]: data[tickers[0]].iloc[-1]}
             prev_prices = {tickers[0]: data[tickers[0]].iloc[-2]}
        else:
             current_prices = data.iloc[-1]
             prev_prices = data.iloc[-2]
    except Exception as e: 
        print(f"Data Error: {e}"); return

    total_invested = 0
    current_holdings_value = 0
    
    print("-" * 88)
    print(f"{ 'SYMBOL':<15} | {'QTY':<5} | {'AVG COST':<10} | {'LTP':<10} | {'DAY %':<7} | {'P&L %':<8} | {'VALUE':<10}")
    print("-" * 88)

    for ticker in tickers:
        entry = holdings[ticker]
        qty, avg_price = entry['qty'], entry['price']
        
        # Handle case where ticker might be missing from yf download (delisted etc)
        if ticker not in current_prices:
            ltp = avg_price # Fallback
            day_chg = 0.0
        else:
            ltp = current_prices[ticker]
            try:
                day_chg = ((ltp - prev_prices[ticker]) / prev_prices[ticker]) * 100
            except:
                day_chg = 0.0
        
        invested = qty * avg_price
        curr_val = qty * ltp
        pnl_pct = ((curr_val - invested) / invested) * 100
        
        total_invested += invested
        current_holdings_value += curr_val
        print(f"{ticker:<15} | {qty:<5} | {avg_price:<10.2f} | {ltp:<10.2f} | {day_chg:>6.2f}% | {pnl_pct:>6.2f}% | ₹{curr_val:,.0f}")

    total_account_value = current_holdings_value + cash
    total_pnl_abs = total_account_value - initial_cap
    total_ret_pct = (total_pnl_abs / initial_cap) * 100

    print("-" * 88)
    print(f"CASH BALANCE:    ₹{cash:,.2f}")
    print(f"HOLDINGS VALUE:  ₹{current_holdings_value:,.2f}")
    print("=" * 30)
    print(f"TOTAL ACCOUNT:   ₹{total_account_value:,.2f}")
    print(f"TOTAL RETURN:    {total_ret_pct:+.2f}% (₹{total_pnl_abs:+,.2f})")

if __name__ == "__main__":
    main()