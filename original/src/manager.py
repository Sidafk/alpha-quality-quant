import pandas as pd
import json
import os
import yfinance as yf
from datetime import datetime

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PORTFOLIO_FILE = os.path.join(ROOT, "portfolio.json")
HISTORY_FILE = os.path.join(ROOT, "trade_history.csv")
TOP_N = 2

ALL_STRATS = ["v2_classic", "v3_sortino", "v4_smooth", "v5_robust", "v6_ensemble", "v8_final"]


def select_targets(scan_df, n=TOP_N):
    """Top-n symbols from a scan, skipping any that failed the momentum gate.

    Scans that have no Gate_Pass column (v2-v6) are taken as ranked.
    """
    if "Gate_Pass" in scan_df.columns:
        scan_df = scan_df[scan_df["Gate_Pass"] == "PASS"]
    return scan_df.head(n)["Symbol"].tolist()

def load_portfolios():
    if not os.path.exists(PORTFOLIO_FILE):
        return {
            "v2_classic": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0},
            "v3_sortino": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0},
            "v4_smooth": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0},
            "v5_robust": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0},
            "v6_ensemble": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0},
            "v8_final": {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0}
        }
    
    with open(PORTFOLIO_FILE, 'r') as f:
        pfs = json.load(f)
    
    # MIGRATION LOGIC: Check if old structure (direct keys are stocks)
    migrated = False
    for strat in ALL_STRATS:
        if strat not in pfs:
            pfs[strat] = {"holdings": {}, "cash": 100000.0, "initial_capital": 100000.0}
            migrated = True
        elif "holdings" not in pfs[strat]:
            # It's the old structure, migrate it
            print(f"Migrating {strat} to new structure...")
            old_holdings = pfs[strat]
            # Assume 0 cash if migrating, and 100k initial (or sum of costs?)
            # Let's default to 0 cash and implied initial capital of ~100k
            pfs[strat] = {
                "holdings": old_holdings,
                "cash": 0.0, 
                "initial_capital": 100000.0
            }
            migrated = True
            
    if migrated:
        save_portfolios(pfs)
        
    return pfs

def save_portfolios(pfs):
    with open(PORTFOLIO_FILE, 'w') as f:
        json.dump(pfs, f, indent=4)

def log_trade(action, symbol, price, qty, value, strat):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'w') as f:
            f.write("Timestamp,Action,Symbol,Price,Qty,Value,Strategy\n")
    with open(HISTORY_FILE, 'a') as f:
        f.write(f"{timestamp},{action},{symbol},{price},{qty},{value},{strat}\n")

def get_current_prices(tickers):
    if not tickers:
        return {}
    try:
        data = yf.download(tickers, period="1d", progress=False)['Close']
        if len(tickers) == 1:
            return {tickers[0]: data.iloc[-1].item()} # Handle single ticker series
        return data.iloc[-1].to_dict()
    except Exception as e:
        print(f"Error fetching prices: {e}")
        return {}

def main():
    print("\n=== PORTFOLIO MANAGER (Dynamic Cash) ===")
    print("8. V8 Final (production model)")
    print("1. V2 Classic")
    print("2. V3 Sortino")
    print("3. V4 Smoothed")
    print("4. V5 Robust (48d)")
    print("5. V6 Ensemble")
    choice = input("Select Portfolio to Manage: ").strip()
    
    if choice == "8":
        strat = "v8_final"
        scan_file = os.path.join(ROOT, "scan_results_v8.csv")
    elif choice == "1":
        strat = "v2_classic"
        scan_file = os.path.join(ROOT, "scan_results.csv") # V2 often uses the default name or explicitly scan_results_v2
        if not os.path.exists(scan_file) and os.path.exists(os.path.join(ROOT, "scan_results_v2.csv")):
            scan_file = os.path.join(ROOT, "scan_results_v2.csv")
    elif choice == "2":
        strat = "v3_sortino"
        scan_file = os.path.join(ROOT, "scan_results_v3.csv")
    elif choice == "3":
        strat = "v4_smooth"
        scan_file = os.path.join(ROOT, "scan_results_v4.csv")
    elif choice == "4":
        strat = "v5_robust"
        scan_file = os.path.join(ROOT, "scan_results_v5.csv")
    elif choice == "5":
        strat = "v6_ensemble"
        scan_file = os.path.join(ROOT, "scan_results_v6.csv")
    else:
        print("Invalid choice.")
        return

    # 1. Load Scan Results
    if not os.path.exists(scan_file):
        print(f"Error: Run scanner for {strat} first!")
        return
    
    scan_df = pd.read_csv(scan_file)
    top_picks = select_targets(scan_df)
    print(f"\n🎯 Target Portfolio ({strat}): {top_picks}")
    
    # 2. Load Portfolio & Cash
    pfs = load_portfolios()
    pf_data = pfs[strat]
    holdings = pf_data['holdings']
    cash = pf_data['cash']
    
    current_stocks = list(holdings.keys())
    print(f"💼 Current Holdings: {current_stocks}")
    print(f"💰 Available Cash:   ₹{cash:,.2f}")
    
    # 3. Determine Actions
    to_sell = [s for s in current_stocks if s not in top_picks]
    to_buy = [s for s in top_picks if s not in current_stocks]
    
    if not to_sell and not to_buy:
        print("\n✅ Portfolio is Aligned. No Action Needed.")
        return

    print("\n⚠️  ACTIONS REQUIRED:")
    for s in to_sell: print(f"🔴 SELL: {s}")
    for b in to_buy: print(f"🟢 BUY:  {b}")
        
    confirm = input("\nExecute these trades? (y/n): ")
    if confirm.lower() != 'y': return
    
    # 4. EXECUTE SELLS FIRST (To free up cash)
    for s in to_sell:
        raw_price = float(input(f"Enter SELL Price for {s}: "))
        qty = holdings[s]['qty']
        gross_val = raw_price * qty
        charges = gross_val * 0.0015 # Approx charges
        net_val = gross_val - charges
        
        log_trade("SELL", s, raw_price, qty, net_val, strat)
        
        # Update Portfolio
        del holdings[s]
        cash += net_val
        print(f"   -> Sold {s}. Cash is now ₹{cash:,.2f}")

    # 5. EXECUTE BUYS (Dynamic Sizing)
    if to_buy:
        # Calculate Total Equity to determine position size
        # We need current value of remaining holdings
        remaining_holdings = list(holdings.keys())
        holdings_val = 0
        if remaining_holdings:
            print("Fetching live prices to calculate total equity...")
            live_prices = get_current_prices(remaining_holdings)
            for h in remaining_holdings:
                price = live_prices.get(h, holdings[h]['price']) # Fallback to cost price
                holdings_val += price * holdings[h]['qty']
        
        total_equity = cash + holdings_val
        target_allocation = total_equity / TOP_N # equal weight per stock
        
        print(f"\n📊 Rebalancing Calc:")
        print(f"   Total Equity: ₹{total_equity:,.2f}")
        print(f"   Target/Stock: ₹{target_allocation:,.2f}")
        
        for b in to_buy:
            price = float(input(f"Enter BUY Price for {b}: "))
            
            # Determine max affordable quantity
            affordable_qty = int(cash / price)
            target_qty = int(target_allocation / price)
            
            qty = min(affordable_qty, target_qty)
            
            if qty <= 0:
                print(f"❌ Insufficient cash to buy {b} (Cash: {cash:.2f}, Price: {price})")
                continue
                
            val = price * qty
            log_trade("BUY", b, price, qty, val, strat)
            
            holdings[b] = {'price': price, 'qty': qty, 'date': datetime.now().strftime("%Y-%m-%d")}
            cash -= val
            print(f"   -> Bought {qty} x {b}. Cash is now ₹{cash:,.2f}")

    # 6. Save Final State
    pfs[strat]['holdings'] = holdings
    pfs[strat]['cash'] = cash
    save_portfolios(pfs)
    print(f"\n✅ {strat} Portfolio Updated. Final Cash: ₹{cash:,.2f}")

if __name__ == "__main__":
    main()