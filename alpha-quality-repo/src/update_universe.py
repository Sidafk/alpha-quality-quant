import os
import yfinance as yf
import pandas as pd
import warnings

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

INPUT_FILE = os.path.join(ROOT, "master_universe.txt")
OUTPUT_FILE = os.path.join(ROOT, "master_universe.txt")
MIN_LIQUIDITY_INR = 100_000_000 # ₹10 Crores daily volume

def get_master_list():
    if not pd.io.common.file_exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return []
    with open(INPUT_FILE, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def update():
    MASTER_LIST = get_master_list()
    if not MASTER_LIST: return

    print("=== UPDATING UNIVERSE ===")
    print(f"Scanning {len(MASTER_LIST)} candidates for liquidity...")
    
    valid_stocks = []
    
    try:
        # Download last 5 days of data
        df = yf.download(MASTER_LIST, period="5d", progress=True, group_by='column')
        
        # Calculate Avg Dollar Volume
        for ticker in MASTER_LIST:
            try:
                # Handle MultiIndex
                if isinstance(df.columns, pd.MultiIndex):
                    price = df['Close'][ticker].mean()
                    volume = df['Volume'][ticker].mean()
                else:
                    # Fallback if structure differs
                    continue
                
                avg_turnover = price * volume
                
                if avg_turnover > MIN_LIQUIDITY_INR:
                    valid_stocks.append(ticker)
                else:
                    print(f"Dropping {ticker} (Low Liquidity: ₹{avg_turnover/10000000:.1f} Cr)")
            except:
                print(f"Error checking {ticker}")
                
    except Exception as e:
        print(f"Download failed: {e}")
        return

    # Save
    with open(OUTPUT_FILE, 'w') as f:
        for stock in valid_stocks:
            f.write(f"{stock}\n")
            
    print(f"\n✅ Updated {OUTPUT_FILE} with {len(valid_stocks)} liquid stocks.")

if __name__ == "__main__":
    update()
