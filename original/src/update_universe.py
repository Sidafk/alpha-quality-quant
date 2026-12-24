import os
import yfinance as yf
import pandas as pd
import warnings

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings('ignore')

INPUT_FILE = os.path.join(ROOT, "master_universe.txt")   # read only
OUTPUT_FILE = os.path.join(ROOT, "liquid_universe.txt")  # filtered result; scanners prefer it
MIN_LIQUIDITY_INR = 100_000_000 # ₹10 Crores daily volume

def get_master_list():
    if not pd.io.common.file_exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return []
    with open(INPUT_FILE, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def filter_liquid(df, tickers, min_turnover=None):
    """Split tickers by average daily turnover (Close x Volume) in df.

    Returns (liquid, dropped) where dropped is [(ticker, turnover or None)].
    """
    if min_turnover is None:
        min_turnover = MIN_LIQUIDITY_INR
    liquid, dropped = [], []
    for ticker in tickers:
        try:
            turnover = (df['Close'][ticker] * df['Volume'][ticker]).mean()
        except KeyError:
            dropped.append((ticker, None))
            continue
        if pd.notna(turnover) and turnover > min_turnover:
            liquid.append(ticker)
        else:
            dropped.append((ticker, turnover))
    return liquid, dropped


def update():
    MASTER_LIST = get_master_list()
    if not MASTER_LIST: return

    print("=== UPDATING UNIVERSE ===")
    print(f"Scanning {len(MASTER_LIST)} candidates for liquidity...")
    
    try:
        # Download last 5 days of data
        df = yf.download(MASTER_LIST, period="5d", progress=True, group_by='column')
    except Exception as e:
        print(f"Download failed: {e}")
        return
    if not isinstance(df.columns, pd.MultiIndex):
        print("Unexpected download format; universe left unchanged.")
        return

    valid_stocks, dropped = filter_liquid(df, MASTER_LIST)
    for ticker, turnover in dropped:
        if turnover is None or pd.isna(turnover):
            print(f"Dropping {ticker} (no data)")
        else:
            print(f"Dropping {ticker} (Low Liquidity: ₹{turnover/10000000:.1f} Cr)")

    if not valid_stocks:
        print("No stock passed the liquidity filter; universe left unchanged.")
        return

    with open(OUTPUT_FILE, 'w') as f:
        for stock in valid_stocks:
            f.write(f"{stock}\n")

    print(f"\n✅ Wrote {len(valid_stocks)} liquid stocks to {os.path.basename(OUTPUT_FILE)} "
          f"({os.path.basename(INPUT_FILE)} untouched).")

if __name__ == "__main__":
    update()
