import pandas as pd
import os

# Repo root: data and output files live here no matter where you run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_FILE = os.path.join(ROOT, "ind_niftymidcap100list.csv")
OUTPUT_FILE = os.path.join(ROOT, "master_universe.txt")

def import_csv():
    if not os.path.exists(CSV_FILE):
        print(f"Error: {CSV_FILE} not found.")
        return

    print(f"Reading {CSV_FILE}...")
    try:
        df = pd.read_csv(CSV_FILE)
        
        # Extract Symbols
        if 'Symbol' in df.columns:
            symbols = df['Symbol'].tolist()
            
            # Add .NS suffix
            yahoo_symbols = [f"{s}.NS" for s in symbols]
            
            # Save to master_universe.txt
            with open(OUTPUT_FILE, 'w') as f:
                for s in yahoo_symbols:
                    f.write(f"{s}\n")
            
            print(f"✅ Successfully imported {len(yahoo_symbols)} symbols to {OUTPUT_FILE}")
            print(f"Sample: {yahoo_symbols[:5]}")
            
        else:
            print("Error: 'Symbol' column not found in CSV.")
            
    except Exception as e:
        print(f"Error processing CSV: {e}")

if __name__ == "__main__":
    import_csv()
