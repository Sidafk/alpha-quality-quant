import pandas as pd
import numpy as np
import yfinance as yf
from datetime import time
import warnings

warnings.filterwarnings('ignore')

# =====================
# CONFIGURATION
# =====================
STOCKS = [
    "JINDALSTEL.NS", "TATASTEEL.NS", "HINDALCO.NS",  # Metals
    "ADANIENT.NS", "ADANIPORTS.NS",                  # Adani Group
    "TATAMOTORS.NS", "HEROMOTOCO.NS",                # Auto
    "DLF.NS", "SBIN.NS", "RELIANCE.NS",              # Others
    "INFY.NS", "ICICIBANK.NS"
]

# Strategy A: Trend Following (Jindal Style)
STRATEGY_A = {
    "name": "Trend Follower (Trailing)",
    "donchian": 40,
    "atr_mult": 2.0,
    "use_trailing": True,
    "profit_target": 3.0,
    "risk": 0.02
}

# Strategy B: Volatility Breakout (Adani Style)
STRATEGY_B = {
    "name": "Vol Breakout (Hard Stop)",
    "donchian": 60,
    "atr_mult": 3.0,
    "use_trailing": False,
    "profit_target": 3.0,
    "risk": 0.03
}

# Common Params
TRANSACTION_COST = 0.0005  # 0.05%
EMA_PERIOD = 50
ADX_PERIOD = 14
MIN_ADX = 20
CONFIRMATION_BARS = 1
COOLDOWN = 4

# =====================
# CORE BACKTEST FUNCTION
# =====================
def run_backtest(df, params):
    # Prepare Indicators
    df = df.copy()
    
    # Donchian
    df["donchian_high"] = df["High"].rolling(params["donchian"]).max().shift(1)
    
    # ATR
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    
    # EMA
    df["ema_trend"] = df["Close"].ewm(span=EMA_PERIOD).mean()
    
    # ADX (Robust)
    df['high_diff'] = df['High'].diff()
    df['low_diff'] = df['Low'].diff().mul(-1)
    
    df['+DM'] = np.where((df['high_diff'] > df['low_diff']) & (df['high_diff'] > 0), df['high_diff'], 0)
    df['-DM'] = np.where((df['low_diff'] > df['high_diff']) & (df['low_diff'] > 0), df['low_diff'], 0)
    
    # Simple Rolling for Scanner speed (approximates Wilder's well enough for screening)
    tr_smooth = tr.rolling(ADX_PERIOD).sum()
    plus_dm_smooth = df['+DM'].rolling(ADX_PERIOD).sum()
    minus_dm_smooth = df['-DM'].rolling(ADX_PERIOD).sum()
    
    plus_di = 100 * plus_dm_smooth / tr_smooth
    minus_di = 100 * minus_dm_smooth / tr_smooth
    
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["ADX"] = dx.rolling(ADX_PERIOD).mean()

    # Backtest Loop
    capital = 100000
    position = 0
    entry_price = 0
    stop_price = 0
    target_price = 0
    trailing_active = False
    last_exit = -COOLDOWN
    
    trades = []
    
    for i in range(100, len(df)):
        date = df.index[i]
        close = df["Close"].iloc[i]
        atr = df["ATR"].iloc[i]
        
        # DEBUG: Check values once
        if i == 200 and params["name"].startswith("Trend"):
            print(f"DEBUG LOOP: Close={close}, Donch={df['donchian_high'].iloc[i]}, EMA={df['ema_trend'].iloc[i]}, ADX={df['ADX'].iloc[i]}")
        
        # Check if indicators are valid
        if np.isnan(atr) or np.isnan(df["ADX"].iloc[i]):
            continue

        # --- EXIT LOGIC ---
        if position > 0:
            # EOD Exit (3:15 PM)
            if date.hour == 15 and date.minute >= 15:
                capital += position * close * (1 - TRANSACTION_COST)
                trades.append((close - entry_price) * position)
                position = 0
                last_exit = i
                continue
            
            # Stop Loss
            if close <= stop_price:
                capital += position * close * (1 - TRANSACTION_COST)
                trades.append((close - entry_price) * position)
                position = 0
                last_exit = i
                continue
                
            # Take Profit
            if params["profit_target"] < 50 and close >= target_price:
                capital += position * close * (1 - TRANSACTION_COST)
                trades.append((close - entry_price) * position)
                position = 0
                last_exit = i
                continue
            
            # Trailing Stop
            if params["use_trailing"]:
                if not trailing_active and (close - entry_price) > (1.5 * atr):
                    trailing_active = True
                if trailing_active:
                    new_stop = close - (params["atr_mult"] * atr)
                    if new_stop > stop_price:
                        stop_price = new_stop

        # --- ENTRY LOGIC ---
        if position == 0 and i - last_exit > COOLDOWN and date.hour < 15:
            # Filters
            if close > df["donchian_high"].iloc[i] and \
               close > df["ema_trend"].iloc[i] and \
               df["ADX"].iloc[i] > MIN_ADX:
                
                # Position Sizing
                stop_dist = params["atr_mult"] * atr
                if stop_dist == 0: continue
                
                risk_amt = capital * params["risk"]
                qty = risk_amt / stop_dist
                
                # Cap Size (30%)
                max_qty = (capital * 0.3) / close
                qty = min(qty, max_qty)
                
                if qty * close > capital: continue
                
                position = qty
                entry_price = close
                stop_price = close - stop_dist
                target_price = close + (params["profit_target"] * stop_dist)
                trailing_active = False
                
                capital -= position * close * (1 + TRANSACTION_COST)

    # Final Close
    if position > 0:
        capital += position * df["Close"].iloc[-1] * (1 - TRANSACTION_COST)
        trades.append((df["Close"].iloc[-1] - entry_price) * position)
        
    return capital, trades

# =====================
# MAIN SCANNER
# =====================
print(f"{'STOCK':<15} {'STRATEGY':<25} {'RETURN %':<10} {'PF':<6} {'TRADES':<6} {'STATUS'}")
print("-" * 75)

for symbol in STOCKS:
    try:
        # 1. Download Data
        df = yf.download(symbol, period="60d", interval="5m", progress=False, auto_adjust=True)
        if df.empty:
            continue
            
        # Fix columns
        if isinstance(df.columns, pd.MultiIndex):
            # yfinance returns (Price, Ticker). We just want Price.
            # Example: ('Close', 'JINDALSTEL.NS') -> 'Close'
            df.columns = df.columns.get_level_values(0)
            
        print(f"DEBUG {symbol}: Rows={len(df)}")
        # print(df.head(1))
        
        # 2. Run Strategy A
        cap_a, trades_a = run_backtest(df, STRATEGY_A)
        ret_a = (cap_a - 100000) / 1000
        wins_a = len([t for t in trades_a if t > 0])
        loss_a = len([t for t in trades_a if t <= 0])
        pf_a = (sum([t for t in trades_a if t > 0]) / abs(sum([t for t in trades_a if t <= 0]))) if loss_a > 0 else 0
        
        # 3. Run Strategy B
        cap_b, trades_b = run_backtest(df, STRATEGY_B)
        ret_b = (cap_b - 100000) / 1000
        wins_b = len([t for t in trades_b if t > 0])
        loss_b = len([t for t in trades_b if t <= 0])
        pf_b = (sum([t for t in trades_b if t > 0]) / abs(sum([t for t in trades_b if t <= 0]))) if loss_b > 0 else 0
        
        # 4. Compare
        best_ret = max(ret_a, ret_b)
        best_strat = "A (Trend)" if ret_a >= ret_b else "B (Vol)"
        best_pf = pf_a if ret_a >= ret_b else pf_b
        best_trades = len(trades_a) if ret_a >= ret_b else len(trades_b)
        
        status = "✅ BUY" if best_ret > 0 and best_pf > 1.2 else "❌ AVOID"
        
        print(f"{symbol:<15} {best_strat:<25} {best_ret:>8.2f}% {best_pf:>6.2f} {best_trades:>6} {status}")
        
    except Exception as e:
        print(f"{symbol:<15} ERROR: {str(e)}")

print("-" * 75)
print("Strategy A: Donchian 40, Trailing Stop (Jindal Style)")
print("Strategy B: Donchian 60, Hard Stop, No Trail (Adani Style)")
