"""Backtest the V8 strategy exactly as the live scanner and manager run it.

    python research/backtest_v8.py            # fixed 48d window + walk-forward
    python research/backtest_v8.py --refresh  # re-download prices

Prints one table of variants so each assumption's effect is visible, then
the walk-forward result. Charts and CSVs go to research/output/.

KNOWN BIAS - read before quoting any number:
master_universe.txt is TODAY's Nifty Midcap 100. Stocks that were in the
index in earlier years and later fell out or were delisted are missing,
and 30+ of today's names have no price history before 2015 (they were
added later, often after strong runs). This survivorship bias inflates
every result below; there is no point-in-time constituent list in this
repo to remove it.
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

UNIVERSE = os.path.join(ROOT, "master_universe.txt")
CACHE = os.path.join(ROOT, "data", "ohlc_cache.pkl")
OUT = os.path.join(ROOT, "research", "output")
BENCHES = {"^NSEI": "Nifty 50", "^NSEMDCP50": "Nifty Midcap 50"}
DATA_START = "2008-01-01"

# Rough discount-broker costs (unverified estimate, check your broker's
# contract notes): STT 0.1% each side plus stamp/exchange on buys, zero
# brokerage, 0.05% slippage, and sale proceeds reusable the same day.
LOW_FEES = dict(fee_buy=0.0012, fee_sell_profit=0.0011, fee_sell_loss=0.0011,
                slippage=0.0005, settlement_days=0)


def load_prices(refresh=False):
    if os.path.exists(CACHE) and not refresh:
        return pd.read_pickle(CACHE)
    import yfinance as yf
    with open(UNIVERSE) as f:
        tickers = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    tickers = sorted(set(tickers) | set(BENCHES))
    print(f"Downloading {len(tickers)} tickers from {DATA_START} ...")
    raw = yf.download(tickers, start=DATA_START, auto_adjust=True, progress=False, threads=True)
    data = {k: raw[k] for k in ("Close", "High", "Low")}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pd.to_pickle(data, CACHE)
    return data


def coverage(close, date):
    first = close.drop(columns=list(BENCHES), errors="ignore").apply(lambda s: s.first_valid_index())
    return int((first <= pd.Timestamp(date)).sum()), len(first)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None, help="exclusive; default = latest data")
    ap.add_argument("--no-wfa", action="store_true")
    args = ap.parse_args()

    data = load_prices(args.refresh)
    close, high, low = data["Close"], data["High"], data["Low"]
    bench_px = close[list(BENCHES)].copy()
    stocks = close.drop(columns=["^NSEMDCP50"], errors="ignore")
    m = E.Market.from_ohlc(stocks, high.reindex_like(stocks), low.reindex_like(stocks))
    end = args.end or (m.close.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    have, total = coverage(close, args.start)
    print(__doc__.split("KNOWN BIAS")[0].strip().splitlines()[0])
    print(f"\nUniverse: {total} stocks from today's list; {have} have prices on {args.start}.")
    print("Survivorship bias: results are optimistic. See the module docstring.\n")

    base = E.Config()
    scores, mom = E.signals(m, base)
    variants = [
        ("V8 as traded: 1-day lag, fees, T+1, circuit locks", base),
        ("  lower-fee estimate, T+0 (see LOW_FEES)", E.Config(**LOW_FEES)),
        ("  frictionless (no fees/slippage, T+0)", base.frictionless()),
        ("  same-day signal (lag 0)", E.Config(signal_lag=0)),
        ("  ignore circuit locks", E.Config(block_locked=False)),
        ("  + 200d regime filter, min price 20 (old WFA rules)", E.Config(regime_filter=True, min_price=20)),
    ]
    rows, curves = [], {}
    for name, cfg in variants:
        eq, trades, _ = E.run(m, scores, mom, cfg, args.start, end)
        rows.append({"Variant": name, **E.metrics(eq, trades)})
        curves[name.strip()] = eq
    eq0 = curves[variants[0][0].strip()]
    for sym, label in BENCHES.items():
        b = bench_px[sym].loc[eq0.index[0]:eq0.index[-1]].dropna()
        rows.append({"Variant": f"Benchmark: {label} (price index)", **E.metrics(b)})

    table = pd.DataFrame(rows).set_index("Variant")
    pd.set_option("display.width", 200)
    print(f"Fixed 48-day smoothing, {table['start'].iloc[0]} to {table['end'].iloc[0]}")
    print(table.drop(columns=["start", "end"]).round(2).to_string())

    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, "v8_variants.csv"))

    if not args.no_wfa:
        print("\nWalk-forward (V8 rules): smoothing re-chosen from 12/24/48/60d every quarter")
        wrows = []
        for name, cfg in [("original fees, T+1", base), ("lower-fee estimate, T+0", E.Config(**LOW_FEES))]:
            eq_w, tr_w, chosen = E.walk_forward(m, cfg, args.start, end, log=lambda *_: None)
            wrows.append({"Walk-forward": name, **E.metrics(eq_w, tr_w, bench_px["^NSEMDCP50"]),
                          "windows": " ".join(str(w) for _, w in chosen)})
            curves[f"walk-forward, {name}"] = eq_w
        wt = pd.DataFrame(wrows).set_index("Walk-forward")
        print(wt.drop(columns=["start", "end", "windows"]).round(2).to_string())
        wt.to_csv(os.path.join(OUT, "v8_walk_forward.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for name, eq in curves.items():
            ax.plot(eq / eq.iloc[0], label=name, lw=1.2)
        for sym, label in BENCHES.items():
            b = bench_px[sym].loc[eq0.index[0]:].dropna()
            ax.plot(b / b.iloc[0], label=label, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_title("V8 backtest (survivorship-biased universe; see README)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(OUT, "v8_backtest.png"), dpi=110, bbox_inches="tight")
        print(f"\nChart and tables saved to {os.path.relpath(OUT, ROOT)}/")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
