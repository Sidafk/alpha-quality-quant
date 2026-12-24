"""Cross-check the NSE panel against Yahoo's independently adjusted prices.

Yahoo only has companies that still exist, so it cannot replace the NSE archive,
but where both exist the daily total returns should agree.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphaquality.data.panel import Panel  # noqa: E402


def compare(close, tolerance=0.01):
    """close: Yahoo adjusted closes, columns like 'TICKER.NS'. One row per stock."""
    p = Panel()
    where = {s: j for j, s in enumerate(p.symbols)}
    rows = []
    for c in close.columns:
        j = where.get(str(c).replace(".NS", ""))
        y = close[c].dropna()
        if j is None or len(y) < 300:
            continue
        yahoo = y.pct_change().reindex(pd.DatetimeIndex(p.dates))
        ours = np.where(p.traded[:, j], p.ret[:, j], np.nan)
        ok = np.isfinite(yahoo.to_numpy()) & np.isfinite(ours) & (p.dates >= np.datetime64("2010-02-01"))
        a, b = yahoo.to_numpy()[ok], ours[ok]
        off = np.abs(a - b) > tolerance
        rows.append(dict(stock=p.symbols[j], days=len(a), corr=np.corrcoef(a, b)[0, 1], off=int(off.sum()),
                         worst=float(np.abs(a - b).max()), when=str(p.dates[ok][np.abs(a - b).argmax()])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = pd.read_pickle(sys.argv[1])
    close = raw["Close"] if not isinstance(raw, tuple) else raw[0]
    r = compare(close)
    print(f"{len(r)} stocks, {r.days.sum():,} stock-days; median correlation {r['corr'].median():.5f}; "
          f"{r.off.sum() / r.days.sum():.4%} of days differ by more than 1%")
    print(r.sort_values("worst", ascending=False).head(12).to_string(index=False))
