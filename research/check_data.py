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
    dates = pd.DatetimeIndex(p.dates)
    rows = []
    for c in close.columns:
        j = where.get(str(c).replace(".NS", ""))
        y = close[c].dropna()
        if j is None or len(y) < 300:
            continue
        # Yahoo lacks the weekend sessions, so both sides are measured between shared dates
        level = pd.Series(np.log1p(np.asarray(p.ret[:, j], float)).cumsum(), index=dates)
        shared = y.index.intersection(dates[np.asarray(p.traded[:, j])])
        shared = shared[shared >= "2010-02-01"]
        a = y.reindex(shared).pct_change().to_numpy()[1:]
        b = np.expm1(level.reindex(shared).diff().to_numpy()[1:])
        gap = np.abs(a - b)
        rows.append(dict(stock=p.symbols[j], days=len(a), corr=np.corrcoef(a, b)[0, 1], off=int((gap > tolerance).sum()),
                         worst=float(gap.max()), when=str(shared[1:][gap.argmax()])[:10]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = pd.read_pickle(sys.argv[1])
    close = raw["Close"] if not isinstance(raw, tuple) else raw[0]
    r = compare(close)
    print(f"{len(r)} stocks, {r.days.sum():,} stock-days; median correlation {r['corr'].median():.5f}; "
          f"{r.off.sum() / r.days.sum():.4%} of days differ by more than 1%")
    print(r.sort_values("worst", ascending=False).head(12).to_string(index=False))
