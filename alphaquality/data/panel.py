"""Build the point-in-time panel from raw NSE files.

Output: one .npy array per field in data/panel, shaped (days, stocks). A stock
is a company followed through symbol changes, not a ticker. Stocks that were
later delisted stay in for as long as they traded.
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .actions import parse, price_factor
from .nse import RAW, ROOT

PANEL = ROOT / "data" / "panel"
SERIES = ("EQ", "BE", "BZ")  # normal, and the two trade-to-trade series
OLD = dict(SYMBOL="symbol", SERIES="series", OPEN="open", HIGH="high", LOW="low", CLOSE="close",
           PREVCLOSE="prev", TOTTRDQTY="qty", TOTTRDVAL="value", ISIN="isin")
NEW = dict(TckrSymb="symbol", SctySrs="series", OpnPric="open", HghPric="high", LwPric="low",
           ClsPric="close", PrvsClsgPric="prev", TtlTradgVol="qty", TtlTrfVal="value", ISIN="isin")
FIELDS = ("open", "high", "low", "close", "prev", "qty", "value")

UNIVERSE_SIZE, LIQUIDITY_DAYS, MIN_HISTORY, MIN_TRADED, MIN_PRICE = 500, 126, 252, 120, 10.0
SUSPENDED_AFTER = 21     # sessions without a trade before a holding is written off
LOG_GAP = np.log(1.28)   # no price band allows an overnight move this large


def read_bhav(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], skipinitialspace=True, low_memory=False)
    d = d.rename(columns=NEW if "TckrSymb" in d.columns else OLD)
    if "isin" not in d:
        d["isin"] = ""
    d = d[d["series"].isin(SERIES)][["symbol", "series", "isin", *FIELDS]].copy()
    d["isin"] = d["isin"].fillna("").astype(str)
    d["symbol"] = d["symbol"].astype(str).str.strip()
    d[list(FIELDS)] = d[list(FIELDS)].astype("float64")
    d["date"] = np.datetime64(datetime.strptime(path.stem, "%Y%m%d"), "D")
    return d[(d["close"] > 0) & (d["qty"] > 0)]


def link_companies(pairs, changes):
    """Group symbols that belong to one company: same ISIN issuer, or an official rename."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sym, isin in pairs:
        find(sym)
        if len(isin) == 12:
            parent[find(sym)] = find("issuer:" + isin[:7])
    for old, new in changes:
        if old in parent and new in parent:
            parent[find(old)] = find(new)
    return {s: find(s) for s in list(parent) if not s.startswith("issuer:")}


def read_symbol_changes(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))[1:]
    return [(r[-3].strip(), r[-2].strip()) for r in rows if len(r) >= 4]


def read_actions(folder):
    """{(symbol, ex_date): [purpose, ...]} using the last file that mentions each ex-date."""
    latest = {}
    for path in sorted(folder.rglob("*.csv")):
        with open(path, encoding="latin-1") as f:
            rows = [r for r in csv.reader(f) if len(r) >= 10 and r[0].strip() in SERIES]
        seen = {}
        for r in rows:
            ex = r[6].strip()
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y"):
                try:
                    day = np.datetime64(datetime.strptime(ex, fmt), "D")
                    break
                except ValueError:
                    day = None
            if day is not None:
                seen.setdefault((r[1].strip(), day), set()).add(" ".join(r[9].upper().split()))
        latest.update(seen)
    return latest


def build(workers=6, verbose=True):
    files = sorted((RAW / "bhav").rglob("*.zip"))
    PANEL.mkdir(parents=True, exist_ok=True)
    cache = PANEL / f"rows_{len(files)}_{files[-1].stem}.parquet"   # parsing is the slow part
    if cache.exists():
        long = pd.read_parquet(cache)
    else:
        with ProcessPoolExecutor(workers) as pool:
            long = pd.concat(pool.map(read_bhav, files, chunksize=32), ignore_index=True)
        for old in PANEL.glob("rows_*.parquet"):
            old.unlink()
        long.to_parquet(cache)
    log = {"sessions": len(files), "rows": len(long)}

    changes = read_symbol_changes(RAW / "symbolchange.csv")
    # Equity shares only (ISIN INE....01), checked row by row: the same issuer can also list
    # rights entitlements, DVRs and bonds, and mixing their prices in creates fake crashes.
    # Files before mid-2011 have no ISIN, so there a symbol is judged by what it was later.
    full = long["isin"].str.len() == 12
    share = full & long["isin"].str.startswith("INE") & (long["isin"].str[7:9] == "01")
    never_equity = set(long.loc[full, "symbol"]) - set(long.loc[share, "symbol"])
    long = long[(share | ~full) & ~long["symbol"].isin(never_equity)]
    pairs = long[["symbol", "isin"]].drop_duplicates()
    company = link_companies(list(pairs.itertuples(index=False, name=None)), changes)
    long = long.assign(company=long["symbol"].map(company))
    no_isin = long.groupby("company")["isin"].max().str.len() != 12
    funds = [c for c in no_isin.index[no_isin]
             if any(k in str(c) for k in ("BEES", "ETF", "GOLD", "LIQUID", "NIFTY", "SENSEX"))]
    long = long[~long["company"].isin(funds)]

    dates = np.sort(long["date"].unique()).astype("datetime64[D]")
    names = np.sort(long["company"].unique())
    t = np.searchsorted(dates, long["date"].to_numpy().astype("datetime64[D]"))
    n = np.searchsorted(names, long["company"].to_numpy())
    order = np.argsort(long["value"].to_numpy(), kind="stable")  # the busiest line wins a clash
    log["same_day_clashes"] = int(len(long) - len(np.unique(t * len(names) + n)))
    shape = (len(dates), len(names))
    a = {}
    for f in FIELDS:
        a[f] = np.full(shape, np.nan, np.float32)
        a[f][t[order], n[order]] = long[f].to_numpy()[order]
    is_eq = np.zeros(shape, bool)
    is_eq[t[order], n[order]] = (long["series"].to_numpy() == "EQ")[order]
    label = long.sort_values("date").groupby("company")["symbol"].last().reindex(names).to_numpy()
    traded = ~np.isnan(a["close"])
    del long, t, n, order

    # last close and how long ago it was
    day_no = np.arange(shape[0], dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(traded, day_no, np.int32(-1)), 0)
    last = np.vstack([np.full((1, shape[1]), -1, np.int32), last[:-1]])
    gap = np.where(last >= 0, day_no - last, np.int32(10 ** 6))
    base = np.where(last >= 0, np.take_along_axis(a["close"], np.maximum(last, 0), 0), np.nan)
    # A first listing, or a return after a long suspension, starts a new history: the old price
    # no longer means anything (capital is often cancelled in between).
    base = np.where(gap > SUSPENDED_AFTER, a["open"], base)
    began = np.maximum.accumulate(np.where(traded & (gap > SUSPENDED_AFTER), day_no, np.int32(-1)), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        broken = traded & (gap == 1) & (np.abs(a["prev"] / base - 1) > 0.005)
    share = broken.sum(1) / np.maximum((traded & (gap == 1)).sum(1), 1)
    log["sessions_missing_before"] = [str(d) for d in dates[share > 0.5]]

    # corporate actions
    dividend = np.zeros(shape, np.float32)
    kept = {c: j for j, c in enumerate(names)}
    column = {s: kept[c] for s, c in company.items() if c in kept}
    counts = dict(split_or_bonus=0, rights=0, dividend=0, demerger=0, not_seen_in_price=0)
    touched = np.zeros(shape, bool)
    for (sym, day), purposes in read_actions(RAW / "actions").items():
        j = column.get(sym)
        if j is None or not dates[0] < day <= dates[-1]:
            continue
        later = np.flatnonzero(traded[np.searchsorted(dates, day):, j])
        if len(later) == 0:
            continue
        i = np.searchsorted(dates, day) + later[0]
        prev, opened = base[i, j], a["open"][i, j]
        if not prev > 0:
            continue
        acts = [parse(p) for p in sorted(purposes)]
        ratio = float(np.prod([x.ratio for x in acts]))
        factor = 1.0
        if ratio != 1:
            if abs(np.log(opened * ratio / prev)) < abs(np.log(opened / prev)):
                factor /= ratio
                counts["split_or_bonus"] += 1
            else:
                counts["not_seen_in_price"] += 1  # postponed or cancelled: the price never moved
        for x in acts:
            if x.rights:
                f = price_factor(type(x)(rights=x.rights), prev * factor)
                factor *= f
                counts["rights"] += f != 1
        if any(x.demerger for x in acts) and ratio == 1 and opened / prev < 0.97:
            factor = opened / prev  # value moved to a new company; make the gap neutral
            counts["demerger"] += 1
        cash = max((x.dividend for x in acts), default=0.0) if len(acts) == 1 else sum({x.dividend for x in acts})
        if 0 < cash < 0.5 * prev:
            dividend[i, j] = cash
            counts["dividend"] += 1
        if factor != 1:
            base[i, j] = prev * factor
            touched[i, j] = True

    # gaps too large for any price band and not explained by a notice
    with np.errstate(invalid="ignore", divide="ignore"):
        jump = np.log(a["open"] / base)
    odd = traded & ~touched & (np.abs(jump) > LOG_GAP) & (gap <= SUSPENDED_AFTER)
    simple = np.array([1.5, 2, 2.5, 3, 4, 5, 6, 10, 20, 0.1, 0.2, 0.5])
    fixed = 0
    unexplained = []
    for i, j in zip(*np.nonzero(odd)):
        r = base[i, j] / a["open"][i, j]
        k = np.argmin(np.abs(np.log(r / simple)))
        if abs(np.log(r / simple[k])) < 0.06:
            base[i, j] /= simple[k]
            fixed += 1
        else:
            base[i, j] = a["open"][i, j]
            unexplained.append([str(dates[i]), str(label[j]), round(float(1 / r - 1), 3)])
    log["actions"] = counts
    log["split_inferred_from_price"] = fixed
    log["gap_neutralised"] = len(unexplained)

    vwap = np.clip(a["value"] / a["qty"], a["low"], a["high"])
    with np.errstate(invalid="ignore", divide="ignore"):
        pre = np.where(traded, (vwap + dividend) / base - 1, 0.0)   # last close to today's average price
        post = np.where(traded, a["close"] / vwap - 1, 0.0)         # average price to close
        move = a["close"] / base - 1
        locked = a["high"] / a["low"] - 1 < 0.002
    pre = np.where(np.isfinite(pre), pre, 0.0)
    ret = (1 + pre) * (1 + post) - 1
    buy_ok = traded & is_eq & ~(locked & (move > 0.015))
    sell_ok = traded & ~(locked & (move < -0.015))

    member, rank = universe(dates, traded, is_eq, a["close"], np.where(traded, a["value"], 0.0), began)
    keep = member.any(0)
    log.update(companies=int(len(names)), ever_in_universe=int(keep.sum()),
               gone_by_the_end=int((keep & ~traded[-60:].any(0)).sum()),
               first=str(dates[0]), last=str(dates[-1]), unexplained=unexplained)

    out = dict(ret=ret, pre=pre, post=post, value=np.where(traded, a["value"], 0.0), close=a["close"],
               high=a["high"] / base, low=a["low"] / base, rank=rank)
    for k, v in out.items():
        np.save(PANEL / f"{k}.npy", v[:, keep].astype(np.float32))
    for k, v in dict(traded=traded, buy_ok=buy_ok, sell_ok=sell_ok, member=member).items():
        np.save(PANEL / f"{k}.npy", v[:, keep])
    np.save(PANEL / "dates.npy", dates)
    np.save(PANEL / "symbols.npy", label[keep].astype("U20"))
    (PANEL / "build_log.json").write_text(json.dumps(log, indent=1, default=float))
    if verbose:
        print(json.dumps({k: v for k, v in log.items() if k != "unexplained"}, default=float))
    return log


def universe(dates, traded, is_eq, close, value, began):
    """Month-end liquidity ranks, using only data up to that day.

    `began` holds, for each day, when the stock's current unbroken listing started.
    """
    T, N = traded.shape
    rank = np.full((T, N), np.nan)
    month = dates.astype("datetime64[M]")
    ends = np.flatnonzero(np.append(month[1:] != month[:-1], False))
    current = np.full(N, np.nan)
    start = 0
    for e in ends:
        rank[start:e] = current
        if e + 1 >= MIN_HISTORY:
            w = slice(e + 1 - LIQUIDITY_DAYS, e + 1)
            seasoned = (began[e] >= 0) & (e + 1 - began[e] >= MIN_HISTORY)
            ok = (traded[w].sum(0) >= MIN_TRADED) & seasoned & is_eq[e] & (close[e] >= MIN_PRICE)
            liq = np.where(ok, np.median(value[w], 0), -1.0)
            current = np.full(N, np.nan)
            top = np.argsort(-liq, kind="stable")[: int(ok.sum())]
            current[top] = np.arange(1, len(top) + 1)
        start = e
    rank[start:] = current
    return rank <= UNIVERSE_SIZE, rank


class Panel:
    """Read-only, memory-mapped view of the saved arrays."""

    def __init__(self, folder=PANEL):
        for f in Path(folder).glob("*.npy"):
            setattr(self, f.stem, np.load(f, mmap_mode="r"))

    def day(self, d):
        return int(np.searchsorted(self.dates, np.datetime64(d, "D")))


if __name__ == "__main__":
    build()
