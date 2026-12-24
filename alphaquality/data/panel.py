"""Build the point-in-time panel from raw NSE files.

Output: one .npy array per field in data/panel, shaped (days, stocks). A stock
is a company followed through symbol changes, not a ticker. Stocks that were
later delisted stay in for as long as they traded.
"""
import csv
import json
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .actions import parse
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
CASHED_OUT = 0.8         # a dividend above this share of the price ends the investment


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
    """{(symbol, ex_date): {purpose, ...}}, leaving out dates that were later moved or cancelled.

    Every file lists the ex-dates still to come. A date counts only if the last file
    published before it still shows it; otherwise a postponed dividend is paid twice.
    """
    latest, stems = {}, []
    for path in sorted(folder.rglob("*.csv")):
        stems.append(path.stem)
        with open(path, encoding="latin-1") as f:
            rows = [r for r in csv.reader(f) if len(r) >= 10 and r[0].strip() in SERIES]
        seen = {}
        for r in rows:
            day = None
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y"):
                try:
                    day = np.datetime64(datetime.strptime(r[6].strip(), fmt), "D")
                    break
                except ValueError:
                    continue
            if day is not None:
                seen.setdefault((r[1].strip(), day), set()).add(" ".join(r[9].upper().split()))
        latest.update({k: (path.stem, v) for k, v in seen.items()})
    out = {}
    for (symbol, day), (shown, purposes) in latest.items():
        k = bisect_left(stems, str(day).replace("-", "")) - 1
        if k < 0 or shown >= stems[k]:
            out[symbol, day] = purposes
    return out


def read_rows(files, folder, workers=6):
    """Every share traded on every day, as one table."""
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"rows_{len(files)}_{files[-1].stem}.parquet"   # parsing is the slow part
    if cache.exists():
        long = pd.read_parquet(cache)
    else:
        if workers:
            with ProcessPoolExecutor(workers) as pool:
                long = pd.concat(pool.map(read_bhav, files, chunksize=32), ignore_index=True)
        else:
            long = pd.concat(map(read_bhav, files), ignore_index=True)
        for old in folder.glob("rows_*.parquet"):
            old.unlink()
        long.to_parquet(cache)
    return long


def build(raw=RAW, folder=PANEL, workers=6):
    long = read_rows(sorted((raw / "bhav").rglob("*.zip")), folder, workers)
    return assemble(long, read_symbol_changes(raw / "symbolchange.csv"), lambda names: read_actions(raw / "actions"), folder)


def assemble(long, changes, notices, folder, known=(), widest=None, funds=()):
    """Turn the table into aligned arrays with splits undone and dividends added.

    notices   function of {symbol: company} returning {(symbol, ex_date): purposes or Actions}
    known     (symbol, isin) pairs from other sources, used to follow a company through renames
    widest    function of (dates, last close, sessions since then) returning the largest overnight move
              that price limits allowed, and the days on which every share had such a limit
    funds     further symbols that are not company shares
    """
    log = {"sessions": int(long["date"].nunique()), "rows": len(long)}
    # Equity shares only (ISIN INE....01), checked row by row: the same issuer can also list
    # rights entitlements, DVRs and bonds, and mixing their prices in creates fake crashes.
    # Files before mid-2011 have no ISIN, so there a symbol is judged by what it was later.
    full = long["isin"].str.len() == 12
    share = full & long["isin"].str.startswith("INE") & (long["isin"].str[7:9] == "01")
    never_equity = set(long.loc[full, "symbol"]) - set(long.loc[share, "symbol"])
    long = long[(share | ~full) & ~long["symbol"].isin(never_equity)]
    pairs = long[["symbol", "isin"]].drop_duplicates()
    company = link_companies([*pairs.itertuples(index=False, name=None), *known], changes)
    long = long.assign(company=long["symbol"].map(company))
    no_isin = long.groupby("company")["isin"].max().str.len() != 12
    named = [c for c in no_isin.index[no_isin]
             if any(k in str(c) for k in ("BEES", "ETF", "GOLD", "LIQUID", "NIFTY", "SENSEX"))]
    long = long[~long["company"].isin(named) & ~long["symbol"].isin(funds)]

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

    # corporate actions: `base` becomes the last close restated for whatever happened overnight
    vwap = np.clip(a["value"] / a["qty"], a["low"], a["high"])
    level = a["open"] if widest is None else vwap      # the older files have stray first trades
    dividend = np.zeros(shape, np.float32)
    kept = {c: j for j, c in enumerate(names)}
    column = {s: kept[c] for s, c in company.items() if c in kept}
    counts = dict(split_or_bonus=0, rights_or_spin_off=0, dividend=0, not_seen_in_price=0)
    carried = np.zeros(shape, bool)
    for (sym, day), purposes in notices(company).items():
        j = column.get(sym)
        if j is None or not dates[0] < day <= dates[-1]:
            continue
        later = np.flatnonzero(traded[np.searchsorted(dates, day):, j])
        if len(later) == 0:
            continue
        i = np.searchsorted(dates, day) + later[0]
        prev, opened = base[i, j], level[i, j]
        if not prev > 0:
            continue
        acts = [parse(p) for p in sorted(purposes)] if isinstance(purposes, set) else purposes
        if any(x.unpriced for x in acts):
            # the holder's value carries over at the day's average price: the part that left
            # (a right, a spun-off company) still belongs to them but has no price in the notice
            base[i, j], carried[i, j] = vwap[i, j], True
            counts["rights_or_spin_off"] += 1
            continue
        ratio = float(np.prod([x.ratio for x in acts]))
        if ratio != 1 and abs(np.log(opened * ratio / prev)) >= abs(np.log(opened / prev)):
            counts["not_seen_in_price"] += 1        # the price never moved, so nothing happened
            ratio = 1.0
        counts["split_or_bonus"] += ratio != 1
        base[i, j] = prev / ratio
        cash = sum({x.dividend for x in acts}) / ratio     # paid per old share
        if 0 < cash < base[i, j]:
            dividend[i, j] = cash
            counts["dividend"] += 1

    # gaps too large for any price band and not explained by a notice
    with np.errstate(invalid="ignore", divide="ignore"):
        jump = np.log((a["open"] + dividend) / base)
        if widest is None:
            odd = np.abs(jump) > LOG_GAP
        else:
            limit, everyone = widest(dates, base, gap)
            odd = (np.abs(np.log((vwap + dividend) / base)) > limit) & (everyone | (np.abs(jump) > limit))
    odd &= traded & ~carried & (gap <= SUSPENDED_AFTER)
    simple = np.array([1.5, 2, 2.5, 3, 4, 5, 6, 10, 20, 0.1, 0.2, 0.5])
    jumps = []
    for i, j in zip(*np.nonzero(odd)):
        opened = level[i, j] + dividend[i, j]
        r = base[i, j] / opened
        k = np.argmin(np.abs(np.log(r / simple)))
        split = abs(np.log(r / simple[k])) < 0.06
        base[i, j] = base[i, j] / simple[k] if split else opened
        jumps.append((i, j, 1 / r - 1, "read as a split" if split else "set to zero"))
    log["actions"] = counts

    with np.errstate(invalid="ignore", divide="ignore"):
        pre = np.where(traded, (vwap + dividend) / base - 1, 0.0)   # last close to today's average price
        post = np.where(traded, a["close"] / vwap - 1, 0.0)         # average price to close
        move = a["close"] / base - 1
        locked = a["high"] / a["low"] - 1 < 0.002
        cashed_out = np.argwhere(dividend > CASHED_OUT * base)
    pre = np.where(np.isfinite(pre), pre, 0.0)
    buy_ok = traded & is_eq & ~(locked & (move > 0.015))
    sell_ok = traded & ~(locked & (move < -0.015))
    for i, j in cashed_out:
        # nearly the whole price was paid out: holders keep the cash, and what is left of the
        # company has to build a new history before it can be bought
        shell = slice(i + 1, i + 1 + 3 * SUSPENDED_AFTER)
        pre[shell, j] = post[shell, j] = 0
        buy_ok[shell, j], sell_ok[shell, j] = False, True
        began[i + 1:, j] = np.maximum(began[i + 1:, j], i + 1)
    log["cashed_out"] = [[str(dates[i]), str(label[j])] for i, j in cashed_out]
    ret = (1 + pre) * (1 + post) - 1

    member, rank = universe(dates, traded, is_eq, a["close"], np.where(traded, a["value"], 0.0), began)
    keep = member.any(0)
    log.update(companies=int(len(names)), ever_in_universe=int(keep.sum()),
               gone_by_the_end=int((keep & ~traded[-60:].any(0)).sum()),
               first=str(dates[0]), last=str(dates[-1]))
    log["jumps"] = {how: sum(x[3] == how for x in jumps) for how in ("read as a split", "set to zero")}
    log["jumps_in_universe"] = [[str(dates[i]), str(label[j]), round(float(x), 3), how, int(rank[i, j])]
                                for i, j, x, how in jumps if rank[i, j] <= UNIVERSE_SIZE]

    out = dict(ret=ret, pre=pre, post=post, value=np.where(traded, a["value"], 0.0), close=a["close"], rank=rank)
    for k, v in out.items():
        np.save(folder / f"{k}.npy", v[:, keep].astype(np.float32))
    for k, v in dict(traded=traded, buy_ok=buy_ok, sell_ok=sell_ok, member=member).items():
        np.save(folder / f"{k}.npy", v[:, keep])
    np.save(folder / "dates.npy", dates)
    np.save(folder / "symbols.npy", label[keep].astype("U20"))
    (folder / "build_log.json").write_text(json.dumps(log, indent=1, default=float))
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
    print(json.dumps({k: v for k, v in build().items() if k != "jumps_in_universe"}, default=float))
