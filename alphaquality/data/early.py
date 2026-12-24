"""NSE prices from November 1994 to June 2011: the exam sample of round 2.

    python -m alphaquality.data.early copy      # daily files 1994 to 2009, checked against NSE's own
    python -m alphaquality.data.early records   # splits, bonuses and dividends since 1994
    python -m alphaquality.data.early build     # the panel, in its own folder

The same code as for the main panel does the work. Only facts about the older market differ:

* Until the end of 2001 series BE was the "book entry" market for electronic shares, which ran next
  to EQ with its own prices. A stock is followed in EQ whenever it traded there.
* Few splits and bonuses before 2005 are on record. They are found from overnight moves larger than
  the price limits of the time allowed.
* Dividends are often quoted as a percentage of face value, and few are on record before 2005.
"""
import http.cookiejar
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from .actions import old_face_value, parse
from .nse import HEADERS, RAW, ROOT
from .panel import LOG_GAP, PANEL, assemble, read_actions, read_rows, read_symbol_changes

RAW_EARLY, PANEL_EARLY = ROOT / "data" / "raw_early", ROOT / "data" / "panel_early"
COPY = "https://raw.githubusercontent.com/gadiyar/NSEBhavcopy/HEAD/zips/{}.tar.bz2"   # NSE's files, one archive a year
API = "https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={}&to_date={}"
PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
END = "20110630"
ROLLING = np.datetime64("2001-07-02")          # rolling settlement, and one 20% price limit for all
FREE_FACE_VALUE = np.datetime64("1999-06-01")  # until about then a share had a face value of Rs 10 or Rs 100
FUNDS = ("MORGANSTAN", "CANTRIPLUS", "SBIMAGTP91", "CANBONUS", "GICBAL")   # listed fund units without an ISIN on file


def copy(years=range(1994, 2010)):
    """Fill the days we lack from a public copy, after comparing every day that exists in both."""
    same, close, added = 0, [], []
    for y in years:
        with urllib.request.urlopen(COPY.format(y), timeout=120) as r:
            body = r.read()
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:bz2") as t:      # read in memory, never unpacked
            for m in t:
                k = re.search(r"cm(\d\d[A-Z]{3}\d{4})bhav\.csv$", m.name, re.I)
                if not (k and m.isfile() and m.size < 5e6):
                    continue
                day, text = datetime.strptime(k[1].title(), "%d%b%Y"), t.extractfile(m).read()
                path = RAW_EARLY / "bhav" / f"{y}" / f"{day:%Y%m%d}.zip"
                if path.exists():
                    with zipfile.ZipFile(path) as z:
                        own = z.read(z.namelist()[0])
                    same += own == text
                    if own != text:
                        close.append((path.stem, len(set(text.split(b"\n")) ^ set(own.split(b"\n")))))
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(f"cm{k[1].upper()}bhav.csv", text)
                added.append(path.stem)
    print(f"identical {same}, added {len(added)}, different {len(close)} (day, rows that differ): {close}")


def records():
    """NSE's list of corporate actions, one quarter per request."""
    folder = RAW_EARLY / "actions"
    folder.mkdir(parents=True, exist_ok=True)
    web = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    web.open(urllib.request.Request(PAGE, headers=HEADERS), timeout=20).read()
    for y in range(1994, 2012):
        for a, b in (("01-01", "31-03"), ("01-04", "30-06"), ("01-07", "30-09"), ("01-10", "31-12")):
            path = folder / f"{y}-{a[3:]}.json"
            if not path.exists():
                ask = urllib.request.Request(API.format(f"{a}-{y}", f"{b}-{y}"), headers={**HEADERS, "Referer": PAGE})
                path.write_text(json.dumps(json.loads(web.open(ask, timeout=30).read())))
                time.sleep(2)


def read_records(folder=RAW_EARLY / "actions"):
    return [r for path in sorted(folder.glob("*.json")) for r in json.loads(path.read_text())]


def notices(company, rows=None, later=None, until=np.datetime64("2010-02-01")):
    """{(symbol, ex_date): [Action, ...]}: NSE's list first, its daily notices from February 2010."""
    rows = read_records() if rows is None else rows
    later = read_actions(RAW / "actions") if later is None else later
    old = {}
    for r in rows:
        if r["exDate"] != "-":
            day = np.datetime64(datetime.strptime(r["exDate"], "%d-%b-%Y"), "D")
            now = float(r["faceVal"]) if re.fullmatch(r"\d+(\.\d+)?", str(r["faceVal"]).strip()) else 10.0
            old.setdefault((r["symbol"], day), []).append((r["subject"], now))
    # the list shows today's face value, so later splits are needed to know the one of that day
    splits = {}
    for (symbol, day), texts in [*((k, [x[0] for x in v]) for k, v in old.items()), *later.items()]:
        for value in filter(None, map(old_face_value, texts)):
            splits.setdefault(company.get(symbol, symbol), []).append((day, value))

    def face(symbol, day, now):
        coming = sorted(x for x in splits.get(company.get(symbol, symbol), []) if x[0] > day)
        value = coming[0][1] if coming else now
        return max(value, 10.0) if day < FREE_FACE_VALUE else value

    out = {k: [parse(text, face(*k, now)) for text, now in sorted(set(v))] for k, v in old.items() if k[1] < until}
    out.update({k: [parse(x) for x in sorted(v)] for k, v in later.items() if k[1] >= until})
    return out


def widest(dates, base, gap):
    """The largest overnight move, in logs, that NSE's price limits allowed, with a little slack.

    Before July 2001 every share had a limit: about 16% above Rs 20, 25% from Rs 10 to 20 and 50%
    below Rs 10. Since then it is 20%, and shares with derivatives have none, so there a move only
    counts as a split when the first trade was already beyond the limit.
    """
    market = pd.read_csv(RAW / "iima_four_factor_daily.csv", usecols=["Date"], parse_dates=["Date"])["Date"].to_numpy()
    place = np.searchsorted(market, dates)
    before = np.maximum(np.arange(len(dates))[:, None] - np.minimum(gap, len(dates)), 0)
    passed = np.clip(place[:, None] - place[before], 1, 3)              # market days since the last trade
    old = (dates < ROLLING)[:, None]
    tier = np.where(base > 20, 0.18, np.where(base > 10, 0.30, 0.75)) * passed
    return np.where(old, tier, LOG_GAP), old


def mend(long):
    """A few hundred rows, mostly of 2002 and 2003, lack open, high and low: use the average price."""
    lost = (long[["open", "high", "low"]] <= 0).any(axis=1)
    average = (long["value"] / long["qty"])[lost]
    pair = pd.concat([average, long.loc[lost, "close"]], axis=1)
    long = long.copy()
    long.loc[lost, "open"], long.loc[lost, "high"], long.loc[lost, "low"] = average, pair.max(axis=1), pair.min(axis=1)
    return long


def main_line(long):
    """Drop the BE line of a stock on days when it also traded in EQ."""
    eq = pd.MultiIndex.from_frame(long.loc[long["series"] == "EQ", ["symbol", "date"]])
    other = (long["series"] != "EQ").to_numpy()
    both = pd.MultiIndex.from_frame(long.loc[other, ["symbol", "date"]]).isin(eq)
    drop = np.zeros(len(long), bool)
    drop[np.flatnonzero(other)[both]] = True
    return long[~drop]


def build(folder=PANEL_EARLY, workers=6):
    files = sorted((RAW_EARLY / "bhav").rglob("*.zip"))
    files += [f for f in sorted((RAW / "bhav").rglob("*.zip")) if f.stem <= END]
    long = mend(main_line(read_rows(files, folder, workers)))
    after = pd.read_parquet(next(PANEL.glob("rows_*.parquet")), columns=["symbol", "isin"]).drop_duplicates()
    known = [(r["symbol"], r["isin"]) for r in read_records()] + list(after.itertuples(index=False, name=None))
    isin = {s: i for s, i in reversed(known) if len(i) == 12}      # NSE's old list has the last word
    long = long.assign(isin=long["symbol"].map(isin).fillna(""))
    return assemble(long, read_symbol_changes(RAW / "symbolchange.csv"), notices, folder, known, widest, FUNDS)


if __name__ == "__main__":
    done = {"copy": copy, "records": records, "build": build}[sys.argv[1]]()
    if done:
        print(json.dumps({k: v for k, v in done.items() if k != "jumps_in_universe"}, default=float))
