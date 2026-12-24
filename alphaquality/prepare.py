"""Load the panel, benchmarks and factors into aligned tensors."""
import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .data.nse import RAW
from .data.panel import PANEL, SUSPENDED_AFTER, Panel
from .engine import Market

WRITE_OFF = -0.30     # a holding that stops trading for good keeps 70% of its last price
INDEX = {"nifty50": ("S&P CNX Nifty", "CNX Nifty", "Nifty 50"),        # NSE renamed them in 2013 and 2015
         "nifty500": ("S&P CNX 500", "CNX 500", "Nifty 500"),
         "midcap150": ("Nifty Midcap 150", "NIFTY Midcap 150"),
         "momentum30": ("Nifty200 Momentum 30", "NIFTY200 Momentum 30")}


def best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def index_total_returns(dates):
    """Daily total returns: price change plus the dividend yield NSE publishes with each index.

    A session without an index file (NSE's archive has none for March to May 2012) gives NaN,
    also for the session after it. `load` fills those days from another source.
    """
    lookup = {n.lower(): k for k, names in INDEX.items() for n in names}
    level = {k: np.full(len(dates), np.nan) for k in INDEX}
    dy = {k: np.full(len(dates), np.nan) for k in INDEX}
    where = {f"{pd.Timestamp(d):%Y%m%d}": i for i, d in enumerate(dates)}
    for path in (RAW / "index").rglob("*.csv"):
        i = where.get(path.stem)
        if i is None:
            continue
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for r in csv.reader(f):
                k = lookup.get(r[0].strip().lower())
                if k and r[5].strip() not in ("", "-"):
                    level[k][i] = float(r[5])
                    dy[k][i] = float(r[12]) if len(r) > 12 and r[12].strip() not in ("", "-") else np.nan
    out = {}
    for k in INDEX:
        p = pd.Series(level[k])
        out[k] = (p / p.shift(1) - 1 + pd.Series(dy[k]).ffill().shift(1).fillna(0) / 100 / 252).to_numpy()
    return out


def factors(dates):
    """IIM Ahmedabad daily factors as fractions, plus the risk-free rate extended to the last date."""
    every = pd.read_csv(RAW / "iima_four_factor_daily.csv", parse_dates=["Date"], index_col="Date") / 100
    every = every[(every.index >= dates[0]) & (every.index <= dates[-1])]
    f = every.reindex(pd.DatetimeIndex(dates))
    # a day missing from our price files is part of the next session's return, here as well
    session = pd.DatetimeIndex(dates[np.searchsorted(dates, every.index.to_numpy())])
    for day in session[session != every.index].unique():
        f.loc[day] = (1 + every[session == day]).prod() - 1
    f["RF"] = f["RF"].ffill()
    return f


def load(device="cpu", dtype=torch.float32, folder=PANEL, index=True):
    """Everything a backtest needs. Without `index`, the IIMA market return is the only benchmark."""
    p = Panel(folder)
    pre, post = np.array(p.pre), np.array(p.post)
    traded, sell_ok, value = np.array(p.traded), np.array(p.sell_ok), np.array(p.value)
    T, N = traded.shape

    # stocks that stop trading: mark down once, then allow the position to be closed
    last = T - 1 - traded[::-1].argmax(0)
    gone = 0
    idx = np.where(traded, np.arange(T)[:, None], -1)
    since = np.arange(T)[:, None] - np.maximum.accumulate(idx, 0)
    halted = (since == SUSPENDED_AFTER) & (np.maximum.accumulate(idx, 0) >= 0)
    pre[halted] = WRITE_OFF
    sell_ok |= since >= SUSPENDED_AFTER
    gone = int((halted.any(0) & (last < T - SUSPENDED_AFTER)).sum())

    ret = (1 + pre) * (1 + post) - 1
    r = pd.DataFrame(ret)
    vol = r.rolling(63, min_periods=20).std().fillna(0.03).to_numpy(np.float32)
    vol = np.where(since >= SUSPENDED_AFTER, 0, vol)   # the write-off is the whole cost; no market impact on top
    adv = np.zeros_like(value)
    for t in range(0, T, 5):
        if t >= 20:
            adv[t:t + 5] = np.median(value[max(0, t - 125):t + 1], 0)

    idx_ret = index_total_returns(p.dates) if index else {k: np.full(T, np.nan) for k in INDEX}
    fac = factors(p.dates)
    market_iima = (fac["MF"] + fac["RF"]).to_numpy()
    # sessions without an index file, mostly before June 2012, use the IIMA market return
    fill = lambda x: np.where(np.isfinite(x), x, np.nan_to_num(market_iima))
    nifty, bench = fill(idx_ret["nifty50"]), fill(idx_ret["nifty500"])

    t = lambda x: torch.as_tensor(np.array(x), device=device)
    f = lambda x: torch.as_tensor(np.array(x), dtype=dtype, device=device)
    mkt = Market(f(pre)[None], f(post)[None], t(p.buy_ok), t(sell_ok), f(vol), f(adv))
    return SimpleNamespace(market=mkt, nifty=f(nifty)[None], rank=f(p.rank), member=t(p.member), traded=t(traded),
                           dates=p.dates, symbols=p.symbols, day=p.day, rf=fac["RF"].to_numpy(), factors=fac,
                           bench=bench, index=idx_ret, value=value, gone=gone)
