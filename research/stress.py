"""Stress tests of the frozen round 2 strategy. The rule for reading them is in docs/PROTOCOL_ROUND2.md.

    python research/stress.py design     # July 2011 to December 2026
    python research/stress.py exam       # January 1997 to June 2011
"""
import json
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

import round2
import run
from alphaquality import prepare, stats
from alphaquality.costs import Costs
from alphaquality.engine import simulate
from alphaquality.ledger import Arrays, replay
from alphaquality.signals import MONTH, YEAR, calm, near_high, percentile, ranking, regression_scores, up_days

SIGNALS = ("residual momentum", "52-week high", "steady gains", "low volatility")
DOUBLE = replace(Costs(), stt=0.002, stamp=0.0003, half_spread=0.001, impact=2.0)
TRIPLE = replace(Costs(), stt=0.003, stamp=0.00045, half_spread=0.0015, impact=3.0)


def trade(d, first, last, n=50, sell=100, every=20, late=0, year=YEAR, without=None, member=None, market=None, seen=None, costs=Costs()):
    """The frozen strategy with one thing changed. `seen` replaces the returns that the signals look at."""
    m, who, curves = market or d.market, d.member if member is None else member, []
    ret = m.ret if seen is None else seen
    for k in range(4):
        days = [t - k * (every // 4) for t in range(first + (every if k else 0), last + every, every)]
        days = [first] + [t for t in days if first < t < last - late]
        parts = [regression_scores(ret, d.nifty, days, year - MONTH, MONTH)[1], near_high(ret, days, year), up_days(ret, days, year - MONTH), calm(ret, days, year)]
        score = torch.stack([percentile(p, who[days]) for name, p in zip(SIGNALS, parts) if name != without]).mean(0)
        order, count = ranking(score, who[days])
        x, _, _ = simulate(m, order[:, None, :, :sell + n], count[:, None], [t + late for t in days], last, [(0, n)], [sell], costs, 1e7 / 4)
        curves.append((1 + x[0, 0].double()).cumprod(-1))
    eq = torch.stack(curves).mean(0)
    return (torch.cat([eq[:1], eq[1:] / eq[:-1]]) - 1).cpu().numpy()


def cases(d, first, last, harsh):
    """{group: {name: daily returns}}. Every group changes one thing and leaves the rest as frozen."""
    go = lambda **kw: trade(d, kw.pop("first", first), last, **kw)
    yield "as frozen", {"": go()}
    yield "number of stocks", {f"{n} stocks": go(n=n, sell=2 * n) for n in (30, 40, 70, 100)}
    yield "when to sell", {f"below rank {s}": go(sell=s) for s in (60, 75, 150, 200)}
    yield "how often to trade", {f"every {e} sessions": go(every=e) for e in (8, 12, 40, 60)}
    yield "length of the look-back", {f"{y // MONTH} months": go(year=y) for y in (6 * MONTH, 9 * MONTH, 15 * MONTH)}
    yield "one signal left out", {f"without {s}": go(without=s) for s in SIGNALS}
    yield "trading late", {f"{k} more days late": go(late=k) for k in (1, 2, 5, 10)}
    yield "other starting days", {f"{k} days later": go(first=first + k) for k in (1, 2, 3, 4)}
    yield "higher costs", {"double": go(costs=DOUBLE), "triple": go(costs=TRIPLE), "0.5% brokerage": go(costs=replace(Costs(), brokerage=0.005))}
    yield "only the most traded stocks", {f"top {k}": go(n=k // 10, sell=k // 5, member=d.member & (d.rank <= k)) for k in (200, 300)}
    rng = torch.Generator().manual_seed(50)
    half = [torch.rand(d.member.shape[1], generator=rng).to(d.rank.device) < 0.5 for _ in range(10)]
    yield "a random half of all stocks", {f"draw {i + 1}": go(n=25, sell=50, member=d.member & h) for i, h in enumerate(half)}
    noise = lambda size: d.market.ret + size * torch.randn(d.market.ret.shape, generator=rng).to(d.market.ret)
    yield "errors in the prices", {f"{s:.1%} a day": go(seen=noise(s)) for s in (0.005, 0.01, 0.02)}
    pre = d.market.pre.clone()
    pre[0, harsh[0], harsh[1]] = -0.99
    yield "total loss when a stock stops trading", {"99% lost instead of 30%": go(market=replace(d.market, pre=pre))}
    gain = replay(Arrays(d.market), d.dates, round2.books(d, first, last), last, 50, 100).gain
    best = torch.tensor(sorted(gain, key=gain.get, reverse=True)[:10], device=d.rank.device)
    left = d.member.clone()
    left[:, best] = False
    yield "without its ten best stocks", {"known only in hindsight": go(member=left)}


def crises(x, market, dates, count=5):
    """The market's deepest falls, from peak to trough, and what the strategy did on the same days."""
    level = np.r_[1.0, np.cumprod(1 + market)]
    top, out, start = np.maximum.accumulate(level), [], 0
    for i in range(1, len(level) + 1):
        if i == len(level) or level[i] >= top[i - 1]:            # a new high, or the end: one fall is complete
            low = start + int(level[start:i].argmin())
            if low > start:
                out.append(dict(market=float(level[low] / level[start] - 1), strategy=float(np.prod(1 + x[start:low]) - 1),
                                peak=str(dates[max(start - 1, 0)]), trough=str(dates[low - 1])))
            start = i
    return sorted(out, key=lambda c: c["market"])[:count]


def futures(x, market, years=5, paths=10000, block=63, seed=7):
    """Stationary bootstrap (Politis and Romano 1994): many possible five-year futures cut from the days seen."""
    g, T, L = np.random.default_rng(seed), len(x), years * 252
    jump = g.random((paths, L)) < 1 / block
    jump[:, 0] = True
    since = np.maximum.accumulate(np.where(jump, np.arange(L), 0), 1)
    day = (np.take_along_axis(g.integers(0, T, (paths, L)), since, 1) + np.arange(L) - since) % T
    a, b = (np.cumprod(1 + z[day], 1) for z in (x, market))
    fall = (a / np.maximum.accumulate(np.maximum(a, 1), 1) - 1).min(1)
    year = lambda z: z[:, -1] ** (1 / years) - 1
    lead = year(a) - year(b)
    return dict(loses_money=float((a[:, -1] < 1).mean()), behind_market=float((lead < 0).mean()), falls_by_half=float((fall < -0.5).mean()),
                falls_by_30=float((fall < -0.3).mean()), a_year=np.quantile(year(a), (0.05, 0.5, 0.95)).tolist(), lead=np.quantile(lead, (0.05, 0.5, 0.95)).tolist())


def stress(d, span, harsh, name):
    first, last = run.window(d, span)
    rf, market, dates = (np.array(z[first + 1: last + 1]) for z in (d.rf, d.bench, d.dates))
    out, t0 = dict(period=span, tests={}), time.time()
    for group, runs in cases(d, first, last, harsh):
        rows = {}
        for k, y in runs.items():
            s = len(rf) - len(y)                                  # a late start is compared with the market on its own days
            p, q = stats.performance(y, rf[s:]), stats.performance(market[s:], rf[s:])
            rows[k] = dict(cagr=p["cagr"], sharpe=p["sharpe"], max_dd=p["max_dd"], market_cagr=q["cagr"], market_sharpe=q["sharpe"])
            if group == "as frozen":
                x = y
        out["tests"][group] = dict(runs=rows, holds=all(r["sharpe"] > r["market_sharpe"] for r in rows.values()))
        worst = min(rows, key=lambda k: rows[k]["sharpe"])
        print(f"{group:<40} worst of {len(rows):>2}: {worst:<26} {rows[worst]['cagr']:6.1%} a year, Sharpe {rows[worst]['sharpe']:.2f} "
              f"(market {rows[worst]['market_sharpe']:.2f}), worst fall {rows[worst]['max_dd']:.0%}  holds {out['tests'][group]['holds']}  [{time.time() - t0:.0f}s]", flush=True)
    out["crises"], out["futures"], out["parts"] = crises(x, market, dates), futures(x, market), []
    for part in np.array_split(np.arange(len(x)), 3):
        p, q = stats.performance(x[part], rf[part]), stats.performance(market[part], rf[part])
        out["parts"].append(dict(start=str(dates[part[0]]), end=str(dates[part[-1]]), cagr=p["cagr"], sharpe=p["sharpe"], market_cagr=q["cagr"], market_sharpe=q["sharpe"]))
    run.save(f"stress_{name}", out)
    for k in ("crises", "parts"):
        for row in out[k]:
            print(k, {a: round(v, 3) if isinstance(v, float) else v for a, v in row.items()})
    print("futures", out["futures"], flush=True)


def prepared(name, device):
    """The data of one period, and the days on which holdings that stopped trading are written down."""
    kw = dict(folder=round2.PANEL_EARLY, index=False) if name == "exam" else {}
    d, prepare.WRITE_OFF = prepare.load(device, **kw), -0.99
    other, prepare.WRITE_OFF = prepare.load("cpu", **kw), -0.30
    return d, (d.market.pre[0].cpu() != other.market.pre[0]).nonzero(as_tuple=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if len(sys.argv) > 2:                                         # data prepared on another machine
        z = torch.load(sys.argv[2], map_location=prepare.best_device(), weights_only=False)
        data, marks = SimpleNamespace(**z["d"], day=lambda t: int(np.searchsorted(z["d"]["dates"], np.datetime64(t, "D")))), z["harsh"]
    else:
        data, marks = prepared(which, prepare.best_device())
    stress(data, {"design": round2.DESIGN, "exam": round2.EXAM}[which], marks, which)
