"""Round 2: seven weaknesses, published fixes. The rules are in docs/PROTOCOL_ROUND2.md.

    python research/round2.py design      # one fix at a time on July 2011 to December 2026
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

import run
from alphaquality import stats
from alphaquality.costs import Costs
from alphaquality.engine import simulate
from alphaquality.ledger import Arrays, replay, taxed_once
from alphaquality.prepare import best_device, load
from alphaquality.signals import composite, ranking

DESIGN = ("2011-07-01", "2026-12-24")
SWITCH_COST = 0.0035      # one-way cost of selling or rebuying the whole portfolio
CHECK = 20                # sessions between looks at the overlay, and between rebalances of one tranche


def blend(d, first, last, n=50, sell=100, every=CHECK, tranches=4, capital=1e7, costs=Costs()):
    """Equal parts started a few sessions apart, each run as its own account."""
    curves, turn, paid = [], 0.0, 0.0
    for k in range(tranches):
        days = [t - k * (every // tranches) for t in range(first + (every if k else 0), last + every, every)]
        days = [first] + [t for t in days if first < t < last]
        order, count = ranking(composite(d.market.ret, d.nifty, d.member, days), d.member[days])
        x, t, p = simulate(d.market, order[None][..., :sell + n], count[None], days, last, [(0, n)], [sell], costs,
                           capital / tranches)
        curves.append((1 + x[0, 0].double()).cumprod(0))
        turn, paid = turn + float(t.sum()) / tranches, paid + float(p.sum()) / tranches
    eq = torch.stack(curves).mean(0)
    years = (last - first) / 252
    daily = torch.cat([eq[:1], eq[1:] / eq[:-1]]) - 1
    return daily.cpu().numpy(), dict(turnover=turn / years, cost=paid / years)


def exposure(daily, index, rf, kind, target=0.15, window=126, average=200, parts=1):
    """Invested share per day, decided at a close and in force from the second session after it.

    With `parts` > 1 the portfolio is split, and each part looks at a different time.
    """
    T, level, both = len(daily), np.r_[1.0, np.cumprod(1 + index)], []
    held = len(index) - T                                          # `index` starts earlier than the strategy
    fast = np.sqrt(pd.Series(daily ** 2).ewm(halflife=20, min_periods=20).mean().to_numpy() * 252)
    for k in range(parts):
        e = np.ones(T)
        for s in range(k * CHECK // parts, T, CHECK):
            want, now = 1.0, held + s
            if "fast" in kind:                                     # Harvey et al. (2018): half-life of 20 days
                want = min(1.0, target / fast[s - 1]) if s >= 21 else 1.0
            elif "volatility" in kind and s >= window:
                want = min(1.0, target / (daily[s - window:s].std() * 252 ** 0.5))
            if "average trend" in kind:                            # share of 1- to 12-month returns above zero
                want *= np.mean([level[now] > level[now - 21 * m] for m in range(1, 13)])
            elif "trend" in kind:
                want *= float(level[now] > level[max(0, now - average + 1): now + 1].mean())
            e[s + 1:] = want
        both.append(e)
    e = np.mean(both, 0)
    cost = np.abs(np.diff(np.r_[1.0, e])) * SWITCH_COST
    return e * daily + (1 - e) * rf - cost, e


def gold_returns(d, first, last):
    """Daily returns of the GOLDBEES exchange-traded fund, with its 100-for-1 split undone."""
    f = next((run.ROOT / "data" / "panel").glob("rows_*.parquet"))
    g = pd.read_parquet(f, filters=[("symbol", "==", "GOLDBEES")]).set_index("date")["close"].sort_index()
    g = g.reindex(pd.DatetimeIndex(d.dates[first: last + 1])).ffill()
    r = g.pct_change().to_numpy()[1:]
    return np.where(r < -0.9, (1 + r) * 100 - 1, r)


def mix(a, b, share, every=250, cost=0.003):
    """Hold `share` of b next to a, restored to that share every `every` sessions."""
    out, wa, wb = [], 1 - share, share
    for i in range(len(a)):
        before = wa + wb
        fee = 0.0
        if i and i % every == 0:
            fee, (wa, wb) = 2 * abs(wb - share * before) * cost, ((1 - share) * before, share * before)
        wa, wb = wa * (1 + a[i]) - fee, wb * (1 + b[i])
        out.append((wa + wb) / before - 1)
    return np.array(out)


def falls(x):
    eq = np.r_[1.0, np.cumprod(1 + x)]
    under = eq < np.maximum.accumulate(eq)
    longest = max((len(s) for s in "".join("01"[int(u)] for u in under).split("0")), default=0)
    return dict(worst_12m=float((eq[252:] / eq[:-252] - 1).min()), years_under=longest / 252)


def report(d, x, first, last, name, extra=None):
    row = run.summarise(d, x, first, last, name, dict(run.four_factor(d, x, first), **falls(x), **(extra or {})))
    print(f"      alpha {row['alpha']:6.1%} (t {row['alpha_t']:5.2f})  worst 12m {row['worst_12m']:6.1%}  under water {row['years_under']:.1f}y")
    return row


def books(d, first, last, n=50, sell=100, every=CHECK, tranches=4):
    """The orders of the frozen strategy in the form the ledger reads."""
    out = []
    for k in range(tranches):
        days = [t - k * (every // tranches) for t in range(first + (every if k else 0), last + every, every)]
        days = [first] + [t for t in days if first < t < last]
        order, count = ranking(composite(d.market.ret, d.nifty, d.member, days), d.member[days])
        out.append([(t, o[:min(int(c), sell + n)].tolist()) for t, o, c in zip(days, order[0].cpu(), count[0].cpu())])
    return out


def ledger(d, span=DESIGN, label="design"):
    """Tax, concentration and account size, from the independent simulator."""
    first, last = run.window(d, span)
    m, b, out = Arrays(d.market), books(d, first, last), {}
    spec = json.loads((run.OUT / "search.json").read_text())["chosen"]
    t, o, c = run.rule_orders(d, spec, first, last)
    old = [[(x, y[:min(int(z), 80)].tolist()) for x, y, z in zip(t, o.cpu(), c.cpu())]]
    index, universe = np.array(d.bench[first + 1: last + 1]), run.equal_weight(d.market, d.member, first, last)[0].cpu().numpy()
    year = lambda x: float(np.prod(1 + x) ** (252 / len(x)) - 1)
    years = d.dates[first + 1: last + 1].astype("datetime64[Y]").astype(int) + 1970
    for name, bk, n, sell in (("round 1", old, 20, 60), ("round 2", b, 50, 100)):
        r = replay(m, d.dates, bk, last, n, sell)
        after = replay(m, d.dates, bk, last, n, sell, tax=True)
        best = sorted(r.gain.values(), reverse=True)
        lead = {y: np.prod(1 + r.daily[years == y]) / np.prod(1 + universe[years == y]) for y in np.unique(years)}
        rest = years != max(lead, key=lead.get)
        won = [np.prod(1 + r.daily[years == y]) > np.prod(1 + index[years == y]) for y in np.unique(years)]
        row = dict(cagr=year(r.daily), after_tax=year(after.daily), best5=sum(best[:5]) / sum(best), best10=sum(best[:10]) / sum(best),
                   stocks=len(best), lead_without_best_year=year(r.daily[rest]) - year(universe[rest]), years_won=f"{sum(won)} of {len(won)}",
                   days_held=float(np.median([x[2] - x[1] for x in r.trades])))
        for cap in (1e5, 1e6, 1e8, 1e9, 1e10):
            x = replay(m, d.dates, bk, last, n, sell, capital=cap)
            row[f"cagr_{cap:.0e}"], row[f"fees_{cap:.0e}"] = year(x.daily), x.fees / (len(x.daily) / 252)
        out[name] = row
    out["market"] = dict(cagr=year(index), after_tax=taxed_once(index)); out["universe"] = dict(cagr=year(universe))
    (run.OUT / f"round2_ledger_{label}.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, {a: (round(x, 3) if isinstance(x, float) else x) for a, x in v.items()})


def design(d):
    first, last = run.window(d, DESIGN)
    rf, warm = np.array(d.rf[first + 1: last + 1]), first - 260
    index = np.array(d.bench[warm + 1: last + 1])
    spec = json.loads((run.OUT / "search.json").read_text())["chosen"]
    rows = [report(d, run.trade(d, *run.rule_orders(d, spec, first, last), last, spec)[0], first, last, "round 1 strategy")]
    for name, kw in (("four signals, 20 stocks", dict(n=20, sell=60, every=5, tranches=1)),
                     ("four signals, 50 stocks, 10/20 band", dict(n=50, sell=100, every=5, tranches=1)),
                     ("the same in four parts", dict())):
        x, e = blend(d, first, last, **kw)
        rows.append(report(d, x, first, last, name, e))
    for kind, parts in (("volatility", 1), ("trend", 1), ("volatility and trend", 1), ("trend, in four parts", 4),
                        ("average trend, in four parts", 4), ("fast volatility, in four parts", 4)):
        y, e = exposure(x, index, rf, kind, parts=parts)
        rows.append(report(d, y, first, last, f"plus {kind}", dict(invested=float(e.mean()), switches=float(np.abs(np.diff(e)).sum()))))
    gold, market = gold_returns(d, first, last), np.array(d.bench[first + 1: last + 1])
    rows.append(report(d, mix(x, gold, 0.25), first, last, "plus 25% gold"))
    rows.append(report(d, market, first, last, "Nifty 500"))
    rows.append(report(d, mix(market, gold, 0.25), first, last, "Nifty 500 plus 25% gold"))
    rows.append(report(d, gold, first, last, "gold alone"))
    (run.OUT / "round2_log.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    data = load(best_device())
    {"design": design, "ledger": ledger}[sys.argv[1]](data)
