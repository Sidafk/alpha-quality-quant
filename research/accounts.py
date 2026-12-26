"""How small can the account be? The frozen round 2 strategy with whole shares, real prices and flat fees.

    python research/accounts.py

Two versions: the strategy as frozen, in four parts, and one part alone, which trades once a month and needs a quarter of the
money. One part can start on four different days, so it is reported as the range over the four.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import round2
import run
from alphaquality import prepare, stats
from alphaquality.costs import Costs
from alphaquality.ledger import Arrays, replay

SIZES = (1e4, 2.5e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2.5e6, 1e7)        # rupees
PARTS = {"four parts": [(0, 1, 2, 3)], "once a month": [(0,), (1,), (2,), (3,)]}
FIVE_YEARS = ("2021-12-24", "2026-12-24")
DATA = {}


def load(name, d, span, prices=None):
    first, last = run.window(d, span)
    DATA[name] = dict(m=Arrays(d.market), dates=d.dates, books=round2.books(d, first, last), first=first, last=last, rf=np.array(d.rf[first + 1: last + 1]), prices=prices)


def account(job):
    """One replay. `whole` trades whole shares only."""
    name, parts, capital, whole = job
    z = DATA[name]
    r = replay(z["m"], z["dates"], [z["books"][k] for k in parts], z["last"], 50, 100, capital=capital, prices=z["prices"] if whole else None)
    p, rupees, years = stats.performance(r.daily, z["rf"]), np.r_[1, np.cumprod(1 + r.daily)] * capital, len(r.daily) / 252
    size = np.array([value * capital / z["m"].adv[day - 1, i] for day, _, i, _, value, _ in r.orders])
    return job, r.daily, dict(cagr=p["cagr"], sharpe=p["sharpe"], max_dd=p["max_dd"], orders_a_year=len(r.orders) / years, stocks=len(r.holdings),
                              flat_fees=sum(Costs().dp_charge / rupees[day - z["first"] - 1] for day, _, _, kind, _, _ in r.orders if kind < 1) / years,
                              above_a_tenth=(size > 0.1).mean(), above_a_day=(size > 1).mean())


def spread(rows):
    return {k: dict(mean=np.mean([r[k] for r in rows]), low=min(r[k] for r in rows), high=max(r[k] for r in rows)) for k in rows[0]}


if __name__ == "__main__":
    device = prepare.best_device()
    load("1997 to 2011", prepare.load(device, folder=round2.PANEL_EARLY, index=False), round2.EXAM)
    data = prepare.load(device)
    load("2011 to 2026", data, round2.DESIGN)
    load("last five years", data, FIVE_YEARS, np.load(Path(round2.PANEL_EARLY).parent / "panel" / "close.npy").astype(float))
    jobs = {("last five years", v, c, True): [("last five years", p, c, True) for p in PARTS[v]] for v in PARTS for c in SIZES}
    jobs.update({("last five years", v, 1e7, False): [("last five years", p, 1e7, False) for p in PARTS[v]] for v in PARTS})
    for w in ("1997 to 2011", "2011 to 2026"):
        jobs[w, "once a month", 2.5e6, False] = [(w, p, 2.5e6, False) for p in PARTS["once a month"]]
        jobs.update({(w, "four parts", c, False): [(w, PARTS["four parts"][0], c, False)] for c in (1e6, 1e7)})
    with get_context("fork").Pool(6) as pool:
        got = {job: rest for job, *rest in pool.imap_unordered(account, sorted({j for js in jobs.values() for j in js}, key=lambda j: -len(j[1])))}
    out = []
    for (w, v, c, whole), js in jobs.items():
        row = dict(period=w, version=v, account=c, whole_shares=whole, **spread([got[j][1] for j in js]))
        if w == "last five years":
            row["drift"] = float(np.mean([(got[j][0] - got[w, j[1], 1e7, False][0]).std() * 252 ** 0.5 for j in js]))
        out.append(row)
        print(f"{w:<16}{v:<13}Rs {c:>10,.0f} {'whole shares' if whole else 'fractions':<13}" + " ".join(f"{k} {row[k]['mean']:.4f} ({row[k]['low']:.4f} to {row[k]['high']:.4f})" for k in ("cagr", "sharpe"))
              + f" worst fall {row['max_dd']['low']:.2f} flat fees {row['flat_fees']['mean']:.4f} orders {row['orders_a_year']['mean']:.0f} above a tenth {row['above_a_tenth']['mean']:.3f} a day {row['above_a_day']['mean']:.4f} drift {row.get('drift', 0):.3f}")
    run.save("accounts", out)
