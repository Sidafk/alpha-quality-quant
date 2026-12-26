"""A second, independent simulator that follows every purchase, including its tax.

It shares only the cost rates with engine.py, so the two check each other: before tax they agree to
rounding error. It runs one strategy at a time in plain Python, and reports what a tensor
engine cannot: which stocks made the money, how long they were held, and what is left
after Indian capital-gains tax.

Tax: gains on shares held up to 365 days at 20%, longer at 12.5%, plus 4% cess, today's rates
for every year. Short-term losses offset any gain, long-term losses only long-term gains, and
what is left is carried forward. Tax is paid on 31 March. The yearly exemption for long-term
gains and tax on dividends are left out.
"""
from dataclasses import dataclass, field

import numpy as np

from .costs import Costs

SHORT, LONG = 0.20 * 1.04, 0.125 * 1.04


@dataclass
class Result:
    daily: np.ndarray                      # net return per day
    gain: dict                             # stock -> sum of its daily contributions
    trades: list                           # (stock, day bought, day sold, contribution)
    fees: float                            # total paid, as a share of the portfolio at the time
    tax: float                             # total paid, as a share of the portfolio at the time
    holdings: dict = field(default_factory=dict)
    orders: list = field(default_factory=list)  # (day, account, stock, 1 bought / 0 trimmed / -1 sold, value, cost), start = 1


class Arrays:
    """The market as float64 NumPy arrays."""

    def __init__(self, m):
        get = lambda x: x.cpu().numpy()
        self.pre, self.post = get(m.pre[0]).astype(float), get(m.post[0]).astype(float)
        self.vol, self.adv = get(m.vol).astype(float), get(m.adv).astype(float)
        self.buy_ok, self.sell_ok = get(m.buy_ok), get(m.sell_ok)


def owed(short, long):
    """(tax, short-term loss carried forward, long-term loss carried forward)."""
    if short < 0 < long:
        short, long = min(0.0, short + long), max(0.0, short + long)
    return max(short, 0) * SHORT + max(long, 0) * LONG, min(short, 0.0), min(long, 0.0)


def replay(m, dates, books, end, n, sell, capital=1e7, costs=Costs(), tax=False, prices=None):
    """Run the accounts in `books` side by side and report them as one portfolio.

    books   one list per account of (decision day, stocks best-first)
    prices  (day, stock) prices of one share in rupees. If given, only whole shares are traded, and a stock whose
            share costs more than one and a half slots is passed over for the next one on the list
    """
    start = min(b[0][0] for b in books)
    accounts = [dict(plan=dict(b), cash=1.0 / len(books), hold={}, keep=set(), picks=[]) for b in books]
    cap, day_tax, results, gain, trades = capital, [0.0, 0.0], [], {}, []
    fees, paid_tax, orders = 0.0, 0.0, []
    total = 1.0
    dates = dates.astype("datetime64[D]")
    for day in range(start + 1, end + 1):
        before = total
        moved = {}
        for k, a in enumerate(accounts):
            hold = a["hold"]
            for i, h in hold.items():
                x = h["value"] * m.pre[day, i]
                h["value"] += x
                moved[i] = moved.get(i, 0.0) + x
            if day - 1 in a["plan"]:
                t, ranked = day - 1, a["plan"][day - 1]
                place = {i: r for r, i in enumerate(ranked)}
                keep = {i for i in hold if place.get(i, sell) < sell}
                equity = a["cash"] + sum(h["value"] for h in hold.values())
                slot = equity / n
                near = ranked[:sell + n] if prices is None else [i for i in ranked[:sell + n] if prices[t, i] <= 1.5 * slot * cap]
                picks = [i for i in near if i not in hold][:max(0, n - len(keep))]
                for i in list(hold):
                    h = hold[i]
                    out = h["value"] if i not in keep else max(0.0, h["value"] - 1.5 * slot) / 3
                    if prices is not None and i in keep and m.sell_ok[day, i]:
                        out = prices[day, i] / cap * int(out * cap / prices[day, i])
                    if out <= 0 or not m.sell_ok[day, i]:
                        continue
                    impact = m.vol[t, i] / max(m.adv[t, i], 1.0) ** 0.5 * costs.impact * (cap * out) ** 0.5
                    fee = min(out, out * (costs.sell + impact) + costs.dp_charge / cap)
                    part = out / h["value"]
                    kind = int((dates[day] - dates[h["day"]]).astype(int) > 365)
                    day_tax[kind] += out - fee - h["cost"] * part
                    h["cost"] *= 1 - part
                    h["value"] -= out
                    a["cash"] += out - fee
                    fees += fee / total
                    orders.append((day, k, i, 0 if i in keep else -1, out, fee))
                    moved[i] = moved.get(i, 0.0) - fee
                    if i not in keep:
                        trades.append((i, h["day"], day, h["gain"] + moved[i] / before))
                        del hold[i]
                go = [i for i in picks if m.buy_ok[day, i]]
                for_each = min(slot, max(a["cash"], 0.0) / len(go)) if go else 0.0
                for i in go:
                    impact = m.vol[t, i] / max(m.adv[t, i], 1.0) ** 0.5 * costs.impact * (cap * for_each) ** 0.5
                    rate = 1 + costs.buy + impact
                    spent, got = for_each, for_each / rate
                    if prices is not None:                         # the nearest whole number of shares that the cash allows
                        one = prices[day, i] / cap
                        got = one * min(int(got / one + 0.5), int(a["cash"] / rate / one))
                        spent = got * rate
                        if not got:
                            continue
                    hold[i] = dict(value=got, cost=spent, day=day, gain=0.0)
                    a["cash"] -= spent
                    fees += (spent - got) / total
                    orders.append((day, k, i, 1, spent, spent - got))
                    moved[i] = moved.get(i, 0.0) - (spent - got)
            for i, h in hold.items():
                x = h["value"] * m.post[day, i]
                h["value"] += x
                moved[i] = moved.get(i, 0.0) + x
        for i, x in moved.items():
            gain[i] = gain.get(i, 0.0) + x / before
        for a in accounts:
            for i, h in a["hold"].items():
                h["gain"] += moved[i] / before / sum(i in b["hold"] for b in accounts)
        total = sum(a["cash"] + sum(h["value"] for h in a["hold"].values()) for a in accounts)
        last = day == end
        if tax and (last or (dates[day + 1] >= np.datetime64(f"{dates[day].astype(object).year}-04-01") > dates[day])):
            if last:                                               # settle everything that is still open
                for a in accounts:
                    for h in a["hold"].values():
                        day_tax[int((dates[day] - dates[h["day"]]).astype(int) > 365)] += h["value"] - h["cost"]
            bill, *day_tax = owed(*day_tax)
            scale = 1 - bill / total
            paid_tax += bill / total
            total *= scale
            day_tax = [x * scale for x in day_tax]
            for a in accounts:
                a["cash"] *= scale
                for h in a["hold"].values():
                    h["value"] *= scale
                    h["cost"] *= scale
        results.append(total / before - 1)
    held = {}
    for a in accounts:
        for i, h in a["hold"].items():
            held[i] = held.get(i, 0.0) + h["value"] / total
    return Result(np.array(results), gain, trades, fees, paid_tax, held, orders)


def taxed_once(daily, rate=LONG):
    """Yearly return of a fund held throughout and taxed once, at the end."""
    grown = float(np.prod(1 + daily))
    return (grown - max(0.0, grown - 1) * rate) ** (252 / len(daily)) - 1
