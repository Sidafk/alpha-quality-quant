"""Every statistic of the old and the new strategy side by side: return, risk, trades and Greeks.

    python research/tearsheet.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

import round2
import run
from alphaquality import prepare, stats
from alphaquality.ledger import Arrays, replay

FIVE_YEARS = ("2021-12-24", "2026-12-24")
ACCOUNTS = [c * 1e7 for c in (10, 100, 1000)]                                     # rupees


def monthly(x, dates):
    months = dates.astype("datetime64[M]")
    return np.array([np.prod(1 + x[months == k]) - 1 for k in np.unique(months)])


def sharpe(e):
    return float(e.mean() / e.std(ddof=1) * 252 ** 0.5)


def under_water(level, dates):
    """The longest time from a peak to the next new high, in calendar days."""
    best, peak = (0, None, None), 0
    for i in range(1, len(level)):
        if level[i] >= level[peak] or i == len(level) - 1:
            best, peak = max(best, (int((dates[i] - dates[peak]).astype(int)), str(dates[peak]), str(dates[i]))), i
    return best


def risk(x, m, rf, dates, before):
    """Return and risk of daily returns x next to the market m. `before` is the day before the first return."""
    e, em, a, level = x - rf, m - rf, x - m, np.r_[1.0, np.cumprod(1 + x)]
    p, q, year = stats.performance(x, rf), stats.performance(m, rf), 252 ** 0.5
    (alpha, beta), (t, _) = stats.newey_west(e, em[:, None])
    lost, start, end = under_water(level, np.r_[before, dates])
    mx, mm, mr = (monthly(z, dates) for z in (x, m, rf))
    return dict(net_profit=level[-1] - 1, cagr=p["cagr"], sharpe=p["sharpe"], max_dd=p["max_dd"], vol=p["vol"], variance=p["vol"] ** 2,
                sortino=e.mean() * year / np.mean(np.minimum(e, 0) ** 2) ** 0.5, calmar=-p["cagr"] / p["max_dd"],
                psr_above_1=stats.probabilistic_sharpe(e, 1 / year), psr_above_0=stats.probabilistic_sharpe(e), alpha=alpha * 252, alpha_t=t, beta=beta,
                correlation=np.corrcoef(x, m)[0, 1], tracking_error=a.std(ddof=1) * year, information_ratio=sharpe(a), treynor=e.mean() * 252 / beta,
                recovery_days=lost, recovery_from=start, recovery_to=end, var_95=-np.quantile(x, 0.05), var_99=-np.quantile(x, 0.01),
                cvar_95=-x[x <= np.quantile(x, 0.05)].mean(), skew=skew(x), kurtosis=kurtosis(x, fisher=False), best_day=x.max(), worst_day=x.min(),
                best_month=mx.max(), worst_month=mx.min(), months_up=(mx > 0).mean(), up_capture=mx[mm > 0].mean() / mm[mm > 0].mean(),
                down_capture=mx[mm < 0].mean() / mm[mm < 0].mean(), market_cagr=q["cagr"], market_sharpe=q["sharpe"], market_max_dd=q["max_dd"], market_vol=q["vol"])


def trades(r, d, first, years, capital=1e7):
    """Orders, finished trades, turnover and costs from the second simulator."""
    total, open_, done = np.r_[1.0, np.cumprod(1 + r.daily)], {}, []
    for day, k, i, kind, value, cost in r.orders:
        if kind == 1:
            open_[k, i] = [value, 0.0, day]
            continue
        open_[k, i][1] += value - cost
        if kind == -1:
            paid, got, since = open_.pop((k, i))
            done.append((got / paid - 1, (got - paid) / total[day - first - 1], day - since, str(d.symbols[i])))
    gain, share = (np.array([z[j] for z in done]) for j in (0, 1))
    win, adv = gain > 0, d.market.adv.cpu().numpy()
    traded = sum(value / total[day - first - 1] for day, _, _, _, value, _ in r.orders)
    small = min((float(adv[day - 1, i]), str(d.symbols[i])) for day, _, i, kind, _, _ in r.orders if kind == 1)
    share_of_account, rupees, daily = np.array([(v / total[day - first - 1], v * capital, adv[day - 1, i]) for day, _, i, _, v, _ in r.orders]).T
    ratio = gain[win].mean() / -gain[~win].mean()
    return dict(orders=len(r.orders), finished=len(done), win_rate=win.mean(), average_win=gain[win].mean(), average_loss=gain[~win].mean(),
                average_win_account=share[win].mean(), average_loss_account=share[~win].mean(), profit_loss_ratio=ratio, expectancy=win.mean() * ratio - (1 - win.mean()),
                days_held=np.mean([z[2] for z in done]), best_trade=max(done)[::3], worst_trade=min(done)[::3], end_equity=total[-1] * capital,
                turnover_a_day=traded / len(r.daily), costs_rupees=sum(z[5] for z in r.orders) * capital, costs_a_year=r.fees / years,
                orders_above_a_tenth=(rupees > 0.1 * daily).mean(), orders_above_a_day=(rupees > daily).mean(),
                capacity=0.1 / np.quantile(share_of_account / daily, 0.95),   # 95% of orders stay below a tenth of the stock's daily trading
                least_traded=small[1], least_traded_rupees_a_day=small[0])


def index_moves(dates):
    """Daily change of India VIX in points and return of the 10-year government bond index."""
    out = np.full((2, len(dates)), np.nan)
    for j, day in enumerate(dates):
        path = Path(round2.PANEL_EARLY).parent / "raw" / "index" / str(day)[:4] / f"{str(day).replace('-', '')}.csv"
        if path.exists():
            for row in csv.reader(open(path, encoding="utf-8", errors="replace")):
                k = {"INDIA VIX": 0, "NIFTY 10 YR BENCHMARK G-SEC": 1}.get(row[0].strip().upper())
                if k is not None and row[5].strip() not in ("", "-"):
                    out[k, j] = float(row[5])
    return np.r_[np.nan, np.diff(out[0])], np.r_[np.nan, out[1, 1:] / out[1, :-1] - 1]


def greeks(x, m, rf, dates):
    """A portfolio of shares has no option Greeks. This measures whether it behaves as if it had some."""
    mx, mm, mr = (monthly(z, dates) for z in (x, m, rf))
    b, t = stats.newey_west(mx - mr, np.c_[mm - mr, (mm - mr) ** 2])
    out = dict(gamma=b[2], gamma_t=t[2], theta_a_day=x.mean() - np.cov(x, m)[0, 1] / m.var(ddof=1) * m.mean())
    fear, bond = index_moves(dates)
    ok = np.isfinite(fear) & np.isfinite(bond)
    if ok.sum() > 250:
        b, t = stats.newey_west((x - rf)[ok], np.c_[m - rf, fear, bond][ok])
        out.update(vega=b[2], vega_t=t[2], bonds=b[3], bonds_t=t[3], days=int(ok.sum()))
    return out


def rolling(x, rf, dates):
    """Sharpe ratio over the last 1, 3, 6 and 12 months at every month's end."""
    months, e = dates.astype("datetime64[M]"), x - rf
    back = [np.timedelta64(n - 1, "M") for n in (1, 3, 6, 12)]
    return {str(k): [sharpe(e[(months >= k - n) & (months <= k)]) if k - n >= months[0] else None for n in back] for k in np.unique(months)}


def sheet(d, span):
    first, last = run.window(d, span)
    known, real = {}, round2.composite

    def once(ret, mkt, member, days):                             # the ranking does not depend on the size of the account
        return known[tuple(days)] if tuple(days) in known else known.setdefault(tuple(days), real(ret, mkt, member, days))

    round2.composite = once
    x = np.asarray(round2.blend(d, first, last)[0], float)
    rf, m, dates = (np.array(z[first + 1: last + 1]) for z in (d.rf, d.bench, d.dates))
    dates, before = dates.astype("datetime64[D]"), np.datetime64(d.dates[first], "D")
    m_, years = Arrays(d.market), float((dates[-1] - before).astype(int)) / 365.25
    spec = json.loads((run.OUT / "search.json").read_text())["chosen"]
    days, order, count = run.rule_orders(d, spec, first, last)
    old = [[(t, o[:min(int(c), 80)].tolist()) for t, o, c in zip(days, order.cpu(), count.cpu())]]
    r, r1 = replay(m_, d.dates, round2.books(d, first, last), last, 50, 100), replay(m_, d.dates, old, last, 20, 60)
    out = {}
    for name, y, book in (("round 2", x, r), ("round 1", r1.daily, r1)):
        f = run.four_factor(d, y, first)
        out[name] = dict(start=str(before), end=str(dates[-1]), years=years, **risk(y, m, rf, dates, before), **trades(book, d, first, years),
                         greeks=greeks(y, m, rf, dates), factor_alpha=f["alpha"], factor_alpha_t=f["alpha_t"], rolling_sharpe=rolling(y, rf, dates))
    out["round 2"]["largest_gap_between_simulators"] = float(np.abs(x - r.daily).max())
    out["round 2"]["sharpe_by_account"] = {f"{c:.0e}": sharpe(np.asarray(round2.blend(d, first, last, capital=c)[0], float) - rf) for c in ACCOUNTS}
    if dates[0] >= np.datetime64("2011-07-01"):                    # the very first strategy, from its saved daily returns
        c = np.load(run.OUT / "original_curves.npz")
        y = c["v8|point-in-time|net"][np.isin(c["dates"].astype("datetime64[D]"), dates)]
        out["original"] = risk(y, m, rf, dates, before)
    round2.composite = real
    return out


if __name__ == "__main__":
    device, out = prepare.best_device(), {}
    out["1997 to 2011"] = sheet(prepare.load(device, folder=round2.PANEL_EARLY, index=False), round2.EXAM)
    data = prepare.load(device)
    out["2011 to 2026"], out["last five years"] = sheet(data, round2.DESIGN), sheet(data, FIVE_YEARS)
    run.save("tearsheet", out)
    pages = [(w[:12], k, v) for w, page in out.items() for k, v in page.items()]
    print(f"{'':<22}", *(f"{w:>13}" for w, _, _ in pages))
    print(f"{'':<22}", *(f"{k:>13}" for _, k, _ in pages))
    for key in out["2011 to 2026"]["round 2"]:
        if isinstance(out["2011 to 2026"]["round 2"][key], (int, float)):
            print(f"{key:<22}", *(f"{v[key]:>13.4g}" if key in v else f"{'':>13}" for _, _, v in pages))
