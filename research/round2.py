"""Round 2: seven weaknesses, published fixes. The rules are in docs/PROTOCOL_ROUND2.md.

    python research/round2.py design      # one fix at a time on July 2011 to December 2026
    python research/round2.py ledger      # tax, concentration and account size on the same years
    python research/round2.py rehearse    # the exam code, tried out on years with known answers
    python research/round2.py exam        # January 1997 to June 2011: runs once
    python research/round2.py overfit     # probability of backtest overfitting on the design years
"""
import json
import sys
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import torch

import run
from alphaquality import stats
from alphaquality.costs import Costs
from alphaquality.data.early import PANEL_EARLY, RAW_EARLY
from alphaquality.engine import simulate
from alphaquality.ledger import Arrays, replay, taxed_once
from alphaquality.prepare import best_device, load
from alphaquality.search import equal_weight, search, sharpe, synthetic_markets
from alphaquality.signals import composite, ranking

DESIGN = ("2011-07-01", "2026-12-24")
EXAM = ("1997-01-01", "2011-06-30")
GOLD = 0.25
FROZEN = "the same in four parts"      # the design that went to the exam
SWITCH_COST = 0.0035      # one-way cost of selling or rebuying the whole portfolio
CHECK = 20                # sessions between looks at the overlay, and between rebalances of one tranche


def blend(d, first, last, n=50, sell=100, every=CHECK, tranches=4, capital=1e7, costs=Costs(), market=None):
    """Equal parts started a few sessions apart, each run as its own account.

    With `market`, the same rules run on every synthetic market in it.
    """
    m, curves, turn, paid = market or d.market, [], 0.0, 0.0
    for k in range(tranches):
        days = [t - k * (every // tranches) for t in range(first + (every if k else 0), last + every, every)]
        days = [first] + [t for t in days if first < t < last]
        order, count = ranking(composite(m.ret, d.nifty, d.member, days), d.member[days])
        x, t, p = simulate(m, order[:, None, :, :sell + n], count[:, None], days, last, [(0, n)], [sell], costs, capital / tranches)
        curves.append((1 + x[:, 0].double()).cumprod(-1))
        turn, paid = turn + float(t[0].sum()) / tranches, paid + float(p[0].sum()) / tranches
    eq, years = torch.stack(curves).mean(0), (last - first) / 252
    daily = torch.cat([eq[:, :1], eq[:, 1:] / eq[:, :-1]], 1) - 1
    return (daily if market else daily[0]).cpu().numpy(), dict(turnover=turn / years, cost=paid / years)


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


def gold_in_rupees(d, first, last, fee=0.01):
    """India's first gold fund from its listing in March 2007; before that the monthly gold price
    times the daily rupee rate, less 1% a year for storage."""
    days = pd.DatetimeIndex(d.dates[first: last + 1])
    usd = pd.read_csv(RAW_EARLY / "gold_monthly.csv", index_col=0).iloc[:, 0]
    usd.index = pd.PeriodIndex(usd.index, freq="M").to_timestamp("M").normalize()
    inr = pd.to_numeric(pd.read_csv(RAW_EARLY / "usdinr.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce")
    every = usd.index.union(inr.index).union(days)
    level = np.exp(np.log(usd.reindex(every)).interpolate("time")) * inr.reindex(every).ffill()
    before = level.reindex(days).pct_change().to_numpy()[1:] - fee / 252
    g = pd.read_parquet(next(PANEL_EARLY.glob("rows_*.parquet")), filters=[("symbol", "==", "GOLDBEES")]).set_index("date")["close"]
    fund = g.sort_index().reindex(days).ffill().pct_change().to_numpy()[1:]
    return np.where(np.isfinite(fund), fund, before)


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
        no_flat_fee = replay(m, d.dates, bk, last, n, sell, capital=1e5, costs=replace(Costs(), dp_charge=0.0)).fees
        row = dict(cagr=year(r.daily), after_tax=year(after.daily), best5=sum(best[:5]) / sum(best), best10=sum(best[:10]) / sum(best),
                   stocks=len(best), lead_without_best_year=year(r.daily[rest]) - year(universe[rest]), years_won=f"{sum(won)} of {len(won)}",
                   days_held=float(np.median([x[2] - x[1] for x in r.trades])))
        for cap in (1e5, 1e6, 1e8, 1e9, 1e10):
            x = replay(m, d.dates, bk, last, n, sell, capital=cap)
            row[f"cagr_{cap:.0e}"], row[f"fees_{cap:.0e}"] = year(x.daily), x.fees / (len(x.daily) / 252)
            row[f"sharpe_{cap:.0e}"] = stats.performance(x.daily, np.array(d.rf[first + 1: last + 1]))["sharpe"]
        row["flat_fees_1e+05"] = row["fees_1e+05"] - no_flat_fee / (len(r.daily) / 252)
        out[name] = row
    out["market"] = dict(cagr=year(index), after_tax=taxed_once(index)); out["universe"] = dict(cagr=year(universe))
    (run.OUT / f"round2_ledger_{label}.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, {a: (round(float(x), 3) if isinstance(x, float) else x) for a, x in v.items()})
    return out


def tries(d, first, last):
    """The ten variants of round 2 in the order they were tried: {name: (daily returns, details)}."""
    rf, index = np.array(d.rf[first + 1: last + 1]), np.array(d.bench[first - 259: last + 1])
    out = {}
    for name, kw in (("four signals, 20 stocks", dict(n=20, sell=60, every=5, tranches=1)),
                     ("four signals, 50 stocks, 10/20 band", dict(n=50, sell=100, every=5, tranches=1)),
                     (FROZEN, dict())):
        out[name] = blend(d, first, last, **kw)
    x = out[FROZEN][0]
    for kind, parts in (("volatility", 1), ("trend", 1), ("volatility and trend", 1), ("trend, in four parts", 4),
                        ("average trend, in four parts", 4), ("fast volatility, in four parts", 4)):
        y, e = exposure(x, index, rf, kind, parts=parts)
        out[f"plus {kind}"] = y, dict(invested=float(e.mean()), switches=float(np.abs(np.diff(e)).sum()))
    out["plus 25% gold"] = mix(x, gold_returns(d, first, last), GOLD), {}
    return out


def overfit(d):
    """Probability of backtest overfitting (Bailey et al. 2017): cut the design years into 16 blocks, pick the best
    backtest on every possible half, and count how often it lands in the worse half on the other eight blocks."""
    first, last = run.window(d, DESIGN)
    rf = np.array(d.rf[first + 1: last + 1])[:, None]
    mine = {k: v[0] for k, v in tries(d, first, last).items()}
    for r in json.loads((run.OUT / "round2_log.json").read_text()):       # the same results as when they were logged
        assert r["name"] not in mine or abs(stats.performance(mine[r["name"]], rf[:, 0])["sharpe"] - r["sharpe"]) < 1e-6, r["name"]
    ten = np.column_stack(list(mine.values())) - rf
    everything = np.column_stack([search(d.market, d.nifty, d.member, first, last)[0].cpu().numpy().T - rf, ten])
    k, out = list(mine).index(FROZEN), {}
    for name, m, column in (("the 144 tries of round 1", everything[:, :144], None), ("the ten tries of round 2", ten, k),
                            ("all 154 rule-based tries of both rounds", everything, 144 + k)):
        best = stats.pbo_cscv(m)
        out[name] = dict(pbo=best["pbo"], splits=best["n_splits"], variants=best["n_strategies"])
        if column is not None:
            held = stats.pbo_cscv(m, fixed=column)
            out[name].update(frozen_in_worse_half=held["pbo"], frozen_loses_money=held["prob_oos_loss"])
        print(name, {a: round(b, 3) for a, b in out[name].items()})
    run.save("round2_overfitting", out)


def design(d):
    first, last = run.window(d, DESIGN)
    spec = json.loads((run.OUT / "search.json").read_text())["chosen"]
    rows = [report(d, run.trade(d, *run.rule_orders(d, spec, first, last), last, spec)[0], first, last, "round 1 strategy")]
    every = tries(d, first, last)
    rows += [report(d, x, first, last, name, e) for name, (x, e) in every.items()]
    gold, market = gold_returns(d, first, last), np.array(d.bench[first + 1: last + 1])
    rows.append(report(d, market, first, last, "Nifty 500"))
    rows.append(report(d, mix(market, gold, 0.25), first, last, "Nifty 500 plus 25% gold"))
    rows.append(report(d, gold, first, last, "gold alone"))
    (run.OUT / "round2_log.json").write_text(json.dumps(rows, indent=1, default=float))


def luck(d, first, last, worlds, batch=4):
    """Information ratio of the frozen strategy on markets where returns cannot be predicted."""
    r, w = d.market.ret[0], d.member.float()
    mk = (r * w).sum(1) / w.sum(1).clamp(min=1)
    beta = ((r * mk[:, None]).mean(0) / mk.pow(2).mean()).clamp(0, 2.5)
    rng, out = torch.Generator().manual_seed(1997), []
    for _ in range(0, worlds, batch):
        m = synthetic_markets(d.market, d.member, beta, rng, batch)
        x = torch.as_tensor(blend(d, first, last, market=m)[0])
        out += sharpe(x - equal_weight(m, d.member, first, last).cpu()).tolist()
    return out


def judge(d, span, gold, name, worlds):
    """Everything the protocol asks for, in one run."""
    first, last = run.window(d, span)
    s = slice(first + 1, last + 1)
    rf, market, gold = np.array(d.rf[s]), np.array(d.bench[s]), gold(d, first, last)
    universe = equal_weight(d.market, d.member, first, last)[0].cpu().numpy()
    design = np.load(run.OUT / "search_design.npz")["daily"]
    trial = design.mean(1) / design.std(1, ddof=1)
    log = [r["name"] for r in json.loads((run.OUT / "round2_log.json").read_text())]
    tried = 148 + sum(n.startswith(("four", "the same", "plus")) for n in log)
    bar = stats.expected_max_sharpe(trial.var(ddof=1), tried)
    spec = json.loads((run.OUT / "search.json").read_text())["chosen"]
    x, extra = blend(d, first, last)
    old, old_extra = run.trade(d, *run.rule_orders(d, spec, first, last), last, spec)
    curves = {"round 2": x, "round 2 with 25% gold": mix(x, gold, GOLD), "round 1": old, "universe": universe,
              "market": market, "market with 25% gold": mix(market, gold, GOLD), "gold": gold}
    rows = {k: report(d, v, first, last, k, dict(dsr=stats.probabilistic_sharpe(v - rf, bar), ir_universe=float(sharpe(torch.as_tensor(v - universe))),
                                                 **{"round 2": extra, "round 1": old_extra}.get(k, {}))) for k, v in curves.items()}
    for k, c in (("double costs", replace(Costs(), stt=0.002, stamp=0.0003, half_spread=0.001, impact=2.0)), ("0.5% brokerage", replace(Costs(), brokerage=0.005))):
        rows[k] = report(d, *(lambda y, e: (y, first, last, k, e))(*blend(d, first, last, costs=c)))
    books_ = ledger(d, span, name)
    fake = luck(d, first, last, worlds)
    p = run.p_value(fake, rows["round 2"]["ir_universe"])
    mine, theirs, held = rows["round 2"], rows["market"], books_["round 2"]
    tests = {"Sharpe above the market": mine["sharpe"] > theirs["sharpe"], "four-factor alpha t above 2": mine["alpha_t"] > 2,
             "whole-process p below 5%": p < 0.05, "deflated Sharpe above 0.95": mine["dsr"] > 0.95}
    targets = {"best five stocks below 20% of the gain": held["best5"] < 0.20, "ahead of all stocks without the best year": held["lead_without_best_year"] > 0,
               "worst fall at most two thirds of the market's": rows["round 2 with 25% gold"]["max_dd"] >= theirs["max_dd"] * 2 / 3,
               "after tax, ahead of the index after tax": held["after_tax"] > books_["market"]["after_tax"],
               "Sharpe above the market with Rs 100 crore": held["sharpe_1e+09"] > theirs["sharpe"], "flat fees below 1% with Rs 1 lakh": held["flat_fees_1e+05"] < 0.01}
    print(f"p-value {p:.3f} ({worlds} synthetic markets), {tried} tries, Sharpe expected from luck {bar * 252 ** 0.5:.2f}")
    print({k: bool(v) for k, v in tests.items()}, {k: bool(v) for k, v in targets.items()}, sep="\n")
    years = d.dates[s].astype("datetime64[Y]").astype(int) + 1970
    yearly = {int(y): {k: float(np.prod(1 + v[years == y]) - 1) for k, v in curves.items()} for y in np.unique(years)}
    np.savez_compressed(run.OUT / f"{name}_curves.npz", dates=d.dates[s], **curves)
    run.save(name, dict(opened=str(date.today()), commit=run.git("rev-parse", "HEAD"), rows=rows, tests={k: bool(v) for k, v in tests.items()},
                        targets={k: bool(v) for k, v in targets.items()}, p_value=p, tries=tried, sharpe_from_luck=bar * 252 ** 0.5, synthetic=fake, yearly=yearly))


def rehearse():
    judge(load(best_device()), DESIGN, gold_returns, "round2_rehearsal", 8)


def exam():
    """The one-time test. It does not run twice, and only on committed code."""
    if (run.OUT / "round2_exam.json").exists():
        sys.exit("The exam has already been opened; see results/round2_exam.json.")
    if run.git("status", "--porcelain", "--", "alphaquality", "research", "docs", "results"):
        sys.exit("Commit the design first, so that the record shows it was fixed before the test.")
    judge(load(best_device(), folder=PANEL_EARLY, index=False), EXAM, gold_in_rupees, "round2_exam", 200)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("design", "ledger", "overfit"):
        {"design": design, "ledger": ledger, "overfit": overfit}[stage](load(best_device()))
    else:
        {"rehearse": rehearse, "exam": exam}[stage]()
