"""Round 1's transformer on years it has never seen: is its heavy trading worth the cost and the risk?
The rules are in docs/PROTOCOL_ROUND2.md.

    python research/transformer.py rehearse   # 2020 to 2026, where the answer is known
    python research/transformer.py exam       # January 2000 to June 2011: runs once
"""
import gc
import json
import sys
import time
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import torch

import round2
import run
from alphaquality import learn, stats
from alphaquality.costs import FREE, Costs
from alphaquality.data.early import PANEL_EARLY
from alphaquality.learn import SEEDS, yearly_rankings
from alphaquality.ledger import Arrays, replay, taxed_once
from alphaquality.prepare import best_device, load
from alphaquality.search import equal_weight, sharpe, synthetic_markets

TRIES = 158                             # of both rounds; the transformer is one of them
CASES = {"after costs": {}, "before costs": dict(costs=FREE),
         "double costs": dict(costs=replace(Costs(), stt=0.002, stamp=0.0003, half_spread=0.001, impact=2.0)),
         "0.5% brokerage": dict(costs=replace(Costs(), brokerage=0.005)),
         "Rs 10 lakh": dict(capital=1e6), "Rs 10 crore": dict(capital=1e8), "Rs 100 crore": dict(capital=1e9)}


def free(x=None):
    """Hand unused GPU memory back: on a laptop it is the same memory that everything else runs in."""
    gc.collect()
    if torch.xpu.is_available():
        torch.xpu.empty_cache()
    return x


def luck(d, years, since, spec, nets, worlds, begin):
    """Information ratio of the trained networks on markets where returns cannot be predicted."""
    r, w = d.market.ret[0], d.member.float()
    mk = (r * w).sum(1) / w.sum(1).clamp(min=1)
    beta = ((r * mk[:, None]).mean(0) / mk.pow(2).mean()).clamp(0, 2.5)
    rng, out = torch.Generator().manual_seed(2000), []
    for _ in range(worlds):
        free()
        fake = SimpleNamespace(**{**vars(d), "market": synthetic_markets(d.market, d.member, beta, rng, 1)})
        days, order, count, end, _ = yearly_rankings(fake, "transformer", years, spec["step"], since, nets)
        x = run.trade(fake, days, order, count, end, spec)[0]
        out.append(float(sharpe(torch.as_tensor(x - equal_weight(fake.market, d.member, begin, end)[0, days[0] - begin:].cpu().numpy()))))
        if len(out) % 10 == 0:
            print(f"  {len(out)} synthetic markets: best information ratio {max(out):.2f}, median {np.median(out):.2f}", flush=True)
    return out


def judge(d, years, since, begin, name, worlds):
    """The transformer next to the round 2 strategy: same days, same costs, same taxes."""
    spec, t0 = json.loads((run.OUT / "search.json").read_text())["chosen"], time.time()
    kept = run.ROOT / "data" / f"{name}_networks.pt"       # training takes long: a crash later on must not repeat it
    nets = [torch.load(kept, map_location=d.market.pre.device, weights_only=False)] if kept.exists() else []
    days, order, count, end, ic = free(yearly_rankings(d, "transformer", years, spec["step"], since, nets))
    torch.save(nets[0], kept)
    print(f"{len(years)} yearly refits of {SEEDS} networks: {time.time() - t0:.0f}s on {d.market.pre.device}", flush=True)
    again = free(yearly_rankings(d, "transformer", years, spec["step"], since, nets)[1])
    print(f"kept networks give the same rankings: {float((again == order).float().mean()):.2%}", flush=True)
    first, n, sell = days[0], spec["holdings"], spec["holdings"] * spec["band"]
    begin = d.day(begin) - 1                        # round 2 is one continuous portfolio, read from `first` on
    s, past = slice(first + 1, end + 1), first - begin
    rf, market = np.array(d.rf[s]), np.array(d.bench[s])
    universe = equal_weight(d.market, d.member, begin, end)[0].cpu().numpy()[past:]
    x, extra = run.trade(d, days, order, count, end, spec)
    learned = {k: free(run.trade(d, days, order, count, end, spec, **kw)[0]) for k, kw in CASES.items()}
    frozen = {k: free(round2.blend(d, begin, end, **kw)[0][past:]) for k, kw in CASES.items()}
    m = Arrays(d.market)
    mine = [[(t, o[:min(int(c), sell + n)].tolist()) for t, o, c in zip(days, order.cpu(), count.cpu())]]
    theirs = free(round2.books(d, begin, end))
    for k, tax in (("ledger", False), ("after tax", True)):
        learned[k] = replay(m, d.dates, mine, end, n, sell, tax=tax).daily
        frozen[k] = replay(m, d.dates, theirs, end, 50, 100, tax=tax).daily[past:]
    old = free(run.trade(d, *run.rule_orders(d, spec, begin, end), end, spec, since=first)[0])

    design = np.load(run.OUT / "search_design.npz")["daily"]
    bar = stats.expected_max_sharpe((design.mean(1) / design.std(1, ddof=1)).var(ddof=1), TRIES)
    rows = {}
    for who, curves in (("transformer", learned), ("round 2", frozen)):
        for k, y in curves.items():
            rows[f"{who}, {k}"] = round2.report(d, y, first, end, f"{who}, {k}", dict(dsr=stats.probabilistic_sharpe(y - rf, bar)))
    for k, y in (("round 1 rule", old), ("all stocks", universe), ("market", market)):
        rows[k] = round2.report(d, y, first, end, k)
    rows["market"]["after_tax"] = taxed_once(market)
    a, b = (lambda k: rows[f"transformer, {k}"]), (lambda k: rows[f"round 2, {k}"])
    a("after costs").update(extra, ic=float(ic.mean()), ic_t=float(stats.newey_west(ic, lags=8)[1][0]),
                            ir_universe=float(sharpe(torch.as_tensor(x - universe))))
    gap = stats.newey_west(learned["after costs"] - frozen["after costs"])
    edge = {"Sharpe above the market": a("after costs")["sharpe"] > rows["market"]["sharpe"],
            "four-factor alpha t above 2": a("after costs")["alpha_t"] > 2, "deflated Sharpe above 0.95": a("after costs")["dsr"] > 0.95}
    worth = {"risk: higher Sharpe than round 2 after costs": a("after costs")["sharpe"] > b("after costs")["sharpe"],
             "risk: worst fall no deeper than round 2": a("after costs")["max_dd"] >= b("after costs")["max_dd"],
             "price: higher return than round 2 after costs and tax": a("after tax")["cagr"] > b("after tax")["cagr"],
             "price: higher Sharpe than round 2 with double costs": a("double costs")["sharpe"] > b("double costs")["sharpe"]}
    edge, worth = ({k: bool(v) for k, v in z.items()} for z in (edge, worth))
    year = d.dates[s].astype("datetime64[Y]").astype(int) + 1970
    grow = lambda y, q: float(np.prod(1 + y[year == q]) - 1)
    yearly = {int(q): {k: grow(y, q) for k, y in (("transformer", learned["after costs"]), ("round 2", frozen["after costs"]), ("market", market))}
              for q in np.unique(year)}
    out = dict(opened=str(date.today()), commit=run.git("rev-parse", "HEAD"), first=str(d.dates[first + 1]), last=str(d.dates[end]), rows=rows, edge=edge,
               worth=worth, difference=dict(a_year=float(gap[0][0] * 252), t=float(gap[1][0])), tries=TRIES, yearly=yearly)
    np.savez_compressed(run.OUT / f"{name}_curves.npz", dates=d.dates[s], transformer=x, round2=frozen["after costs"], market=market, universe=universe)
    run.save(name, out)
    print(edge, worth, out["difference"], {q: [round(v, 2) for v in z.values()] for q, z in yearly.items()}, sep="\n", flush=True)
    fake = luck(d, years, since, spec, nets, worlds, begin)
    p = run.p_value(fake, a("after costs")["ir_universe"])
    out["edge"]["p below 5%"], out["p_value"], out["synthetic"] = bool(p < 0.05), p, fake
    run.save(name, out)
    print(f"p-value {p:.3f} on {worlds} synthetic markets; real information ratio {a('after costs')['ir_universe']:.2f}")


def rehearse():
    learn.AT_ONCE = 35                              # all networks together, as in round 1: must match it day by day
    judge(load(best_device()), range(2020, 2027), "2011-02-01", round2.DESIGN[0], "transformer_rehearsal", 3)


def exam():
    """The one-time test. It does not run twice, and only on committed code."""
    if (run.OUT / "transformer_exam.json").exists():
        sys.exit("The exam has already been opened; see results/transformer_exam.json.")
    if run.git("status", "--porcelain", "--", "alphaquality", "research", "docs", "results"):
        sys.exit("Commit the design first, so that the record shows it was fixed before the test.")
    judge(load(best_device(), folder=PANEL_EARLY, index=False), range(2000, 2012), "1995-12-01", round2.EXAM[0], "transformer_exam", 100)


if __name__ == "__main__":
    {"rehearse": rehearse, "exam": exam}[sys.argv[1]]()
