"""Run the protocol in docs/PROTOCOL.md, one stage at a time.

    python research/run.py original      Stage 1: V8 as published
    python research/run.py search        Stage 2: 144 rule-based variants, design sample only
    python research/run.py learn         Stage 3: learned versions, design years only
    python research/run.py audit         Stage 4: the whole search on synthetic markets
    python research/run.py rehearse      the holdout code, tried out on 2017 to 2019
    python research/run.py holdout       the one-time test of the frozen design
"""
import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alphaquality import stats  # noqa: E402
from alphaquality.costs import FREE, Costs  # noqa: E402
from alphaquality.engine import simulate, volatility_scaled  # noqa: E402
from alphaquality.prepare import best_device, load  # noqa: E402
from alphaquality.search import SIGNALS, SPECS, equal_weight, plateau, scores, search, sharpe, synthetic_markets  # noqa: E402
from alphaquality.signals import V8_GATE, V8_GATE_DAYS, compound, ranking, v8_score  # noqa: E402

OUT = ROOT / "results"
DESIGN = ("2011-07-01", "2019-12-31")
HOLDOUT = ("2020-01-01", "2026-12-24")


def window(d, span):
    """(first decision day, last day): the first trade falls on the first session of the span."""
    return d.day(span[0]) - 1, int(np.searchsorted(d.dates, np.datetime64(span[1]), "right")) - 1


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def summarise(d, daily, first, end, label, extra=None):
    s = slice(first + 1, end + 1)
    row = dict(name=label, **stats.performance(daily, d.rf[s], d.bench[s]), **(extra or {}))
    print("  {name:<42} CAGR {cagr:7.2%}  Sharpe {sharpe:5.2f}  max DD {max_dd:7.1%}  IR {ir:5.2f}".format(**row)
          + (f"  turnover/yr {row['turnover']:5.1f}x  cost/yr {row['cost']:6.2%}" if "turnover" in row else ""), flush=True)
    return row


def original(d):
    """V8 on the point-in-time midcap band, and on today's midcaps projected backwards."""
    ret, dev = d.market.ret, d.market.pre.device
    band = (d.rank >= 101) & (d.rank <= 250)
    today = band[-1].expand_as(band) & (d.traded.cumsum(0) >= 80)
    rows, curves = [], {}
    for span_name, span in (("design", DESIGN), ("holdout", HOLDOUT), ("full", (DESIGN[0], HOLDOUT[1]))):
        first, end = window(d, span)
        days = list(range(first, end))
        s = v8_score(ret, d.nifty, days)[0]
        gate = compound(ret, days, V8_GATE_DAYS)[0] > V8_GATE
        years = (end - first) / 252
        print(span_name)
        for uni_name, uni in (("today's midcaps", today), ("point-in-time", band)):
            order, count = ranking(s, uni[days] & gate)
            for cost_name, c in (("before costs", FREE), ("net", Costs())):
                daily, turn, paid = simulate(d.market, order[None, None, :, :8], count[None, None], days, end,
                                             [(0, 2)], [2], c)
                x = daily[0, 0].cpu().numpy()
                rows.append(summarise(d, x, first, end, f"V8, {uni_name}, {cost_name}",
                                      dict(sample=span_name, turnover=float(turn.sum() / years), cost=float(paid.sum() / years))))
                if span_name == "full":
                    curves[f"v8|{uni_name}|{cost_name}"] = x
            ew = equal_weight(d.market, uni, first, end)[0].cpu().numpy()
            rows.append(summarise(d, ew, first, end, f"Equal weight, {uni_name}", dict(sample=span_name)))
            if span_name == "full":
                curves[f"ew|{uni_name}"] = ew
        rows.append(summarise(d, d.bench[first + 1:end + 1], first, end, "Nifty 500 total return", dict(sample=span_name)))
    np.savez_compressed(OUT / "original_curves.npz", dates=d.dates[first + 1:end + 1], bench=d.bench[first + 1:end + 1], **curves)
    save("original", rows)


def stage2(d):
    """Search on the design sample. The holdout is not touched."""
    first, end = window(d, DESIGN)
    daily = search(d.market, d.nifty, d.member, first, end)[0]
    rf = torch.as_tensor(np.array(d.rf[first + 1:end + 1]), dtype=daily.dtype, device=daily.device)
    sr = sharpe(daily, rf)
    smooth = plateau(sr)
    best, peak = int(smooth.argmax()), int(sr.argmax())
    x = daily.cpu().numpy()
    print("chosen by plateau rule:", SPECS[best], f"own Sharpe {float(sr[best]):.2f}, neighbourhood {float(smooth[best]):.2f}")
    print("highest single result :", SPECS[peak], f"{float(sr[peak]):.2f}")
    for name in ("v8", "aq_12_1", "residual_12_1", "momentum_12_1"):
        k = [i for i, s in enumerate(SPECS) if s["signal"] == name]
        print(f"  {name:<14} mean Sharpe over its 36 variants {float(sr[k].mean()):.2f}")
    ew = equal_weight(d.market, d.member, first, end)[0].cpu().numpy()
    rows = [summarise(d, x[best], first, end, "chosen", dict(ir_universe=float(sharpe(torch.as_tensor(x[best] - ew))))),
            summarise(d, ew, first, end, "equal-weight universe"),
            summarise(d, d.bench[first + 1:end + 1], first, end, "Nifty 500 total return")]
    pbo = stats.pbo_cscv(x.T - d.rf[first + 1:end + 1, None])
    pbo = pbo["pbo"] if isinstance(pbo, dict) else getattr(pbo, "pbo", pbo[0] if isinstance(pbo, tuple) else pbo)
    print(f"  probability of backtest overfitting {float(pbo):.2f}")
    np.savez_compressed(OUT / "search_design.npz", daily=x.astype(np.float32), universe=ew, dates=d.dates[first + 1:end + 1],
                        nifty500=d.bench[first + 1:end + 1])
    save("search", dict(chosen=SPECS[best], index=best, sharpe=sr.tolist(), plateau=smooth.tolist(), specs=SPECS, rows=rows, pbo=float(pbo)))


def trade(d, score_days, order, count, end, spec, capital=1e7, costs=Costs(), since=0):
    """Daily net returns from day `since` on, with yearly turnover and cost over the same days."""
    daily, turn, paid = simulate(d.market, order[None, None], count[None, None], score_days, end,
                                 [(0, spec["holdings"])], [spec["holdings"] * spec["band"]], costs, capital)
    since = max(since, score_days[0])
    years, k = (end - since) / 252, int(np.searchsorted(score_days, since))
    x = volatility_scaled(daily) if spec["scaled"] else daily
    return (x[0, 0, since - score_days[0]:].cpu().numpy(),
            dict(turnover=float(turn[..., k:].sum() / years), cost=float(paid[..., k:].sum() / years)))


def learn(d):
    """Learned versions on 2015 to 2019. Portfolio rules are copied from the Stage 2 winner."""
    from alphaquality.learn import yearly_rankings
    found = json.loads((OUT / "search.json").read_text())
    spec, rows, curves = found["chosen"], [], {}
    for model in ("ridge", "mlp", "transformer"):
        t0 = time.time()
        days, order, count, end, score = yearly_rankings(d, model, range(2015, 2020), spec["step"])
        curves[model], extra = trade(d, days, order, count, end, spec)
        rows.append(summarise(d, curves[model], days[0], end, model, dict(
            ic=float(score.mean()), ic_t=float(stats.newey_west(score, lags=8)[1][0]), **extra)))
        print(f"      rank IC {rows[-1]['ic']:.4f} (t {rows[-1]['ic_t']:.1f}), {time.time() - t0:.0f}s", flush=True)
    winner = max(rows, key=lambda r: r["sharpe"])["name"]
    first, _ = window(d, DESIGN)
    rule = np.load(OUT / "search_design.npz")["daily"][found["index"]][days[0] - first:]
    rows.append(summarise(d, rule, days[0], end, "rule-based winner, same years"))
    rows.append(summarise(d, equal_weight(d.market, d.member, days[0], end)[0].cpu().numpy(), days[0], end, "equal-weight universe"))
    print("goes to the holdout:", winner)
    np.savez_compressed(OUT / "learn_design.npz", rule=rule, **curves)
    save("learn", dict(winner=winner, rows=rows))


def audit(d, worlds=200, batch=4):
    """Repeat the whole Stage 2 process on markets with no predictability."""
    first, last = window(d, (DESIGN[0], HOLDOUT[1]))
    split = window(d, DESIGN)[1] - first
    r, w = d.market.ret[0], d.member.float()
    mk = (r * w).sum(1) / w.sum(1).clamp(min=1)
    beta = ((r * mk[:, None]).mean(0) / mk.pow(2).mean()).clamp(0, 2.5)
    rf = torch.as_tensor(np.array(d.rf[first + 1:last + 1]), dtype=torch.float32, device=r.device)
    rng, out, t0 = torch.Generator().manual_seed(2026), [], time.time()
    for _ in range(0, worlds, batch):
        m = synthetic_markets(d.market, d.member, beta, rng, batch)
        x = search(m, d.nifty, d.member, first, last)
        active = x - equal_weight(m, d.member, first, last)[:, None]
        measures = dict(design_sharpe=sharpe(x[..., :split], rf[:split]), design_ir=sharpe(active[..., :split]),
                        holdout_sharpe=sharpe(x[..., split:], rf[split:]), holdout_ir=sharpe(active[..., split:]))
        chosen = plateau(measures["design_sharpe"]).argmax(-1)
        for i, k in enumerate(chosen.tolist()):
            out.append(dict(choice=k, **{name: float(v[i, k]) for name, v in measures.items()}))
        save("audit", out)
        if len(out) % 20 == 0:
            print(f"  {len(out)} synthetic markets, {len(out) * len(SPECS) / (time.time() - t0):.0f} backtests per second", flush=True)
    real = json.loads((OUT / "search.json").read_text())["rows"][0]
    for name, value in (("design_sharpe", real["sharpe"]), ("design_ir", real["ir_universe"])):
        fake = np.array([o[name] for o in out])
        print(f"  {name}: real {value:.2f}; synthetic median {np.median(fake):.2f}, best {fake.max():.2f}; p = {p_value(fake, value):.3f}")


def p_value(fake, real):
    """Share of synthetic markets that match or beat the real result, counting the real one."""
    return (1 + int((np.asarray(fake) >= real).sum())) / (1 + len(fake))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def rule_orders(d, spec, first, last):
    days = list(range(first, last, spec["step"]))
    s = scores(d.market.ret, d.nifty, days)[0, SIGNALS.index(spec["signal"])]
    order, count = ranking(s, d.member[days])
    return days, order[:, :200], count


def four_factor(d, daily, first):
    """Annual alpha over the IIM Ahmedabad market, size, value and momentum factors, with its t-statistic."""
    f = d.factors.iloc[first + 1: first + 1 + len(daily)]
    X = f[["MF", "SMB", "HML", "WML"]].to_numpy()
    ok = np.isfinite(X).all(1)
    b, t = stats.newey_west((daily - f["RF"].to_numpy())[ok], X[ok])
    return dict(alpha=b[0] * 252, alpha_t=t[0], loadings=dict(zip(("MF", "SMB", "HML", "WML"), b[1:])),
                loadings_t=dict(zip(("MF", "SMB", "HML", "WML"), t[1:])), factor_days=int(ok.sum()))


def rehearse(d):
    """Run the holdout code on design years, so that a bug cannot spoil the real thing."""
    final_test(d, ("2011-07-01", "2016-12-31"), ("2017-01-01", "2019-12-31"), "rehearsal", "ridge")


def holdout(d):
    """The one-time test. The design must be committed first, and the test does not run twice."""
    if (OUT / "holdout.json").exists():
        sys.exit("The holdout has already been opened; see results/holdout.json. Running it again after "
                 "changing anything would turn it into a second design sample.")
    if git("status", "--porcelain", "--", "alphaquality", "research", "docs", "results"):
        sys.exit("Commit the design first, so that the record shows it was fixed before the test.")
    final_test(d, DESIGN, HOLDOUT, "holdout", json.loads((OUT / "learn.json").read_text())["winner"])


def final_test(d, design_span, test_span, name, learned):
    from alphaquality.learn import yearly_rankings
    found, fake = (json.loads((OUT / f"{n}.json").read_text()) for n in ("search", "audit"))
    spec, best = found["chosen"], found["index"]
    years = range(int(test_span[0][:4]), int(test_span[1][:4]) + 1)
    start, last = window(d, (design_span[0], test_span[1]))
    first = window(d, design_span)[1]                                # last session before the test
    split = first - start
    everything = search(d.market, d.nifty, d.member, start, last)[0].cpu().numpy()
    design = np.load(OUT / "search_design.npz")["daily"][:, :split]
    assert np.allclose(everything[:, :split - 21], design[:, :split - 21], atol=2e-5), "design results changed"
    ew = equal_weight(d.market, d.member, start, last)[0].cpu().numpy()[split:]
    days, order, count, end, ic = yearly_rankings(d, learned, years, spec["step"])
    model, extra = trade(d, days, order, count, end, spec)
    assert days[0] == first and len(model) == last - first

    rf, rows = d.rf[first + 1: last + 1], []
    trial_sr = (design - d.rf[start + 1: first + 1]).mean(1) / design.std(1, ddof=1)
    tried = len(SPECS) + 3 + 1                                       # rule variants, learned models, V8
    bar = stats.expected_max_sharpe(trial_sr.var(ddof=1), tried)
    curves = {"rule": everything[best, split:], "learned": model, "universe": ew, "nifty500": d.bench[first + 1: last + 1]}
    for label, x in curves.items():
        rows.append(summarise(d, x, first, last, label, dict(
            four_factor(d, x, first), dsr=stats.probabilistic_sharpe(x - rf, bar),
            ir_universe=float(sharpe(torch.as_tensor(x - ew))) if label != "universe" else 0.0)))
        print(f"      four-factor alpha {rows[-1]['alpha']:.1%} a year (t {rows[-1]['alpha_t']:.2f}), deflated Sharpe {rows[-1]['dsr']:.2f}")
    index = d.index["momentum30"][first + 1: last + 1]                # NSE publishes it from August 2020
    if np.isfinite(index).any():
        k = int(np.isfinite(index).argmax())
        for label, x in (("momentum30", index), ("rule, same days", curves["rule"])):
            rows.append(summarise(d, x[k:], first + k, last, label, dict(four_factor(d, x[k:], first + k), start=str(d.dates[first + 1 + k]))))
    rows[1].update(ic=float(ic.mean()), ic_t=float(stats.newey_west(ic, lags=8)[1][0]), **extra)
    p = p_value([o["holdout_ir"] for o in fake], rows[0]["ir_universe"])
    tests = {"Sharpe above the Nifty 500": bool(rows[0]["sharpe"] > rows[3]["sharpe"]), "four-factor alpha t above 2": bool(rows[0]["alpha_t"] > 2),
             "whole-process p below 5%": bool(p < 0.05), "deflated Sharpe above 0.95": bool(rows[0]["dsr"] > 0.95)}
    print(f"  whole-process p-value {p:.3f}; Sharpe expected from luck after {tried} tries {bar * 252 ** 0.5:.2f}")
    print("  rule-based strategy:", tests)

    # the same rule started on other dates: how much of the result is the luck of the calendar?
    calendar = []
    for shift in range(10):
        x, _ = trade(d, *rule_orders(d, spec, start + 11 * shift, last), last, spec, since=first)
        calendar.append({k: stats.performance(x, rf)[k] for k in ("cagr", "sharpe", "max_dd")})
    print("  rule started on ten different dates: Sharpe", sorted(round(c["sharpe"], 2) for c in calendar))
    orders = {"rule": rule_orders(d, spec, start, last), "learned": (days, order, count)}
    sensitivity = []
    for who, (dd, oo, cc) in orders.items():
        for label, capital, costs in [(f"Rs {c / 1e7:g} crore", c, Costs()) for c in (1e7, 1e8, 1e9, 1e10)] + [
                ("no costs", 1e7, FREE), ("double costs", 1e7, replace(Costs(), stt=0.002, stamp=0.0003, half_spread=0.001, impact=2.0))]:
            x, e = trade(d, dd, oo, cc, last, spec, capital, costs, since=first)
            sensitivity.append(summarise(d, x, first, last, f"{who}, {label}", dict(strategy=who, case=label, **e)))
    variants = sharpe(torch.as_tensor(everything[:, split:] - rf)).tolist()
    np.savez_compressed(OUT / f"{name}_curves.npz", dates=d.dates[first + 1: last + 1], **curves)
    save(name, dict(opened=str(date.today()), commit=git("rev-parse", "HEAD"), spec=spec, model=learned, rows=rows,
                         calendar=calendar, p_value=p, tries=tried, sharpe_from_luck=bar * 252 ** 0.5, tests=tests, sensitivity=sensitivity,
                         all_variants_sharpe=variants))


STAGES = {"original": original, "search": stage2, "learn": learn, "audit": audit, "rehearse": rehearse, "holdout": holdout}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    data = load(a.device or best_device())
    STAGES[a.stage](data)
    print(f"[{a.stage}: {time.time() - t0:.0f}s on {data.market.pre.device}]")
