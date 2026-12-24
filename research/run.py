"""Run the protocol in docs/PROTOCOL.md, one stage at a time.

    python research/run.py original      Stage 1: V8 as published
    python research/run.py search        Stage 2: 144 rule-based variants, design sample only
    python research/run.py learn         Stage 3: learned versions, design years only
    python research/run.py audit         Stage 4: the whole search on synthetic markets
    python research/run.py holdout       the one-time test of the frozen design
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alphaquality import stats  # noqa: E402
from alphaquality.costs import FREE, Costs  # noqa: E402
from alphaquality.engine import simulate  # noqa: E402
from alphaquality.prepare import best_device, load  # noqa: E402
from alphaquality.search import SPECS, equal_weight, plateau, search, sharpe, synthetic_markets  # noqa: E402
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
    rf = torch.as_tensor(d.rf[first + 1:end + 1], dtype=daily.dtype, device=daily.device)
    sr = sharpe(daily, rf)
    smooth = plateau(sr)
    best, peak = int(smooth.argmax()), int(sr.argmax())
    x = daily.cpu().numpy()
    print("chosen by plateau rule:", SPECS[best], f"own Sharpe {float(sr[best]):.2f}, neighbourhood {float(smooth[best]):.2f}")
    print("highest single result :", SPECS[peak], f"{float(sr[peak]):.2f}")
    for name in ("v8", "aq_12_1", "residual_12_1", "momentum_12_1"):
        k = [i for i, s in enumerate(SPECS) if s["signal"] == name]
        print(f"  {name:<14} mean Sharpe over its 36 variants {float(sr[k].mean()):.2f}")
    rows = [summarise(d, x[best], first, end, "chosen"),
            summarise(d, equal_weight(d.market, d.member, first, end)[0].cpu().numpy(), first, end, "equal-weight universe"),
            summarise(d, d.bench[first + 1:end + 1], first, end, "Nifty 500 total return")]
    pbo = stats.pbo_cscv(x.T - d.rf[first + 1:end + 1, None])
    pbo = pbo["pbo"] if isinstance(pbo, dict) else getattr(pbo, "pbo", pbo[0] if isinstance(pbo, tuple) else pbo)
    print(f"  probability of backtest overfitting {float(pbo):.2f}")
    np.savez_compressed(OUT / "search_design.npz", daily=x.astype(np.float32))
    save("search", dict(chosen=SPECS[best], index=best, sharpe=sr.tolist(), plateau=smooth.tolist(), specs=SPECS, rows=rows, pbo=float(pbo)))


STAGES = {"original": original, "search": stage2}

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
