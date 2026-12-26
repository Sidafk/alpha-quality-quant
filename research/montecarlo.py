"""Monte Carlo: random stock pickers that follow every rule of the frozen round 2 strategy.

    python research/montecarlo.py exam       # January 1997 to June 2011
    python research/montecarlo.py design     # July 2011 to December 2026

Each picker holds 50 of the same stocks in four parts, sells below rank 100, pays the same costs and trades as much as the
strategy. Only its ranking is drawn by lot. The rule for reading the result is in docs/PROTOCOL_ROUND2.md.
"""
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

import round2
import run
from alphaquality import prepare
from alphaquality.engine import simulate

DRAWS, BATCH, DEPTH = 10000, 250, 150


def lots(d, grid, draws, memory, g):
    """Rankings by lot, best first: (draws, dates, 150). A stock's score keeps `memory` of itself over 20 sessions."""
    who, keep = d.member[grid], memory ** 0.25
    score, out = torch.randn(draws, who.shape[1], generator=g, device=who.device), []
    for j in range(len(grid)):
        if j:
            score = keep * score + (1 - keep ** 2) ** 0.5 * torch.randn(score.shape, generator=g, device=who.device)
        out.append(torch.where(who[j], score, -torch.inf).topk(DEPTH, -1).indices)
    return torch.stack(out, 1)


def follow(d, first, last, order, count):
    """Daily returns (S, days) and yearly turnover (S) of S rankings given every five sessions, traded like round2.blend."""
    S, level, moved = len(order), 0.0, 0.0
    for k in range(4):
        days = [first] + [t for t in (u - 5 * k for u in range(first + (20 if k else 0), last + 20, 20)) if first < t < last]
        j = torch.tensor([(t - first) // 5 for t in days], device=order.device)
        x, turn, _ = simulate(d.market, order[None][:, :, j], count[j].expand(1, S, -1), days, last, [(s, 50) for s in range(S)], [100] * S, capital=1e7 / 4)
        level, moved = level + (1 + x[0].double()).cumprod(-1) / 4, moved + turn[0].sum(-1) / 4
    level = torch.cat([torch.ones_like(level[:, :1]), level], 1)
    return level[:, 1:] / level[:, :-1] - 1, moved / ((last - first) / 252)


def measure(x, rf):
    """Sharpe ratio and yearly return of every row."""
    e = x - rf
    return e.mean(-1) / e.std(-1) * 252 ** 0.5, (1 + x).log().sum(-1).mul(252 / x.shape[-1]).exp() - 1


def same_turnover(d, first, last, grid, count, target, g):
    """The memory at which random pickers trade as much as the strategy, by bisection."""
    low, high = 0.5, 0.9999
    for _ in range(9):
        middle = 1 - ((1 - low) * (1 - high)) ** 0.5
        busy = float(follow(d, first, last, lots(d, grid, 16, middle, g), count)[1].mean())
        low, high = (middle, high) if busy > target else (low, middle)
    return 1 - ((1 - low) * (1 - high)) ** 0.5


def pickers(d, span, name, draws=DRAWS):
    first, last = run.window(d, span)
    grid, dev, t0 = list(range(first, last, 5)), d.member.device, time.time()
    count, g, rf = d.member[grid].sum(-1), torch.Generator(dev).manual_seed(11), torch.tensor(np.array(d.rf[first + 1: last + 1]), device=dev)
    model, info = round2.blend(d, first, last)
    memory = same_turnover(d, first, last, grid, count, float(info["turnover"]), g)
    print(f"{name}: the strategy turns over {float(info['turnover']):.2f}x a year, memory {memory:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    windows = {span[0][:4] + " to " + span[1][:4]: 0}
    if name == "design":
        windows["last five years"] = d.day("2021-12-24") - first
    got, busy = {w: [] for w in windows}, []
    for done in range(0, draws, BATCH):
        x, turn = follow(d, first, last, lots(d, grid, min(BATCH, draws - done), memory, g), count)
        busy.append(turn)
        for w, s in windows.items():
            got[w].append(torch.stack(measure(x[:, s:], rf[s:])).cpu())
        if done // BATCH in (0, 9):
            print(f"  {done + BATCH} pickers  [{time.time() - t0:.0f}s]", flush=True)
    out = dict(draws=draws, memory=memory, turnover=float(info["turnover"]), pickers_turnover=float(torch.cat(busy).mean()), windows={})
    for w, s in windows.items():
        sharpe, cagr = torch.cat(got[w], 1).double().numpy()
        ours = [float(v) for v in measure(torch.tensor(np.array(model), device=dev).double()[None, s:], rf[s:])]
        edges = np.linspace(min(sharpe.min(), ours[0]) - 0.02, max(sharpe.max(), ours[0]) + 0.02, 41)
        out["windows"][w] = dict(sharpe=ours[0], cagr=ours[1], as_good_sharpe=int((sharpe >= ours[0]).sum()), as_good_cagr=int((cagr >= ours[1]).sum()),
                                 p=(1 + int((sharpe >= ours[0]).sum())) / (draws + 1), pickers_sharpe=np.quantile(sharpe, (0.05, 0.5, 0.95, 1)).tolist(),
                                 pickers_cagr=np.quantile(cagr, (0.05, 0.5, 0.95, 1)).tolist(), edges=edges.tolist(), counts=np.histogram(sharpe, edges)[0].tolist())
        print(w, {k: ([round(z, 3) for z in v] if isinstance(v, list) else round(v, 5)) for k, v in out["windows"][w].items() if k not in ("edges", "counts")}, flush=True)
    print(f"pickers turn over {out['pickers_turnover']:.2f}x  finished [{time.time() - t0:.0f}s]", flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    if len(sys.argv) > 2:                                         # data prepared on another machine
        z = torch.load(sys.argv[2], map_location=prepare.best_device(), weights_only=False)
        data = SimpleNamespace(**z["d"], day=lambda t: int(np.searchsorted(z["d"]["dates"], np.datetime64(t, "D"))))
    else:
        data = prepare.load(prepare.best_device(), **(dict(folder=round2.PANEL_EARLY, index=False) if which == "exam" else {}))
    run.save(f"montecarlo_{which}", pickers(data, {"design": round2.DESIGN, "exam": round2.EXAM}[which], which))
