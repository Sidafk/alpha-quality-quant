"""Batched long-only backtester.

One call simulates W markets x C strategies side by side as (W, C, N) tensors,
on a GPU or a CPU. W is 1 for real data and larger for synthetic markets.

Timing: decide at the close of day t using data up to t, trade at day t+1's
average price, hold to the next decision. Orders in stocks locked at a circuit
limit do not fill. Positions that keep their rank are left alone, so the
portfolio only trades when the signal says so.
"""
from dataclasses import dataclass

import torch

from .costs import Costs


@dataclass
class Market:
    """Arrays are (W, T, N) for returns, (T, N) for everything trading-related."""
    pre: torch.Tensor        # last close to today's average price
    post: torch.Tensor       # average price to close
    buy_ok: torch.Tensor
    sell_ok: torch.Tensor
    vol: torch.Tensor        # daily volatility known at the close of each day
    adv: torch.Tensor        # median daily traded value known at the close of each day

    @property
    def ret(self):
        return (1 + self.pre) * (1 + self.post) - 1


def simulate(m, order, count, days, end, n, band, costs=Costs(), capital=1e7, depth=None):
    """Run C strategies in each of W markets.

    order, count   (W, S, K, N) and (W, S, K): stocks best-first per signal and decision day
    days           K decision days (indices), evenly spaced; the last holding period stops at `end`
    n, band        lists of (signal, holdings, sell_rank) handled as `n` = [(s, n)], `band` = [sell_rank]

    Returns daily net returns (W, C, D), and per-decision turnover and cost.
    """
    dev, dtype = m.pre.device, m.pre.dtype
    W, N = m.pre.shape[0], m.pre.shape[-1]
    sig = torch.tensor([s for s, _ in n], device=dev)
    size = torch.tensor([k for _, k in n], device=dev)
    sell_rank = torch.tensor(band, device=dev)
    C = len(n)
    depth = min(N, depth or int(sell_rank.max()) + int(size.max()))
    place = torch.arange(depth, device=dev)
    pos = torch.zeros(W, C, N, device=dev, dtype=dtype)     # value of each holding
    cash = torch.ones(W, C, device=dev, dtype=dtype)
    curve, turn, paid = [], [], []
    ret = m.ret

    for k, t in enumerate(days):
        stop = min(days[k + 1] if k + 1 < len(days) else end, end)
        top = order[:, sig, k, :depth]                                   # (W, C, depth)
        valid = place < count[:, sig, k].unsqueeze(-1)
        held = pos.gather(-1, top) > 0
        stay = held & valid & (place < sell_rank[:, None])
        slots = (size - stay.sum(-1)).clamp(min=0)
        fresh = valid & ~held
        pick = fresh & (fresh.cumsum(-1) <= slots.unsqueeze(-1))
        keep = torch.zeros_like(pos, dtype=torch.bool).scatter(-1, top, stay)
        want = torch.zeros_like(keep).scatter(-1, top, pick)

        # next day: move to the average price, then trade
        pos = pos * (1 + m.pre[:, None, t + 1])
        equity = pos.sum(-1) + cash
        start = equity
        out = torch.where(~keep & m.sell_ok[t + 1], pos, 0.0)
        slot = equity / size
        trim = torch.where(keep & m.sell_ok[t + 1], pos - 1.5 * slot.unsqueeze(-1), 0.0).clamp(min=0)
        out = out + trim * (1 / 3)                                       # cut runaway winners back
        rate = m.vol[t] / m.adv[t].clamp(min=1).sqrt() * costs.impact
        cost_s = out * costs.sell + rate * (capital ** 0.5) * out ** 1.5
        cost_s = cost_s + (out > 0) * (costs.dp_charge / capital)
        cost_s = torch.minimum(cost_s, out)                              # a sale cannot cost more than it brings in
        pos = pos - out
        cash = cash + (out - cost_s).sum(-1)

        go = want & m.buy_ok[t + 1]
        each = torch.minimum(slot, cash.clamp(min=0) / go.sum(-1).clamp(min=1)).unsqueeze(-1)
        spend = go * each
        impact = rate * (capital * spend).sqrt()
        got = spend / (1 + costs.buy + impact)
        pos = pos + got
        cash = cash - spend.sum(-1)
        turn.append((out.sum(-1) + got.sum(-1)) / (2 * start))
        paid.append((cost_s.sum(-1) + (spend - got).sum(-1)) / start)

        # hold to the next decision; values only need one matrix product per block
        pos = pos * (1 + m.post[:, None, t + 1])
        first = pos.sum(-1) + cash
        rest = ret[:, t + 2: stop + 1]
        if rest.shape[1]:
            growth = (1 + rest).cumprod(1)
            path = torch.einsum("wcn,wdn->wcd", pos, growth) + cash.unsqueeze(-1)
            curve.append(torch.cat([first.unsqueeze(-1), path], -1))
            pos = pos * growth[:, -1:, :]
        else:
            curve.append(first.unsqueeze(-1))
    eq = torch.cat(curve, -1)
    daily = eq / torch.cat([torch.ones_like(eq[..., :1]), eq[..., :-1]], -1).clamp(min=1e-12) - 1
    if not torch.isfinite(daily).all():
        raise FloatingPointError("the simulation produced undefined returns")
    return daily, torch.stack(turn, -1), torch.stack(paid, -1)


def volatility_scaled(daily, target=0.15, window=126, every=21, cost=0.0022):
    """Cut exposure when the strategy's own recent volatility is above target.

    Barroso and Santa-Clara (2015), long only: exposure never exceeds 100% and
    the uninvested part earns nothing.
    """
    T = daily.shape[-1]
    out = daily.clone()
    level = torch.ones_like(daily[..., 0])
    for s in range(0, T, every):
        new = level
        if s >= window:
            vol = daily[..., s - window:s].std(-1) * 252 ** 0.5
            new = (target / vol.clamp(min=1e-6)).clamp(max=1.0)
        out[..., s:s + every] = daily[..., s:s + every] * new.unsqueeze(-1)
        out[..., s] -= (new - level).abs() * cost
        level = new
    return out
