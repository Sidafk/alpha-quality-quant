"""The Stage 2 search. The same code runs on real data and on synthetic markets."""
from itertools import product

import torch

from .costs import FREE, Costs
from .engine import Market, simulate, volatility_scaled
from .signals import MONTH, YEAR, compound, ranking, regression_scores, v8_score

SIGNALS = ("v8", "aq_12_1", "residual_12_1", "momentum_12_1")
HOLDINGS, BANDS, STEPS, SCALED = (20, 30, 50), (1, 2, 3), (5, 21), (False, True)
SHAPE = (len(SIGNALS), len(HOLDINGS), len(BANDS), len(STEPS), len(SCALED))
SPECS = [dict(signal=s, holdings=n, band=b, step=h, scaled=v)
         for s, n, b, h, v in product(SIGNALS, HOLDINGS, BANDS, STEPS, SCALED)]


def scores(ret, nifty, days):
    """(W, S, K, N) scores for the four signals on the decision days."""
    down, total = regression_scores(ret, nifty, days, YEAR - MONTH, MONTH)
    return torch.stack([v8_score(ret, nifty, days), down, total, compound(ret, days, YEAR - MONTH, MONTH)], 1)


def search(m, nifty, member, first, end, costs=Costs(), capital=1e7):
    """Daily net returns of all 144 variants, shaped (W, 144, D). `first` is the first decision day."""
    W, D = m.pre.shape[0], end - first
    out = torch.empty((W, *SHAPE, D), device=m.pre.device, dtype=m.pre.dtype)
    combos = list(product(range(len(SIGNALS)), HOLDINGS, BANDS))
    ret = m.ret
    for i, step in enumerate(STEPS):
        days = list(range(first, end, step))
        s = scores(ret, nifty.expand(W, -1), days)
        order, count = ranking(s, member[days])
        daily, _, _ = simulate(m, order[..., :200], count, days, end, [(a, n) for a, n, _ in combos],
                               [b * n for _, n, b in combos], costs, capital)
        block = daily.view(W, len(SIGNALS), len(HOLDINGS), len(BANDS), D)
        out[:, :, :, :, i, 0] = block
        out[:, :, :, :, i, 1] = volatility_scaled(block)
    return out.view(W, len(SPECS), D)


def equal_weight(m, member, first, end, step=MONTH):
    """Hold every stock in the universe, refreshed monthly, before costs."""
    days = list(range(first, end, step))
    k = int(member[days].sum(-1).max())
    order, count = ranking(torch.zeros(member.shape[-1], device=member.device).expand(len(days), -1), member[days])
    W = m.pre.shape[0]
    order, count = (x[None, None].expand(W, 1, *x.shape) for x in (order, count))
    daily, _, _ = simulate(m, order, count, days, end, [(0, k)], [k], FREE, depth=k)
    return daily[:, 0]


def sharpe(daily, rf=0.0):
    x = daily - rf
    return x.mean(-1) / x.std(-1) * 252 ** 0.5


def plateau(score):
    """Average each variant with its direct neighbours, so an isolated peak cannot win."""
    g = score.view(*score.shape[:-1], *SHAPE)
    total, n = g.clone(), torch.ones_like(g)
    for ax in (-4, -3, -2, -1):                       # signals have no order, so no neighbours
        size = g.shape[ax]
        a, b = g.narrow(ax, 0, size - 1), g.narrow(ax, 1, size - 1)
        total.narrow(ax, 1, size - 1).add_(a)
        total.narrow(ax, 0, size - 1).add_(b)
        n.narrow(ax, 1, size - 1).add_(1)
        n.narrow(ax, 0, size - 1).add_(1)
    return (total / n).view(score.shape)


def synthetic_markets(m, member, beta, rng, count):
    """Markets with no predictability: on random days, flip the sign of every stock's
    market-adjusted return. One coin per day for all stocks keeps their correlations."""
    w = member.to(m.pre.dtype)
    w = torch.cat([w[:1], w[:-1]]) / w.sum(-1, keepdim=True).clamp(min=1)
    coin = torch.randint(0, 2, (count, m.pre.shape[1], 1), generator=rng, device="cpu").to(m.pre) * 2 - 1

    def flip(x):
        common = beta * (x * w).sum(-1, keepdim=True)
        return (common + coin * (x - common)).clamp(min=-0.6)

    return Market(flip(m.pre), flip(m.post), m.buy_ok, m.sell_ok, m.vol, m.adv)
