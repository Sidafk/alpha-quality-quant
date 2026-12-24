"""Signals, computed on whichever device the inputs live on.

All functions take returns shaped (..., T, N) and a market return (..., T), and
give one row per requested day using data up to and including that day.
"""
import torch
import torch.nn.functional as F

YEAR, MONTH = 252, 21
V8_LOOKBACK, V8_SMOOTH, V8_GATE, V8_GATE_DAYS = 21, 48, -0.05, 10
TINY, FLOOR = 1e-10, 1e-4   # same zero-volatility handling as the original score


def regression_scores(ret, mkt, days, length, skip=0, chunk=24):
    """Alpha over downside, and over total, residual volatility.

    The regression runs over `length` returns ending `skip` days before each day.
    Downside volatility is the original Alpha Quality denominator; total
    volatility gives the residual momentum of Blitz, Huij and Martens.
    """
    down, total = [], []
    for block in torch.as_tensor(days).split(chunk):
        idx = block[:, None] - skip - torch.arange(length - 1, -1, -1)
        idx = idx.to(ret.device)
        y = ret[..., idx, :]                       # (..., days, length, N)
        x = mkt[..., idx].unsqueeze(-1)
        xd = x - x.mean(-2, keepdim=True)
        ym = y.mean(-2, keepdim=True)
        beta = (xd * (y - ym)).sum(-2, keepdim=True) / (xd ** 2).sum(-2, keepdim=True)
        alpha = ym - beta * x.mean(-2, keepdim=True)
        e = y - alpha - beta * x
        a = alpha.squeeze(-2)
        d = e.clamp(max=0).std(-2, correction=0)
        s = e.std(-2, correction=0)
        down.append(a / torch.where(d > TINY, d, FLOOR))
        total.append(a / torch.where(s > TINY, s, FLOOR))
    return torch.cat(down, -2), torch.cat(total, -2)


def v8_score(ret, mkt, days, lookback=V8_LOOKBACK, smooth=V8_SMOOTH):
    """The original score: a short regression, averaged over the last `smooth` days."""
    days = torch.as_tensor(days)
    lo, hi = int(days.min()) - smooth + 1, int(days.max())
    raw, _ = regression_scores(ret, mkt, torch.arange(lo, hi + 1), lookback, chunk=128)
    # a windowed mean, not a difference of running sums: one undefined day must not spoil later ones
    mean = F.avg_pool2d(raw.unsqueeze(-3), (smooth, 1), stride=1).squeeze(-3)
    return mean[..., (days - days.min()).to(ret.device), :]


def compound(ret, days, length, skip=0):
    """Total return over `length` days ending `skip` days before each day."""
    c = torch.cat([torch.zeros_like(ret[..., :1, :]), torch.log1p(ret).cumsum(-2)], -2)
    k = (torch.as_tensor(days) - skip + 1).to(ret.device)
    return torch.expm1(c[..., k, :] - c[..., k - length, :])


def ranking(score, eligible):
    """Order stocks best first; ineligible ones sort last. Returns (order, count)."""
    ok = eligible & torch.isfinite(score)
    order = torch.where(ok, score, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    return order, ok.sum(-1)
