"""Learned rankings: ridge, a feed-forward net, and a transformer with attention across stocks.

Every network for every test year and random seed trains at the same time, as one
batched tensor program, which is what makes yearly refitting cheap on a small GPU.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .signals import compound, ranking, regression_scores, v8_score

# Fixed before any result was seen, and not tuned.
HORIZON, WEEK, WIDTH, HEADS, SEEDS, EPOCHS, LR, DECAY, RIDGE = 21, 5, 32, 2, 5, 25, 2e-3, 1e-4, 1e-2
AT_ONCE = 20            # networks in the GPU's memory at a time: this only changes the rounding of the result


def features(d, days):
    """(K, N, F) price-and-volume features known at the close of each decision day."""
    m, t = d.market, torch.as_tensor(days)
    ret = m.ret[0].cpu()
    nifty, r = d.nifty[0].cpu(), pd.DataFrame(ret.numpy())
    down, total = regression_scores(ret, nifty, t, 231, 21)
    roll = lambda x, w, f: getattr(pd.DataFrame(x).rolling(w, min_periods=w // 2), f)().to_numpy()[days]
    level = np.log1p(ret.numpy()).cumsum(0)
    pre, post, value = m.pre[0].cpu().numpy(), m.post[0].cpu().numpy(), d.value
    mk = nifty.numpy()[:, None]
    cov = roll(ret.numpy() * mk, 252, "mean") - roll(ret.numpy(), 252, "mean") * roll(np.repeat(mk, ret.shape[1], 1), 252, "mean")
    out = dict(
        v8=v8_score(ret, nifty, t), aq=down, residual=total,
        **{f"ret_{a}_{b}": compound(ret, t, a, b) for a, b in ((5, 0), (21, 0), (63, 0), (105, 21), (231, 21), (126, 126))},
        vol21=roll(ret, 21, "std"), vol63=roll(ret, 63, "std"), vol252=roll(ret, 252, "std"),
        beta=cov / np.maximum(pd.Series(nifty.numpy()).rolling(252, min_periods=126).var().to_numpy()[days][:, None], 1e-9),
        max21=roll(ret, 21, "max"), skew=roll(ret, 63, "skew"), high=level[days] - roll(level, 252, "max"),
        low=level[days] - roll(level, 252, "min"), size=m.adv.cpu().numpy()[days],
        activity=roll(value, 21, "mean") / np.maximum(roll(value, 126, "mean"), 1),
        illiquid=roll(np.abs(ret.numpy()) / np.maximum(value, 1e4), 63, "mean"),
        early=roll(pre, 21, "sum"), late=roll(post, 21, "sum"), idle=roll((ret.numpy() == 0).astype(float), 63, "mean"))
    return torch.stack([torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in out.values()], -1), list(out)


def ranks(x, mask):
    """Cross-sectional ranks scaled to [-0.5, 0.5]; missing values sit in the middle."""
    ok = mask & torch.isfinite(x)
    order = torch.where(ok, x, torch.inf).argsort(dim=-1, stable=True).argsort(dim=-1, stable=True).float()
    n = ok.sum(-1, keepdim=True).clamp(min=2)
    return torch.where(ok, order / (n - 1) - 0.5, 0.0)


def dataset(d, days):
    """Compact (K, S) blocks holding only the stocks in the universe on each day."""
    X, names = features(d, days)
    m = d.market
    member = d.member.cpu()[days]
    ret, post = m.ret[0].cpu(), m.post[0].cpu()
    c = torch.cat([torch.zeros(1, ret.shape[1]), torch.log1p(ret).cumsum(0)])
    T = ret.shape[0]
    t = torch.as_tensor(days)
    stop = (t + HORIZON + 1).clamp(max=T)
    y = c[stop] - c[(t + 2).clamp(max=T)] + torch.log1p(post[(t + 1).clamp(max=T - 1)])
    keep = member.float().argsort(dim=-1, descending=True, stable=True)[:, : int(member.sum(-1).max())]
    mask = member.gather(-1, keep)
    X = X.gather(1, keep.unsqueeze(-1).expand(-1, -1, X.shape[-1]))
    X = ranks(X.transpose(1, 2), mask.unsqueeze(1)).transpose(1, 2)
    return X, ranks(y.gather(-1, keep), mask), mask, keep, names


class Net(torch.nn.Module):
    """E independent networks evaluated together. `attend` lets stocks look at each other."""

    def __init__(self, E, n_in, attend):
        super().__init__()
        self.attend = attend
        shapes = dict(a=(n_in, WIDTH))
        shapes.update(dict(qkv=(WIDTH, 3 * WIDTH), mix=(WIDTH, WIDTH), f1=(WIDTH, 2 * WIDTH), f2=(2 * WIDTH, WIDTH))
                      if attend else dict(b=(WIDTH, WIDTH // 2)))
        self.w = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.randn(E, *s) / s[0] ** 0.5) for k, s in shapes.items()})
        self.c = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(E, 1, 1, s[1])) for k, s in shapes.items()})
        last = WIDTH if attend else WIDTH // 2
        self.w["out"] = torch.nn.Parameter(torch.randn(E, 1, 1, last) / last ** 0.5)

    def lin(self, k, x):
        return torch.einsum("ebsf,efd->ebsd", x, self.w[k]) + self.c[k]

    def forward(self, x, mask):
        E = self.w["a"].shape[0]
        h = F.silu(self.lin("a", x.expand(E, *x.shape)))
        if not self.attend:
            return (F.silu(self.lin("b", h)) * self.w["out"]).sum(-1)
        B, S = x.shape[:2]
        q, k, v = (z.reshape(E * B, S, HEADS, -1).transpose(1, 2)
                   for z in self.lin("qkv", F.layer_norm(h, (WIDTH,))).chunk(3, -1))
        see = mask.repeat(E, 1)[:, None, None, :]
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=see).transpose(1, 2).reshape(E, B, S, WIDTH)
        h = h + self.lin("mix", z)
        h = h + self.lin("f2", F.silu(self.lin("f1", F.layer_norm(h, (WIDTH,)))))
        return (h * self.w["out"]).sum(-1)


def ic(p, y, mask):
    """Correlation between prediction and target on each date."""
    n = mask.sum(-1, keepdim=True).clamp(min=1)
    p, y = ((z - (z * mask).sum(-1, keepdim=True) / n) * mask for z in (p, y))
    return (p * y).sum(-1) / (p.pow(2).sum(-1) * y.pow(2).sum(-1)).sqrt().clamp(min=1e-9)


def walk_forward(data, train, model, device, seed=0, batch=4, epochs=EPOCHS, nets=False):
    """Predictions (folds, K, S). `train` is (folds, K): the weekly dates each fold may learn from.
    With `nets`, the trained networks as well."""
    X, y, mask = (z.to(device) for z in data[:3])
    folds, K = train.shape
    if model == "ridge":
        out = []
        for f in range(folds):
            use = mask[train[f]]
            A, b = X[train[f]][use], y[train[f]][use]
            G = A.T @ A + RIDGE * len(A) * torch.eye(A.shape[1], device=device)
            out.append(X @ torch.linalg.solve(G.cpu(), (A.T @ b).cpu()).to(device))
        return torch.stack(out).cpu()
    torch.manual_seed(seed)
    fit, check = train.clone(), torch.zeros_like(train)
    for f in range(folds):                                  # the latest 15% decides when to stop
        idx = train[f].nonzero()[:, 0]
        cut = int(len(idx) * 0.85)
        fit[f, idx[cut - 5:]] = False                       # 5 weeks of gap: labels overlap
        check[f, idx[cut:]] = True
    pool = fit.any(0).nonzero()[:, 0]
    fit, check = (z.repeat_interleave(SEEDS, 0).to(device) for z in (fit, check))
    net = Net(folds * SEEDS, X.shape[-1], model == "transformer").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    for w in net.parameters():
        w.grad = torch.zeros_like(w)
    best, kept = torch.full((folds * SEEDS,), -9.0, device=device), [w.detach().clone() for w in net.parameters()]
    look, parts = check.any(0).nonzero()[:, 0], torch.arange(folds * SEEDS, device=device).split(AT_ONCE)

    def some(e, b):                                         # the networks e on the dates b
        mine = {k: w[int(e[0]): int(e[-1]) + 1] for k, w in net.named_parameters()}
        return torch.func.functional_call(net, mine, (X[b], mask[b]))

    def everyone(dates):
        return torch.cat([torch.cat([some(e, b) for b in dates.split(batch)], 1) for e in parts])

    for _ in range(epochs):
        for b in pool[torch.randperm(len(pool))].split(batch):
            b = b.to(device)
            opt.zero_grad(set_to_none=False)
            for e in parts:
                u = b[fit[e][:, b].any(0)]                  # leave out dates that none of these networks may learn from
                if len(u):
                    (-(ic(some(e, u), y[u], mask[u]) * fit[e][:, u]).sum() / batch).backward()
            opt.step()
        with torch.no_grad():
            p = everyone(look)
            score = (ic(p, y[look], mask[look]) * check[:, look]).sum(1) / check.sum(1)
            better = score > best
            best = torch.where(better, score, best)
            for w, k in zip(net.parameters(), kept):        # every network keeps the weights of its best epoch
                k.copy_(torch.where(better.view(-1, *[1] * (w.dim() - 1)), w, k))
    with torch.no_grad():
        for w, k in zip(net.parameters(), kept):
            w.copy_(k)
        p = everyone(torch.arange(K, device=device))
        z = torch.stack([ranks(k, mask) for k in p.view(folds, SEEDS, K, -1).unbind(1)], 1).mean(1).cpu()
    return (z, net) if nets else z                          # the average of the seeds' rankings


@torch.no_grad()
def predict(net, X, mask, fold, device, batch=32):
    """Rankings (K, S) by networks trained earlier; `fold` says whose five networks judge each date."""
    out = torch.zeros(mask.shape)
    for f in fold.unique().tolist():
        five = {k: w[f * SEEDS: (f + 1) * SEEDS] for k, w in net.named_parameters()}
        for b in (fold == f).nonzero()[:, 0].split(batch):
            seen = mask[b].to(device)
            p = torch.func.functional_call(net, five, (X[b].to(device), seen))
            out[b] = torch.stack([ranks(k, seen) for k in p]).mean(0).cpu()
    return out


def schedule(d, years, step, since="2011-02-01"):
    """Decision days, all dates needed, and which weekly dates, from `since` on, each yearly refit may learn from."""
    starts = [d.day(f"{y}-01-01") - 1 for y in years]                  # last session before each test year
    end = int(np.searchsorted(d.dates, np.datetime64(f"{years[-1] + 1}-01-01"))) - 1
    trade = range(starts[0], end, step)
    weekly = range(d.day(since), starts[-1] - HORIZON - 1, WEEK)
    days = torch.tensor(sorted({*trade, *weekly}))
    usable = torch.isin(days, torch.tensor(weekly))
    train = torch.stack([usable & (days + HORIZON + 1 < s) for s in starts])   # labels end before the test year
    return torch.tensor(trade), days, train, torch.tensor(starts), end


def yearly_rankings(d, model, years, step, since="2011-02-01", nets=None):
    """Refit once a year on the past only and rank the universe on every decision day.

    Trained networks are put into the list `nets` when it is empty, and used as they are when it is not.
    """
    trade, days, train, starts, end = schedule(d, years, step, since)
    device, fold = d.market.pre.device, torch.bucketize(trade, starts, right=True) - 1
    if nets:
        X, y, mask, keep, _ = dataset(d, trade.tolist())
        p = predict(nets[0], X, mask, fold, device)
    else:
        data, row = dataset(d, days.tolist()), torch.searchsorted(days, trade)
        pred = walk_forward(data, train, model, device, nets=nets is not None)
        if nets is not None:
            nets.append(pred[1])
            pred = pred[0]
        p, y, mask, keep = pred[fold, row], data[1][row], data[2][row], data[3][row]
    full = torch.full((len(trade), d.member.shape[1]), float("nan")).scatter(1, keep, torch.where(mask, p, float("nan")))
    order, count = ranking(full, torch.ones_like(full, dtype=torch.bool))
    seen = trade + HORIZON + 1 <= end                                  # dates whose outcome is known
    return trade.tolist(), order.to(device), count.to(device), end, ic(p, y, mask)[seen]
