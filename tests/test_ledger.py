import numpy as np
import pytest
import torch

from alphaquality.costs import Costs
from alphaquality.engine import Market, simulate
from alphaquality.ledger import LONG, SHORT, Arrays, owed, replay


def market(T=420, N=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda s: (torch.randn(1, T, N, generator=g, dtype=torch.float64) * s + 0.0004).clamp(-0.2, 0.2)
    ok = lambda p: torch.rand(T, N, generator=g) > p
    return Market(r(0.012), r(0.016), ok(0.03), ok(0.03), torch.full((T, N), 0.03, dtype=torch.float64),
                  torch.rand(T, N, generator=g, dtype=torch.float64) * 1e8 + 1e6)


def orders(T, N, days, seed=2):
    g = torch.Generator().manual_seed(seed)
    level = torch.randn(N, generator=g).cumsum(0) * 0
    out = []
    for _ in days:
        level = 0.9 * level + torch.randn(N, generator=g)
        out.append(level.argsort(descending=True))
    return torch.stack(out)


def test_agrees_with_the_tensor_engine():
    m, days = market(), list(range(5, 400, 5))
    order = orders(420, 40, days)
    count = torch.full((1, 1, len(days)), 40)
    daily, _, paid = simulate(m, order[None, None], count, days, 419, [(0, 6)], [12])
    dates = np.datetime64("2015-01-01") + np.arange(420)
    book = [(t, o.tolist()) for t, o in zip(days, order)]
    r = replay(Arrays(m), dates, [book], 419, 6, 12)
    assert np.abs(r.daily - daily[0, 0].numpy()).max() < 1e-9
    assert r.fees == pytest.approx(float(paid.sum()), rel=1e-3)
    assert sum(r.gain.values()) == pytest.approx(r.daily.sum(), abs=1e-9)


def test_order_log_explains_the_cash():
    days = list(range(5, 400, 5))
    book = [(t, o.tolist()) for t, o in zip(days, orders(420, 40, days))]
    r = replay(Arrays(market()), np.datetime64("2015-01-01") + np.arange(420), [book], 419, 6, 12)
    cash = 1 - sum(value if kind == 1 else cost - value for _, _, _, kind, value, cost in r.orders)
    assert cash == pytest.approx(np.prod(1 + r.daily) * (1 - sum(r.holdings.values())), abs=1e-9)
    assert sum(kind == -1 for _, _, _, kind, _, _ in r.orders) == len(r.trades)


def test_whole_shares():
    m, days, dates = Arrays(market()), list(range(5, 400, 5)), np.datetime64("2015-01-01") + np.arange(420)
    book = [(t, o.tolist()) for t, o in zip(days, orders(420, 40, days))]
    run = lambda prices: replay(m, dates, [book], 419, 6, 12, capital=1e5, prices=prices)
    prices = np.random.default_rng(3).uniform(500, 40000, (420, 40))
    bought = [((value - cost) * 1e5 / prices[day, i], prices[day - 1, i]) for day, _, i, kind, value, cost in run(prices).orders if kind == 1]
    shares, price = np.array(bought).T
    assert len(shares) > 50 and np.abs(shares - shares.round()).max() < 1e-9 and shares.min() > 0.999
    assert price.max() < 1.5 * 1e5 * np.cumprod(1 + run(prices).daily).max() / 6           # dear shares are passed over
    assert np.abs(run(np.full((420, 40), 0.01)).daily - run(None).daily).max() < 1e-5      # tiny shares are like fractions


def test_losses_offset_gains_as_the_law_allows():
    assert owed(100, 100) == (pytest.approx(100 * SHORT + 100 * LONG), 0, 0)
    assert owed(-60, 100) == (pytest.approx(40 * LONG), 0, 0)          # short losses offset long gains
    assert owed(100, -60) == (pytest.approx(100 * SHORT), 0, -60)      # long losses wait for long gains
    assert owed(-60, -10) == (0, -60, -10)


@pytest.mark.parametrize("held, rate", [(200, SHORT), (500, LONG)])
def test_tax_on_a_single_holding(held, rate):
    T = held + 3
    z = torch.zeros(1, T, 1, dtype=torch.float64)
    up = z.clone()
    up[0, 2] = 0.5                                                     # one stock that rises by half
    m = Market(up, z, *(torch.ones(T, 1, dtype=bool),) * 2, *(torch.ones(T, 1, dtype=torch.float64),) * 2)
    free = Costs(**{k: 0.0 for k in Costs.__dataclass_fields__})
    dates = np.datetime64("2015-04-01") + np.arange(T)
    r = replay(Arrays(m), dates, [[(0, [0])]], T - 1, 1, 1, costs=free, tax=True)
    assert np.prod(1 + r.daily) == pytest.approx(1.5 - 0.5 * rate)
