import pytest
import torch

from alphaquality.costs import FREE, Costs
from alphaquality.engine import Market, simulate


def market(pre, post, W=1, buy_ok=None, sell_ok=None):
    pre, post = torch.tensor(pre, dtype=torch.float64), torch.tensor(post, dtype=torch.float64)
    T, N = pre.shape
    yes = torch.ones(T, N, dtype=torch.bool)
    return Market(pre.expand(W, T, N), post.expand(W, T, N), yes if buy_ok is None else buy_ok,
                  yes if sell_ok is None else sell_ok, torch.full((T, N), 0.02, dtype=torch.float64),
                  torch.full((T, N), 1e9, dtype=torch.float64))


def orders(rows):
    o = torch.tensor(rows)[None, None]
    return o, torch.full(o.shape[:3], o.shape[-1])


def test_buys_next_day_at_average_price_not_at_the_signal_close():
    m = market([[0, 0], [0.10, 0], [0.05, 0]], [[0, 0], [0.02, 0], [0, 0]])
    o, c = orders([[0, 1]])
    daily, _, _ = simulate(m, o, c, [0], 2, [(0, 1)], [1], FREE)
    # the 10% move before the fill is missed; only the 2% after it is earned, then 5%
    assert daily[0, 0].tolist() == pytest.approx([0.02, 0.05])


def test_band_keeps_a_holding_that_slips_but_not_one_that_falls_out():
    m = market([[0.0] * 3] * 7, [[0.0] * 3] * 7)
    o, c = orders([[0, 1, 2], [1, 0, 2], [1, 2, 0]])
    _, turn, _ = simulate(m, o, c, [0, 2, 4], 6, [(0, 1), (0, 1)], [1, 2], FREE)
    assert turn[0, 0].tolist() == pytest.approx([0.5, 1.0, 0.0])   # no band: trades at once
    assert turn[0, 1].tolist() == pytest.approx([0.5, 0.0, 1.0])   # band of 2: waits until rank 3


def test_locked_stocks_do_not_fill():
    m = market([[0.0, 0.0]] * 5, [[0.0, 0.0], [0.05, 0.0], [0.0, 0.0], [-0.1, 0.0], [0.0, 0.0]],
               buy_ok=torch.tensor([[True, True], [False, True], [True, True], [True, True], [True, True]]))
    o, c = orders([[0, 1], [0, 1]])
    daily, turn, _ = simulate(m, o, c, [0, 2], 4, [(0, 1)], [1], FREE)
    assert turn[0, 0, 0] == 0 and daily[0, 0, 0] == 0              # locked on day 1, so no gain
    assert daily[0, 0, 2] == pytest.approx(-0.1)                   # filled on day 3


def test_round_trip_costs_match_the_schedule():
    k = Costs(impact=0, dp_charge=0)
    m = market([[0.0, 0.0]] * 5, [[0.0, 0.0]] * 5)
    o, c = orders([[0, 1], [1, 0]])
    daily, _, _ = simulate(m, o, c, [0, 2], 4, [(0, 1)], [1], k)
    end = float((1 + daily[0, 0]).prod())
    assert end == pytest.approx((1 - k.sell) / (1 + k.buy) ** 2, rel=1e-9)
    assert k.buy + k.sell == pytest.approx(0.00322, abs=2e-5)


def test_strategies_and_markets_in_a_batch_do_not_affect_each_other():
    torch.manual_seed(0)
    pre, post = (torch.randn(2, 40, 12, 2, dtype=torch.float64) * 0.01)[..., 0]
    a = market(pre.tolist(), post.tolist())
    big = Market(torch.stack([a.pre[0], a.pre[0].flip(0)]), torch.stack([a.post[0], a.post[0].flip(0)]),
                 a.buy_ok, a.sell_ok, a.vol, a.adv)
    o = torch.stack([torch.stack([torch.randperm(12) for _ in range(7)]) for _ in range(4)]).view(2, 2, 7, 12)
    c = torch.full((2, 2, 7), 12)
    days = list(range(0, 35, 5))
    both, _, _ = simulate(big, o, c, days, 39, [(0, 3), (1, 4)], [6, 4])
    alone, _, _ = simulate(a, o[:1, 1:], c[:1, 1:], days, 39, [(0, 4)], [4], depth=10)
    assert torch.allclose(both[0, 1], alone[0, 0])


def test_leaving_a_stock_that_stopped_trading_cannot_cost_more_than_it_is_worth():
    T, N = 12, 3
    flat, ok = torch.zeros(1, T, N), torch.ones(T, N, dtype=torch.bool)
    adv = torch.full((T, N), 1e9)
    adv[5:, 0] = 0.0                                             # nobody trades stock 0 any more
    m = Market(flat, flat.clone(), ok, ok, torch.full((T, N), 0.06), adv)
    days = [1, 6]
    order = torch.tensor([[0, 1, 2], [1, 2, 0]])[None, None]     # buy stock 0, then swap it for stock 1
    daily, _, _ = simulate(m, order, torch.full((1, 1, 2), 3), days, T - 1, [(0, 1)], [1])
    assert (daily > -1.0001).all() and torch.isfinite(daily).all()
