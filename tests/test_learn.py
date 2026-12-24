"""The learned models must see only the past, and must find a signal only when there is one."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from alphaquality import learn
from alphaquality.engine import Market


def fake_data(T=420, N=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    pre, post = (torch.randn(1, T, N, generator=g) * 0.01 for _ in range(2))
    ok = torch.ones(T, N, dtype=torch.bool)
    dates = pd.bdate_range("2010-06-01", periods=T).to_numpy().astype("datetime64[D]")
    value = torch.rand(T, N, generator=g).numpy() * 1e7
    m = Market(pre, post, ok, ok, torch.full((T, N), 0.02), torch.as_tensor(value))
    return SimpleNamespace(market=m, nifty=m.ret.mean(-1), member=ok, value=value, dates=dates,
                           day=lambda x: int(np.searchsorted(dates, np.datetime64(x, "D"))))


def test_features_do_not_change_when_the_future_does():
    d, day = fake_data(), 300
    before, names = learn.features(d, [day])
    d.market.pre[:, day + 1:] = 0.05
    d.market.post[:, day + 1:] = -0.04
    d.nifty[:, day + 1:] = 0.03
    d.value[day + 1:] = 1.0
    after, _ = learn.features(d, [day])
    assert before.shape[-1] == len(names) and torch.isfinite(before).all()
    torch.testing.assert_close(before, after)


def test_label_is_the_return_from_tomorrows_average_price_over_21_sessions():
    d, t = fake_data(), 300
    X, y, mask, keep, _ = learn.dataset(d, [t])
    r, post = d.market.ret[0], d.market.post[0]
    held = (1 + post[t + 1]) * (1 + r[t + 2: t + 22]).prod(0)
    assert mask.all() and (y[0].argsort() == held[keep[0]].argsort()).all()


def test_training_labels_end_before_the_test_year():
    d = fake_data(T=1500)
    trade, days, train, starts, end = learn.schedule(d, range(2014, 2016), 21)
    for f, s in enumerate(starts.tolist()):
        assert train[f].any() and int(days[train[f]].max()) + learn.HORIZON < s
    assert int(trade[0]) == int(starts[0]) and d.dates[int(trade[0]) + 1] >= np.datetime64("2014-01-01")
    assert set(trade.tolist()) <= set(days.tolist())


def test_training_starts_where_it_is_told_to():
    d = fake_data(T=1500)
    for since in ("2011-02-01", "2012-06-01"):
        _, days, train, _, _ = learn.schedule(d, range(2014, 2016), 21, since)
        assert int(days[train[0]].min()) == d.day(since) and int(days[train[1]].min()) == d.day(since)


@pytest.mark.parametrize("model", ["ridge", "mlp", "transformer"])
def test_models_find_a_planted_signal_and_nothing_in_noise(model):
    g = torch.Generator().manual_seed(1)
    K, S = 90, 60
    X = learn.ranks(torch.randn(K, 5, S, generator=g), torch.ones(K, 1, S, dtype=torch.bool)).transpose(1, 2)
    mask = torch.ones(K, S, dtype=torch.bool)
    noise = torch.randn(K, S, generator=g)
    train = (torch.arange(K) < 70)[None]
    found = {}
    for name, target in (("signal", X[..., 0] - X[..., 1] + 0.5 * noise), ("noise", noise)):
        p = learn.walk_forward((X, learn.ranks(target, mask), mask), train, model, "cpu", epochs=12)[0]
        found[name] = float(learn.ic(p, learn.ranks(target, mask), mask)[70:].mean())
    assert found["signal"] > 0.4 and abs(found["noise"]) < 0.1


def test_kept_networks_give_the_same_rankings_again():
    d, nets = fake_data(T=900, N=40), []
    a = learn.yearly_rankings(d, "transformer", range(2012, 2014), 21, nets=nets)
    b = learn.yearly_rankings(d, "transformer", range(2012, 2014), 21, nets=nets)
    assert len(nets) == 1 and a[0] == b[0] and torch.equal(a[2], b[2])
    assert (a[1] == b[1]).float().mean() > 0.99            # rounding may swap a near-tie
