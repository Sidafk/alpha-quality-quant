"""The random stock pickers."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from alphaquality import stats

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))
import montecarlo

GRID = list(range(0, 60, 5))


def test_lots_use_only_eligible_stocks_and_keep_their_memory():
    g = torch.Generator().manual_seed(0)
    some = SimpleNamespace(member=torch.rand(60, 400, generator=g) < 0.8)
    order = montecarlo.lots(some, GRID, 6, 0.9, g)
    assert some.member[GRID][None].expand(6, -1, -1).gather(-1, order).all()
    everyone = SimpleNamespace(member=torch.ones(60, 400, dtype=torch.bool))
    same, fresh = (montecarlo.lots(everyone, GRID, 6, memory, g) for memory in (1.0, 0.0))
    assert (same == same[:, :1]).all() and not (fresh[:, 0] == fresh[:, 1]).all()


def test_measure_agrees_with_the_statistics_module():
    x, rf = np.random.default_rng(0).normal(0.001, 0.01, (3, 500)), np.full(500, 0.0002)
    sharpe, cagr = montecarlo.measure(torch.tensor(x), torch.tensor(rf))
    for i in range(3):
        p = stats.performance(x[i], rf)
        assert (float(sharpe[i]), float(cagr[i])) == pytest.approx((p["sharpe"], p["cagr"]))
