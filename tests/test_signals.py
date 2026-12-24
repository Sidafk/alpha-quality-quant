import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from alphaquality.signals import compound, ranking, regression_scores, v8_score

sys.path.insert(0, str(next(Path(__file__).resolve().parents[1].glob("*/src/alpha_score.py")).parent))
from alpha_score import window_score  # noqa: E402  the original V8 definition


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    mkt = rng.normal(0, 0.01, 400)
    return 0.8 * mkt[:, None] + rng.normal(0.0005, 0.02, (400, 6)), mkt


def test_matches_the_original_score(data):
    ret, mkt = data
    got = v8_score(torch.tensor(ret), torch.tensor(mkt), [200, 399])
    want = [[np.mean([window_score(ret[t - k - 20:t - k + 1, j], mkt[t - k - 20:t - k + 1]) for k in range(48)])
             for j in range(6)] for t in (200, 399)]
    assert np.allclose(got.numpy(), want)


def test_no_signal_reads_the_future(data):
    ret, mkt = (torch.tensor(x) for x in data)
    later, late_mkt = ret.clone(), mkt.clone()
    later[301:], late_mkt[301:] = 9.0, 9.0
    for f in (lambda r, m: v8_score(r, m, [300]), lambda r, m: regression_scores(r, m, [300], 231, 21)[1],
              lambda r, m: compound(r, [300], 231, 21)):
        assert torch.allclose(f(ret, mkt), f(later, late_mkt))


def test_skip_leaves_out_the_latest_month(data):
    ret, _ = data
    want = np.prod(1 + ret[300 - 21 - 230:300 - 21 + 1], 0) - 1
    assert np.allclose(compound(torch.tensor(ret), [300], 231, 21)[0], want)


def test_ranking_puts_ineligible_last():
    order, count = ranking(torch.tensor([1.0, 3.0, float("nan"), 2.0]), torch.tensor([True, True, True, False]))
    assert order[:2].tolist() == [1, 0] and int(count) == 2


def test_a_flat_stretch_in_the_index_only_affects_windows_that_contain_it():
    g = torch.Generator().manual_seed(3)
    ret, mkt = torch.randn(400, 5, generator=g) * 0.01, torch.randn(400, generator=g) * 0.01
    broken = mkt.clone()
    broken[100:140] = 0.0
    days = [250, 300, 399]
    torch.testing.assert_close(v8_score(ret, broken, days), v8_score(ret, mkt, days))
