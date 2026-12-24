import numpy as np
import pandas as pd
import pytest

import overfitting as O


def noise(T=2000, N=40, seed=0):
    return np.random.default_rng(seed).normal(0, 0.01, (T, N))


def test_pure_noise_gives_pbo_near_half():
    res = O.pbo_cscv(noise(), n_blocks=10)
    assert 0.3 < res["pbo"] < 0.7
    assert res["n_splits"] == 252          # C(10, 5)


def test_one_real_edge_gives_low_pbo():
    R = noise()
    R[:, 7] += 0.002                       # Sharpe ~3 a year, every block
    res = O.pbo_cscv(R, n_blocks=10)
    assert res["pbo"] < 0.05
    assert res["prob_oos_loss"] < 0.05


def test_performance_that_reverses_gives_high_pbo():
    # every variant nets to zero over the full sample, so the IS winner
    # must be an OOS loser: the textbook overfit case
    R = noise()
    R = R - R.mean(0)
    res = O.pbo_cscv(R, n_blocks=10)
    assert res["pbo"] > 0.9
    assert res["degradation"] < 0


def test_selected_rank_hand_example():
    # 2 blocks: split A = block 0 IS. Strategy 0 best IS, worst OOS.
    R = np.array([[0.02, 0.01, 0.00],
                  [0.03, 0.00, 0.01],
                  [-0.02, 0.01, 0.00],
                  [-0.03, 0.00, 0.01]])
    res = O.pbo_cscv(R, n_blocks=2)
    # IS block 0 -> selects col 0 (OOS worst, rank 1/4); IS block 1 -> selects
    # col 1 or 2 (equal Sharpe); both splits rank at or below the median
    assert res["n_splits"] == 2
    assert res["logits"][0] == pytest.approx(np.log(0.25 / 0.75))


def test_nan_rejected():
    R = noise(T=100, N=3)
    R[5, 1] = np.nan
    with pytest.raises(ValueError):
        O.pbo_cscv(R, n_blocks=4)


def test_expected_max_sharpe_grows_with_trials():
    a, b, c = (O.expected_max_sharpe(0.01, n) for n in (10, 100, 1000))
    assert 0 < a < b < c


def test_dsr_falls_as_trials_rise():
    R = pd.DataFrame(noise(N=20))
    R[0] += 0.0008
    few = O.deflated_sharpe(R, 0, n_trials=2)
    many = O.deflated_sharpe(R, 0, n_trials=1000)
    assert many["dsr"] < few["dsr"] <= few["psr_vs_zero"]


def test_psr_of_strong_series_is_near_one():
    r = np.random.default_rng(1).normal(0.003, 0.01, 1500)
    assert O.probabilistic_sharpe(r) > 0.999


def test_effective_trials_bounds():
    base = np.random.default_rng(2).normal(0, 0.01, (500, 1))
    same = np.repeat(base, 10, axis=1)
    assert O.effective_trials(same) == pytest.approx(1.0)
    assert O.effective_trials(noise(T=5000, N=10)) == pytest.approx(10, abs=0.5)


def test_matches_naive_implementation():
    """Block-sum shortcut vs recomputing every Sharpe from raw rows."""
    from itertools import combinations
    rng = np.random.default_rng(5)
    R = rng.normal(0.0002, 0.01, (803, 12)) + rng.normal(0, 0.0005, 12)  # uneven T
    nb = 8
    edges = np.linspace(0, len(R), nb + 1).astype(int)
    blocks = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]
    logits = []
    for c in combinations(range(nb), nb // 2):
        is_rows = np.concatenate([blocks[i] for i in c])
        oos_rows = np.setdiff1d(np.arange(len(R)), is_rows)
        sr = lambda X: X.mean(0) / X.std(0)
        a, b = sr(R[is_rows]), sr(R[oos_rows])
        best = a.argmax()
        w = (1 + (b < b[best]).sum()) / (R.shape[1] + 1)
        logits.append(np.log(w / (1 - w)))
    res = O.pbo_cscv(R, n_blocks=nb)
    np.testing.assert_allclose(res["logits"], logits)
    assert res["pbo"] == pytest.approx(np.mean(np.array(logits) <= 0))
