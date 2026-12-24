import numpy as np

from alphaquality.stats import pbo_cscv


def test_a_strategy_held_in_every_split():
    noise = np.random.default_rng(3).normal(0, 0.01, (1600, 20))
    noise[:, 4] += 0.004                                   # one variant is truly better, one truly worse
    noise[:, 9] -= 0.004
    assert pbo_cscv(noise, 8, fixed=4)["pbo"] == 0
    assert pbo_cscv(noise, 8, fixed=9)["pbo"] == 1
    assert pbo_cscv(noise, 8)["pbo"] == 0                  # and picking the best backtest finds the good one


def test_picking_the_best_of_pure_luck_is_a_coin_flip():
    share = [pbo_cscv(np.random.default_rng(k).normal(0, 0.01, (800, 30)), 8)["pbo"] for k in range(30)]
    assert 0.35 < np.mean(share) < 0.65
