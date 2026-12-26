"""The statistics page, on cases worked out by hand."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))
import tearsheet


def test_longest_time_below_a_peak():
    days = np.datetime64("2020-01-01") + np.arange(7)
    assert tearsheet.under_water(np.array([1, 2, 1, 1.5, 2.5, 2.4, 2.6]), days) == (3, "2020-01-02", "2020-01-05")


def test_alpha_beta_and_theta_of_a_known_mix():
    rng, dates = np.random.default_rng(0), np.datetime64("2015-01-01") + np.arange(1000)
    m, rf = rng.normal(0.0005, 0.01, 1000), np.full(1000, 0.0002)
    x = rf + 0.5 * (m - rf) + 0.0003                             # half in the market, plus 0.03% a day
    s = tearsheet.risk(x, m, rf, dates, np.datetime64("2014-12-31"))
    assert (s["beta"], s["alpha"], s["correlation"]) == pytest.approx((0.5, 0.0003 * 252, 1.0))
    assert s["treynor"] == pytest.approx((x - rf).mean() * 252 / 0.5)
    assert tearsheet.greeks(x, m, rf, dates)["theta_a_day"] == pytest.approx(0.0003 + 0.5 * 0.0002)


def test_rolling_sharpe_waits_for_full_windows():
    dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-07-01"))
    x = np.random.default_rng(1).normal(0.001, 0.01, len(dates))
    table = tearsheet.rolling(x, np.zeros(len(x)), dates)
    assert table["2020-02"][1] is None and table["2020-03"][1] == pytest.approx(tearsheet.sharpe(x[:91]))
    assert table["2020-06"][2] == pytest.approx(tearsheet.sharpe(x)) and table["2020-06"][3] is None
