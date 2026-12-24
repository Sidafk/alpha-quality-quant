import numpy as np
import pandas as pd

import alpha_score as A


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    bench = rng.normal(0.0005, 0.01, n)
    stock = 0.002 + 1.3 * bench + rng.normal(0, 0.012, n)
    return pd.DataFrame({"S.NS": stock, "^NSEI": bench}, index=idx)


def test_window_score_recovers_alpha_over_downside_vol():
    r = synthetic()
    s, b = r["S.NS"].to_numpy(), r["^NSEI"].to_numpy()
    beta, alpha = np.polyfit(b, s, 1)
    resid = s - (alpha + beta * b)
    assert np.isclose(A.window_score(s, b), alpha / np.std(np.minimum(resid, 0)))


def test_vectorised_rolling_matches_per_window_polyfit_with_gaps():
    r = synthetic()
    r.iloc[[30, 31, 90], 0] = np.nan          # stock suspended some days
    raw = A.rolling_raw_scores(r["S.NS"], r["^NSEI"])
    aligned = r.dropna()
    for i in range(A.LOOKBACK_DAYS - 1, len(aligned)):
        w = aligned.iloc[i - A.LOOKBACK_DAYS + 1:i + 1]
        assert np.isclose(raw.loc[aligned.index[i]], A.window_score(w["S.NS"], w["^NSEI"]))


def test_smoothed_needs_full_window_and_is_trailing_mean():
    r = synthetic()
    sm = A.smoothed_scores(r)["S.NS"]
    raw = A.rolling_raw_scores(r["S.NS"], r["^NSEI"])
    first = sm.first_valid_index()
    assert first == raw.index[A.SMOOTHING_WINDOW - 1]
    assert np.isclose(sm.iloc[-1], raw.iloc[-A.SMOOTHING_WINDOW:].mean())


def test_zero_downside_uses_floor_denominator():
    b = np.linspace(-0.01, 0.01, 21)
    s = 0.001 + 2 * b                          # perfect fit, no negative residuals
    assert np.isclose(A.window_score(s, b), 0.001 / A.ZERO_VOL_DENOM)


def test_pick_applies_gate_then_ranks():
    scores = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0, "D": np.nan})
    mom = pd.Series({"A": -0.06, "B": 0.01, "C": -0.049, "D": 0.5})
    assert A.pick(scores, mom) == ["B", "C"]
