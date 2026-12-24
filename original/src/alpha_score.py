"""The Alpha Quality score, in one place.

The live scanner (scanner_v8_final.py) and the backtests (research/) both
import from here, so what is researched is what is traded.

Score for one window of daily returns:
    stock = alpha + beta * bench + residual     (OLS)
    score = alpha / std(min(residual, 0))       (downside residual vol)
If the downside std is 0 (below 1e-10, i.e. float noise) the denominator
is 0.0001, as in the original.

V8 rule set:
    raw score    over the last LOOKBACK_DAYS aligned returns (stock and
                 benchmark both present), ending on the scoring day
    final score  mean of the last SMOOTHING_WINDOW raw scores
    gate         10-day price return must be > MOMENTUM_GATE_PCT
    picks        top TOP_N gate-passing stocks by final score
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

BENCHMARK = "^NSEI"
LOOKBACK_DAYS = 21
SMOOTHING_WINDOW = 48
MOMENTUM_GATE_PCT = -0.05
MOMENTUM_DAYS = 10
TOP_N = 2
ZERO_VOL_DENOM = 0.0001
ZERO_VOL_TOL = 1e-10  # below this the downside vol is float noise from an exact fit


def window_score(stock_ret, bench_ret):
    """Score for a single window. NaN if it cannot be computed."""
    s = np.asarray(stock_ret, dtype=float)
    b = np.asarray(bench_ret, dtype=float)
    if len(s) < 10 or len(s) != len(b):
        return np.nan
    try:
        beta, alpha = np.polyfit(b, s, 1)
    except (np.linalg.LinAlgError, ValueError):
        return np.nan
    resid = s - (alpha + beta * b)
    down_vol = np.std(np.minimum(resid, 0.0))
    return alpha / (down_vol if down_vol > ZERO_VOL_TOL else ZERO_VOL_DENOM)


def rolling_raw_scores(stock_ret, bench_ret, lookback=LOOKBACK_DAYS):
    """Raw score for every day, each over the `lookback` aligned returns ending that day.

    Equivalent to window_score on each window, but vectorised. Days where the
    stock or benchmark return is missing are skipped (windows count aligned
    days only, as the live scanner does). Returned on the aligned index.
    """
    aligned = pd.concat([stock_ret, bench_ret], axis=1).dropna()
    if len(aligned) < lookback:
        return pd.Series(dtype=float)
    S = sliding_window_view(aligned.iloc[:, 0].to_numpy(float), lookback)
    B = sliding_window_view(aligned.iloc[:, 1].to_numpy(float), lookback)
    bm, sm = B.mean(axis=1, keepdims=True), S.mean(axis=1, keepdims=True)
    var_b = ((B - bm) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = ((B - bm) * (S - sm)).sum(axis=1) / var_b
    alpha = sm[:, 0] - beta * bm[:, 0]
    resid = S - (alpha[:, None] + beta[:, None] * B)
    down_vol = np.minimum(resid, 0.0).std(axis=1)
    score = alpha / np.where(down_vol > ZERO_VOL_TOL, down_vol, ZERO_VOL_DENOM)
    score[var_b == 0] = np.nan  # flat benchmark window: regression undefined
    return pd.Series(score, index=aligned.index[lookback - 1:])


def smoothed_scores(returns, bench=BENCHMARK, lookback=LOOKBACK_DAYS, smoothing=SMOOTHING_WINDOW):
    """DataFrame of final (smoothed) scores, one column per stock.

    A value exists only once `smoothing` raw scores are available.
    """
    out = {}
    for col in returns.columns:
        if col == bench:
            continue
        raw = rolling_raw_scores(returns[col], returns[bench], lookback)
        if raw.empty:
            continue
        out[col] = raw.rolling(smoothing, min_periods=smoothing).mean()
    return pd.DataFrame(out).reindex(returns.index)


def momentum(prices, days=MOMENTUM_DAYS):
    """Price return over the last `days` rows."""
    return prices / prices.shift(days) - 1


def pick(scores_row, mom_row, top_n=TOP_N, gate=MOMENTUM_GATE_PCT):
    """Top-n symbols for one day: highest score among those passing the gate."""
    ok = scores_row.dropna()
    m = mom_row.reindex(ok.index)
    ok = ok[m > gate]
    return ok.sort_values(ascending=False).head(top_n).index.tolist()
