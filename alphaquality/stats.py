"""Tests for backtest overfitting.

pbo_cscv          Probability of Backtest Overfitting by Combinatorially
                  Symmetric Cross-Validation (Bailey, Borwein, Lopez de Prado
                  and Zhu, "The Probability of Backtest Overfitting", 2014).
deflated_sharpe   Deflated Sharpe Ratio (Bailey and Lopez de Prado, "The
                  Deflated Sharpe Ratio", 2014): is the best Sharpe still
                  significant after accounting for how many variants were tried?
effective_trials  Number of independent trials implied by the average
                  correlation between variants.

All functions take a T x N DataFrame (or array) of per-period returns: one
column per strategy variant, the same dates for every column.
"""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import norm, kurtosis, skew

EULER_GAMMA = 0.5772156649015329


def _block_stats(R, n_blocks):
    """Per-block sum, sum of squares and count for each column."""
    T = R.shape[0]
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    s = np.stack([R[a:b].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    q = np.stack([(R[a:b] ** 2).sum(0) for a, b in zip(edges[:-1], edges[1:])])
    n = np.diff(edges).astype(float)
    return s, q, n


def _sharpe_from(s, q, n):
    mean = s / n
    var = q / n - mean ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(var > 0, mean / np.sqrt(var), np.nan)


def pbo_cscv(returns, n_blocks=16, max_combos=None, seed=0, fixed=None):
    """PBO by CSCV with Sharpe ratio as the performance measure.

    The T rows are cut into n_blocks equal time blocks. For every way of
    choosing half the blocks as in-sample (IS) and the rest as out-of-sample
    (OOS), the variant with the best IS Sharpe is "selected" and its OOS
    Sharpe rank among all variants is recorded. PBO is the share of splits in
    which the selected variant ranks at or below the OOS median.

    With `fixed`, that column is held in every split instead of the best one: how
    often does a strategy chosen for other reasons end up in the worse half?

    Returns a dict:
      pbo            probability of backtest overfitting
      logits         logit of the selected variant's relative OOS rank per split
      is_best_sr     IS Sharpe of the selected variant per split (per period)
      oos_sr         its OOS Sharpe per split
      prob_oos_loss  share of splits where the selected variant lost money OOS
      degradation    slope of OOS Sharpe on IS Sharpe across splits
      n_splits, n_strategies
    """
    R = np.asarray(returns, dtype=float)
    if np.isnan(R).any():
        raise ValueError("returns contain NaN; align and fill first")
    T, N = R.shape
    if n_blocks % 2 or n_blocks < 2:
        raise ValueError("n_blocks must be even")
    s, q, n = _block_stats(R, n_blocks)
    half = n_blocks // 2
    all_idx = range(n_blocks)
    combos = combinations(all_idx, half)
    total = comb(n_blocks, half)
    if max_combos and total > max_combos:
        rng = np.random.default_rng(seed)
        pool = list(combinations(all_idx, half))
        combos = [pool[i] for i in rng.choice(len(pool), max_combos, replace=False)]
    S_tot, Q_tot, N_tot = s.sum(0), q.sum(0), n.sum()

    logits, is_best, oos_best = [], [], []
    for c in combos:
        c = list(c)
        s_is, q_is, n_is = s[c].sum(0), q[c].sum(0), n[c].sum()
        sr_is = _sharpe_from(s_is, q_is, n_is)
        sr_oos = _sharpe_from(S_tot - s_is, Q_tot - q_is, N_tot - n_is)
        best = int(np.nanargmax(sr_is)) if fixed is None else fixed
        # relative rank of the selected variant OOS, in (0, 1)
        rank = (sr_oos < sr_oos[best]).sum() + 0.5 * ((sr_oos == sr_oos[best]).sum() - 1) + 1
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
        is_best.append(sr_is[best])
        oos_best.append(sr_oos[best])

    logits, is_best, oos_best = map(np.array, (logits, is_best, oos_best))
    slope = np.polyfit(is_best, oos_best, 1)[0] if len(is_best) > 2 and is_best.std() > 0 else np.nan
    return {
        "pbo": float((logits <= 0).mean()),
        "logits": logits,
        "is_best_sr": is_best,
        "oos_sr": oos_best,
        "prob_oos_loss": float((oos_best < 0).mean()),
        "degradation": float(slope),
        "n_splits": len(logits),
        "n_strategies": N,
    }


def expected_max_sharpe(sr_variance, n_trials):
    """Expected maximum of n_trials Sharpe ratios drawn with true Sharpe 0
    and the given cross-trial variance (per-period units)."""
    if n_trials < 2:
        return 0.0
    return np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
                                   + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e)))


def probabilistic_sharpe(r, sr_benchmark=0.0):
    """P(true Sharpe > sr_benchmark) given the sample, adjusting for the
    sample's skew and fat tails (per-period units)."""
    r = np.asarray(r, dtype=float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = skew(r)
    g4 = kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(T - 1) / denom))


def effective_trials(returns):
    """Independent-trial count implied by the mean pairwise correlation:
    N_eff = rho + (1 - rho) * N (Lopez de Prado's approximation)."""
    R = pd.DataFrame(returns)
    N = R.shape[1]
    if N < 2:
        return 1.0
    C = R.corr().to_numpy()
    rho = (C.sum() - N) / (N * (N - 1))
    return float(rho + (1 - rho) * N)


def deflated_sharpe(returns, selected, n_trials=None):
    """Deflated Sharpe Ratio of one column, given all the variants tried.

    selected   column label of the strategy being judged
    n_trials   number of independent trials (default: effective_trials)
    Returns a dict with the observed and expected-max Sharpe (annualised,
    252 days) and the DSR, a probability: values below 0.95 mean the result
    is not significant at 5% once the search is accounted for.
    """
    R = pd.DataFrame(returns)
    srs = R.mean() / R.std(ddof=1)
    n = n_trials if n_trials is not None else effective_trials(R)
    sr0 = expected_max_sharpe(srs.var(ddof=1), n)
    return {
        "sharpe_ann": float(srs[selected] * np.sqrt(252)),
        "expected_max_sharpe_ann": float(sr0 * np.sqrt(252)),
        "n_trials": float(n),
        "psr_vs_zero": probabilistic_sharpe(R[selected], 0.0),
        "dsr": probabilistic_sharpe(R[selected], sr0),
    }


def newey_west(y, X=None, lags=None):
    """OLS with Newey-West errors. X excludes the constant. Returns (coef, t); the constant is first."""
    y = np.asarray(y, float)
    Z = np.ones((len(y), 1)) if X is None else np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    lags = int(4 * (len(y) / 100) ** (2 / 9)) if lags is None else lags
    inv = np.linalg.inv(Z.T @ Z)
    b = inv @ Z.T @ y
    u = Z * (y - Z @ b)[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    return b, b / np.sqrt(np.diag(inv @ S @ inv))


def performance(r, rf, bench=None):
    """Annualised statistics of daily net returns."""
    r, rf = np.asarray(r, float), np.asarray(rf, float)
    eq = np.cumprod(1 + r)
    x = r - rf
    out = dict(cagr=eq[-1] ** (252 / len(r)) - 1, vol=r.std(ddof=1) * 252 ** 0.5,
               sharpe=x.mean() / x.std(ddof=1) * 252 ** 0.5,
               max_dd=float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()))
    if bench is not None:
        a = r - np.asarray(bench, float)
        if not a.any():
            return dict(out, ir=0.0, active_t=0.0)
        out.update(ir=a.mean() / a.std(ddof=1) * 252 ** 0.5, active_t=newey_west(a)[1][0])
    return out
