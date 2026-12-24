"""Robustness and overfitting checks for V8.

    python research/robustness_v8.py            # full run, ~10 min on 4 cores
    python research/robustness_v8.py --reuse    # re-analyse saved runs only

1. Parameter grid: 180 variants (lookback x smoothing x top-N x gate x
   regime filter) under both fee models. V8 is one point in the grid.
2. Probability of Backtest Overfitting (CSCV, 16 blocks = 12,870 splits)
   and the Deflated Sharpe Ratio of V8 and of the best variant.
3. Random-pick control: 2 random stocks from the same universe, same gate,
   fees and roughly the same turnover. Whatever random picks earn comes from
   the (survivorship-biased) universe, not from the signal.
4. Equal-weight buy-and-hold of the same universe, and returns by year.

Uses the price cache written by backtest_v8.py. Outputs go to research/output/.
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E          # noqa: E402
import overfitting as O     # noqa: E402
from backtest_v8 import LOW_FEES, OUT, load_prices  # noqa: E402

START, END = "2015-01-01", "2026-12-24"
FEES = {"original": {}, "low": LOW_FEES}
GRID = dict(lookback=[10, 21, 42], smoothing=[12, 24, 48, 60, 90], top_n=[1, 2, 3],
            gate=[None, -0.05], regime=[False, True])
V8 = (21, 48, 2, -0.05, False)
N_RANDOM = 100
RANDOM_HOLD_DAYS = 28         # gives ~138 trades/yr, close to V8 (~135); the gate adds churn

_M = None
_SIG = {}


def label(lb, sm, n, gate, reg):
    return f"lb{lb}_sm{sm}_top{n}_{'gate' if gate is not None else 'nogate'}_{'reg' if reg else 'noreg'}"


def _init():
    global _M
    d = load_prices()
    c = d["Close"].drop(columns=["^NSEMDCP50"], errors="ignore")
    _M = E.Market.from_ohlc(c, d["High"].reindex_like(c), d["Low"].reindex_like(c))


def _daily(eq):
    return eq.pct_change().fillna(0.0)


def _grid_job(args):
    fee, (lb, sm, n, gate, reg) = args
    key = (lb, sm)
    if key not in _SIG:
        _SIG[key] = E.signals(_M, E.Config(lookback=lb, smoothing=sm))
    cfg = E.Config(lookback=lb, smoothing=sm, top_n=n, gate=-np.inf if gate is None else gate,
                   regime_filter=reg, **FEES[fee])
    eq, trades, _ = E.run(_M, *_SIG[key], cfg, START, END)
    return fee, label(lb, sm, n, gate, reg), _daily(eq), len(trades)


def _random_job(args):
    fee, seed = args
    if "v8" not in _SIG:
        _SIG["v8"] = E.signals(_M, E.Config())
    scores, mom = _SIG["v8"]
    rng = np.random.default_rng(seed)
    blocks = np.arange(len(scores)) // RANDOM_HOLD_DAYS
    draws = rng.random((blocks.max() + 1, scores.shape[1]))[blocks]
    rand = pd.DataFrame(draws, index=scores.index, columns=scores.columns).where(scores.notna())
    eq, trades, _ = E.run(_M, rand, mom, E.Config(**FEES[fee]), START, END)
    return fee, seed, _daily(eq), len(trades)


def ann(r):
    years = (r.index[-1] - r.index[0]).days / 365.25
    cagr = (1 + r).prod() ** (1 / years) - 1
    return 100 * cagr, r.mean() / r.std() * np.sqrt(252)


def run_all(workers):
    combos = list(itertools.product(*GRID.values()))
    jobs = [(fee, c) for fee in FEES for c in combos]
    rjobs = [(fee, s) for fee in FEES for s in range(N_RANDOM)]
    print(f"{len(jobs)} grid runs + {len(rjobs)} random runs on {workers} workers ...")
    with Pool(workers, initializer=_init) as pool:
        grid = pool.map(_grid_job, jobs, chunksize=4)
        rand = pool.map(_random_job, rjobs, chunksize=4)
    out = {}
    for fee in FEES:
        out[f"grid_{fee}"] = pd.DataFrame({k: r for f, k, r, _ in grid if f == fee})
        out[f"trades_{fee}"] = pd.Series({k: n for f, k, _, n in grid if f == fee})
        out[f"random_{fee}"] = pd.DataFrame({s: r for f, s, r, _ in rand if f == fee})
        out[f"rtrades_{fee}"] = pd.Series({s: n for f, s, _, n in rand if f == fee})
    pd.to_pickle(out, os.path.join(OUT, "robustness_runs.pkl"))
    return out


def report(runs):
    d = load_prices()
    close = d["Close"]
    v8 = label(*V8)
    lines = []
    p = lines.append

    # equal-weight buy-and-hold of the same universe: the fair benchmark for a
    # survivorship-biased stock list (daily rebalanced, no costs)
    idx = runs["grid_original"].index
    stocks = close.drop(columns=["^NSEI", "^NSEMDCP50"], errors="ignore").ffill(limit=5)
    ew = stocks.pct_change(fill_method=None).mean(axis=1).reindex(idx).fillna(0)

    for fee in FEES:
        G = runs[f"grid_{fee}"]
        stats = pd.DataFrame({k: ann(G[k]) for k in G}, index=["CAGR %", "Sharpe"]).T
        stats["Trades/yr"] = runs[f"trades_{fee}"] / 12
        stats = stats.sort_values("Sharpe", ascending=False)
        stats.to_csv(os.path.join(OUT, f"grid_{fee}.csv"))
        best = stats.index[0]
        rank = stats.index.get_loc(v8) + 1

        pbo = O.pbo_cscv(G, n_blocks=16)
        n_eff = O.effective_trials(G)
        dsr_v8 = O.deflated_sharpe(G, v8, n_eff)
        dsr_best = O.deflated_sharpe(G, best, n_eff)

        p(f"\n=== Fee model: {fee} ({START} to {END}, {len(G.columns)} variants) ===")
        p(f"V8 ({v8}): CAGR {stats.loc[v8, 'CAGR %']:.1f}%, Sharpe {stats.loc[v8, 'Sharpe']:.2f}, "
          f"rank {rank} of {len(stats)} by Sharpe")
        p(f"Best variant ({best}): CAGR {stats.loc[best, 'CAGR %']:.1f}%, Sharpe {stats.loc[best, 'Sharpe']:.2f}")
        p(f"Variants with Sharpe > 0: {(stats.Sharpe > 0).sum()}  |  median CAGR {stats['CAGR %'].median():.1f}%")
        p(f"PBO (CSCV, {pbo['n_splits']} splits): {pbo['pbo']:.2f}")
        p(f"  best-in-sample variant loses money out of sample in {100 * pbo['prob_oos_loss']:.0f}% of splits")
        p(f"  OOS Sharpe vs IS Sharpe slope: {pbo['degradation']:.2f}")
        p(f"Effective independent trials: {n_eff:.1f} of {len(G.columns)}")
        for name, r in [("V8", dsr_v8), ("best", dsr_best)]:
            p(f"Deflated Sharpe, {name}: Sharpe {r['sharpe_ann']:.2f} vs {r['expected_max_sharpe_ann']:.2f} "
              f"expected from luck; P(Sharpe>0) {r['psr_vs_zero']:.2f}, DSR {r['dsr']:.2f}")

        A = G.sub(ew, axis=0)   # return over the equal-weight universe
        pbo_a = O.pbo_cscv(A, n_blocks=16)
        n_eff_a = O.effective_trials(A)
        a_stats = (A.mean() / A.std() * np.sqrt(252)).sort_values(ascending=False)
        best_a = a_stats.index[0]
        p("Against the equal-weight universe (active return = variant - universe):")
        p(f"  variants with positive information ratio: {(a_stats > 0).sum()} of {len(a_stats)}; "
          f"V8 IR {a_stats[v8]:.2f}, best {best_a} IR {a_stats[best_a]:.2f}")
        p(f"  PBO on active returns: {pbo_a['pbo']:.2f}; selected variant trails the universe OOS in "
          f"{100 * pbo_a['prob_oos_loss']:.0f}% of splits")
        for name, col in [("V8", v8), ("best", best_a)]:
            r = O.deflated_sharpe(A, col, n_eff_a)
            p(f"  Deflated IR, {name}: P(IR>0) {r['psr_vs_zero']:.2f}, DSR {r['dsr']:.2f} "
              f"(IR {r['sharpe_ann']:.2f} vs {r['expected_max_sharpe_ann']:.2f} expected from luck)")

        sens = stats.loc[[label(lb, sm, 2, -0.05, False) for lb in GRID["lookback"] for sm in GRID["smoothing"]], "CAGR %"]
        sens.index = pd.MultiIndex.from_tuples([(lb, sm) for lb in GRID["lookback"] for sm in GRID["smoothing"]],
                                               names=["lookback", "smoothing"])
        p("CAGR % by lookback (rows) x smoothing (cols), top 2, gate on, no regime filter:")
        p(sens.unstack().round(1).to_string())

        Rnd = runs[f"random_{fee}"]
        rstats = pd.DataFrame({s: ann(Rnd[s]) for s in Rnd}, index=["CAGR %", "Sharpe"]).T
        pct = (rstats["Sharpe"] < stats.loc[v8, "Sharpe"]).mean() * 100
        p(f"Random 2-stock picks ({len(rstats)} runs, {runs[f'rtrades_{fee}'].mean() / 12:.0f} trades/yr vs V8 "
          f"{stats.loc[v8, 'Trades/yr']:.0f}): median CAGR {rstats['CAGR %'].median():.1f}%, "
          f"5-95% {rstats['CAGR %'].quantile(.05):.1f} to {rstats['CAGR %'].quantile(.95):.1f}%; "
          f"V8 Sharpe beats {pct:.0f}% of them")
        rstats.to_csv(os.path.join(OUT, f"random_{fee}.csv"))
        runs[f"_pbo_{fee}"] = pbo

    # yearly table
    bench = {k: close[k].pct_change().reindex(idx).fillna(0) for k in ["^NSEMDCP50", "^NSEI"]}
    cagr, sh = ann(ew)
    p(f"\nEqual-weight buy-and-hold of the same universe (no costs): CAGR {cagr:.1f}%, Sharpe {sh:.2f}")
    yearly = pd.DataFrame({
        "V8 original fees": runs["grid_original"][v8],
        "V8 low fees": runs["grid_low"][v8],
        "Equal-weight universe": ew,
        "Nifty Midcap 50": bench["^NSEMDCP50"],
        "Nifty 50": bench["^NSEI"],
    })
    yearly_ret = lambda df: df.groupby(df.index.year).apply(lambda x: (1 + x).prod() - 1)
    by_year = yearly_ret(yearly) * 100
    # median of each random run's yearly return (not the median daily return compounded)
    by_year.insert(2, "Random median (low fees)", yearly_ret(runs["random_low"]).median(axis=1) * 100)
    by_year = by_year.round(1)
    p("\nReturn % by year:")
    p(by_year.to_string())
    by_year.to_csv(os.path.join(OUT, "returns_by_year.csv"))

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "robustness_report.txt"), "w") as f:
        f.write(text + "\n")
    _charts(runs)


def _charts(runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for col, fee in enumerate(FEES):
        pbo = runs[f"_pbo_{fee}"]
        ax = axes[0, col]
        ax.hist(pbo["logits"], bins=40, color="tab:blue", alpha=0.8)
        ax.axvline(0, color="k", lw=1)
        ax.set_title(f"{fee} fees: logit of OOS rank of IS winner (PBO = {pbo['pbo']:.2f})", fontsize=9)
        ax = axes[1, col]
        ax.scatter(pbo["is_best_sr"] * np.sqrt(252), pbo["oos_sr"] * np.sqrt(252), s=2, alpha=0.3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("in-sample Sharpe of selected variant")
        ax.set_ylabel("its out-of-sample Sharpe")
        ax.set_title(f"{fee} fees: IS vs OOS (slope {pbo['degradation']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pbo.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse", action="store_true", help="analyse saved runs without re-running")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    saved = os.path.join(OUT, "robustness_runs.pkl")
    runs = pd.read_pickle(saved) if args.reuse and os.path.exists(saved) else run_all(args.workers)
    report(runs)


if __name__ == "__main__":
    main()
