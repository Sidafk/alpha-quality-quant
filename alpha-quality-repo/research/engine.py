"""One backtest engine for the V8 rules.

Scores, the momentum gate and the pick come from src/alpha_score.py, the
same code the live scanner runs. Position sizing follows src/manager.py:
sell what left the top list, then buy each new name with up to
equity / top_n from available cash; existing positions are not resized.

Accounting is cash + shares (fractional), so a sale returns exactly what
the position is worth and nothing is approximated.

Timing: on day t the engine trades at t's close using scores known at the
close of t - signal_lag. signal_lag=1 (default) assumes you can only act
on yesterday's scan; signal_lag=0 assumes the 3:20 PM scan equals the close.
"""
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import alpha_score as A  # noqa: E402


@dataclass
class Config:
    top_n: int = A.TOP_N
    gate: float = A.MOMENTUM_GATE_PCT
    lookback: int = A.LOOKBACK_DAYS
    smoothing: int = A.SMOOTHING_WINDOW
    signal_lag: int = 1
    slippage: float = 0.001
    fee_buy: float = 0.001
    fee_sell_profit: float = 0.004
    fee_sell_loss: float = 0.001
    settlement_days: int = 1          # sale proceeds usable for buying after N days
    block_locked: bool = True         # no buys on upper-circuit days, no sells on lower
    regime_filter: bool = False       # hold cash while Nifty < 200-day SMA (old WFA rule)
    min_price: float = 0.0            # old WFA skipped stocks under Rs 20
    initial_capital: float = 100_000.0

    def frictionless(self):
        return Config(**{**self.__dict__, "slippage": 0.0, "fee_buy": 0.0, "fee_sell_profit": 0.0,
                         "fee_sell_loss": 0.0, "settlement_days": 0})


@dataclass
class State:
    cash: float
    positions: dict = field(default_factory=dict)   # sym -> {"shares", "entry", "since"}
    pending: list = field(default_factory=list)     # [(release_date, amount)]

    def equity(self, close_row):
        held = sum(p["shares"] * close_row[s] for s, p in self.positions.items())
        return self.cash + sum(a for _, a in self.pending) + held


@dataclass
class Market:
    """Everything the engine reads, aligned on one date index."""
    close: pd.DataFrame
    locked_up: pd.DataFrame
    locked_down: pd.DataFrame
    bench: str = A.BENCHMARK

    @classmethod
    def from_ohlc(cls, close, high=None, low=None, bench=A.BENCHMARK):
        """Locked day = no intraday range (high == low) and a move of more than 1.5%."""
        close = close.sort_index()
        ret = close.pct_change()
        if high is None or low is None:
            no_range = pd.DataFrame(False, index=close.index, columns=close.columns)
        else:
            no_range = (high.reindex_like(close) == low.reindex_like(close))
        up = no_range & (ret > 0.015)
        down = no_range & (ret < -0.015)
        return cls(close.ffill(), up.fillna(False), down.fillna(False), bench)


def signals(market, cfg, smoothing=None):
    """(scores, momentum) DataFrames for the given smoothing window."""
    returns = market.close.pct_change()
    scores = A.smoothed_scores(returns, market.bench, cfg.lookback, smoothing or cfg.smoothing)
    return scores, A.momentum(market.close)


def run(market, scores, mom, cfg, start, end, state=None):
    """Simulate [start, end). Returns (equity Series, trades DataFrame, final State)."""
    close = market.close
    idx = close.index
    i0 = idx.searchsorted(pd.Timestamp(start))
    i1 = idx.searchsorted(pd.Timestamp(end))
    state = state or State(cash=cfg.initial_capital)
    bench_sma = close[market.bench].rolling(200).mean() if cfg.regime_filter else None
    equity, trades = [], []

    for i in range(max(i0, cfg.signal_lag), i1):
        t = idx[i]
        row = close.iloc[i]

        # 1. settled sale proceeds become spendable
        state.cash += sum(a for d, a in state.pending if d <= t)
        state.pending = [(d, a) for d, a in state.pending if d > t]

        # 2. today's targets from the scan of day t - lag
        j = i - cfg.signal_lag
        sig_scores, sig_mom = scores.iloc[j], mom.iloc[j]
        if cfg.min_price:
            sig_scores = sig_scores[close.iloc[j].reindex(sig_scores.index) > cfg.min_price]
        market_ok = True
        if cfg.regime_filter:
            market_ok = bool(close[market.bench].iloc[j] > bench_sma.iloc[j])
        targets = A.pick(sig_scores, sig_mom, cfg.top_n, cfg.gate) if market_ok else []

        # 3. sells
        for sym in [s for s in state.positions if s not in targets]:
            if cfg.block_locked and market.locked_down.iat[i, close.columns.get_loc(sym)]:
                continue  # no buyers at lower circuit: try again tomorrow
            pos = state.positions.pop(sym)
            px = row[sym] * (1 - cfg.slippage)
            gross = pos["shares"] * px
            fee = gross * (cfg.fee_sell_profit if px > pos["entry"] else cfg.fee_sell_loss)
            net = gross - fee
            release = idx[min(i + cfg.settlement_days, len(idx) - 1)] if cfg.settlement_days else t
            if release <= t:
                state.cash += net
            else:
                state.pending.append((release, net))
            trades.append({"date": t, "side": "SELL", "symbol": sym, "price": px, "value": net,
                           "pnl_pct": px / pos["entry"] - 1, "days": (t - pos["since"]).days})

        # 4. buys, equal weight of current equity, limited by spendable cash
        to_buy = [s for s in targets if s not in state.positions]
        if to_buy:
            alloc = state.equity(row) / cfg.top_n
            for sym in to_buy:
                p = row[sym]
                if not (p > 0) or (cfg.block_locked and market.locked_up.iat[i, close.columns.get_loc(sym)]):
                    continue  # no sellers at upper circuit
                spend = min(alloc, state.cash)
                if spend <= 1.0:
                    continue
                px = p * (1 + cfg.slippage)
                shares = spend / (px * (1 + cfg.fee_buy))
                state.cash -= spend
                state.positions[sym] = {"shares": shares, "entry": px, "since": t}
                trades.append({"date": t, "side": "BUY", "symbol": sym, "price": px, "value": spend,
                               "pnl_pct": np.nan, "days": np.nan})

        equity.append(state.equity(row))

    eq = pd.Series(equity, index=idx[max(i0, cfg.signal_lag):i1], name="equity")
    return eq, pd.DataFrame(trades), state


def metrics(eq, trades=None, bench=None):
    """Headline numbers for an equity curve (risk-free rate 0)."""
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean())
    out = {
        "start": eq.index[0].date(), "end": eq.index[-1].date(),
        "CAGR %": 100 * cagr,
        "Max DD %": 100 * dd,
        "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
        "Sortino": r.mean() / downside * np.sqrt(252) if downside > 0 else np.nan,
    }
    if trades is not None and len(trades):
        sells = trades[trades.side == "SELL"]
        out["Trades/yr"] = len(trades) / years
        out["Win %"] = 100 * (sells.pnl_pct > 0).mean() if len(sells) else np.nan
    if bench is not None:
        b = bench.loc[eq.index[0]:eq.index[-1]].dropna()
        out["Bench CAGR %"] = 100 * ((b.iloc[-1] / b.iloc[0]) ** (1 / years) - 1)
    return out


def walk_forward(market, cfg, start, end, windows=(12, 24, 48, 60), train_days=504, test_days=63,
                 log=print):
    """The old WFA procedure, on V8 rules: every quarter, pick the smoothing window
    with the best total return over the previous two years, trade the next quarter
    with it, carrying the portfolio across quarters.
    """
    sigs = {w: signals(market, cfg, w) for w in windows}
    idx = market.close.index
    cur = idx.searchsorted(pd.Timestamp(start))
    stop = idx.searchsorted(pd.Timestamp(end))
    state, pieces, chosen = None, [], []
    while cur < stop:
        nxt = min(cur + test_days, stop)
        tr0 = idx[max(cur - train_days, 0)]
        best_w, best_ret = windows[0], -np.inf
        for w in windows:
            eq_tr, _, _ = run(market, *sigs[w], cfg, tr0, idx[cur])
            ret = eq_tr.iloc[-1] / eq_tr.iloc[0] if len(eq_tr) > 1 else -np.inf
            if ret > best_ret:
                best_w, best_ret = w, ret
        end_t = idx[nxt] if nxt < len(idx) else idx[-1] + pd.Timedelta(days=1)
        eq, tr, state = run(market, *sigs[best_w], cfg, idx[cur], end_t, state)
        pieces.append((eq, tr))
        chosen.append((idx[cur].date(), best_w))
        log(f"  {idx[cur].date()} -> {best_w}d")
        cur = nxt
    eq = pd.concat([p[0] for p in pieces])
    trades = pd.concat([p[1] for p in pieces if len(p[1])], ignore_index=True)
    return eq, trades, chosen
