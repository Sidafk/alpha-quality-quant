import numpy as np
import pandas as pd
import pytest

import engine as E

IDX = pd.bdate_range("2024-01-01", periods=10)
NO_FRICTION = dict(slippage=0, fee_buy=0, fee_sell_profit=0, fee_sell_loss=0, settlement_days=0)


def market(prices, up=None, down=None):
    close = pd.DataFrame(prices, index=IDX[:len(next(iter(prices.values())))])
    close["^NSEI"] = 100.0
    f = pd.DataFrame(False, index=close.index, columns=close.columns)
    lu, ld = f.copy(), f.copy()
    for sym, day in (up or []):
        lu.loc[close.index[day], sym] = True
    for sym, day in (down or []):
        ld.loc[close.index[day], sym] = True
    return E.Market(close, lu, ld)


def score_table(m, ranks):
    """ranks: {day: {sym: score}}; other cells NaN. Momentum always passes."""
    s = pd.DataFrame(np.nan, index=m.close.index, columns=[c for c in m.close if c != "^NSEI"])
    for day, row in ranks.items():
        for sym, v in row.items():
            s.iloc[day, s.columns.get_loc(sym)] = v
    return s, pd.DataFrame(0.0, index=s.index, columns=s.columns)


def go(m, ranks, **cfg):
    s, mom = score_table(m, ranks)
    return E.run(m, s, mom, E.Config(**cfg), IDX[0], IDX[-1] + pd.Timedelta(days=1))


def test_signal_lag_means_no_lookahead():
    m = market({"A": [100.0] * 10})
    _, trades, _ = go(m, {3: {"A": 1.0}}, top_n=1, **NO_FRICTION)
    assert trades.iloc[0]["date"] == IDX[4]          # scanned day 3, bought day 4


def test_frictionless_equity_tracks_the_stock_exactly():
    m = market({"A": [100, 100, 110, 121, 60.5, 60.5, 60.5, 60.5, 60.5, 60.5]})
    ranks = {d: {"A": 1.0} for d in range(10)}
    eq, _, _ = go(m, ranks, top_n=1, **NO_FRICTION)
    assert eq.iloc[0] == 100_000                     # bought day 1 at 100
    assert eq.iloc[-1] == pytest.approx(60_500)


def test_fees_slippage_and_profit_rule():
    m = market({"A": [100.0, 100, 100, 120, 120, 120, 120, 120, 120, 120]})
    ranks = {0: {"A": 1.0}, 1: {"A": 1.0}, 2: {"A": 1.0}}          # held days 1-3, sold day 4
    cfg = dict(top_n=1, slippage=0.001, fee_buy=0.001, fee_sell_profit=0.004,
               fee_sell_loss=0.001, settlement_days=0)
    eq, trades, st = go(m, ranks, **cfg)
    shares = 100_000 / (100 * 1.001 * 1.001)
    expected = shares * 120 * 0.999 * (1 - 0.004)                 # profitable sale: 0.4% fee
    assert st.cash == pytest.approx(expected)
    assert eq.iloc[-1] == pytest.approx(expected)


def test_t_plus_one_proceeds_cannot_be_spent_same_day():
    m = market({"A": [100.0] * 10, "B": [100.0] * 10})
    ranks = {0: {"A": 1.0}, 1: {"B": 1.0}, 2: {"B": 1.0}}
    _, trades, _ = go(m, ranks, top_n=1, **{**NO_FRICTION, "settlement_days": 1})
    buy_b = trades[(trades.side == "BUY") & (trades.symbol == "B")].iloc[0]
    sell_a = trades[trades.side == "SELL"].iloc[0]
    assert sell_a["date"] == IDX[2] and buy_b["date"] == IDX[3]


def test_selling_one_of_two_does_not_lever_the_other():
    # Old reality check applied the remaining stock's return to ALL capital.
    m = market({"A": [100.0, 100, 100, 100, 200, 200, 200, 200, 200, 200],
                "B": [100.0] * 10})
    ranks = {0: {"A": 2.0, "B": 1.0}, 1: {"A": 2.0, "B": 1.0}, 2: {"A": 2.0}}
    eq, _, _ = go(m, ranks, top_n=2, **NO_FRICTION)
    # day 3: B sold (50k cash), A held (50k). A doubles on day 4 -> 150k, not 200k.
    assert eq.loc[IDX[4]] == pytest.approx(150_000)


def test_entry_price_resets_after_round_trip():
    # Old code kept the first entry price forever, mislabelling later sales.
    m = market({"A": [100.0, 100, 50, 50, 50, 50, 40, 40, 40, 40]})
    ranks = {0: {"A": 1}, 2: {"A": 1}, 3: {"A": 1}, 4: {"A": 1}}  # buy d1, sell d2, rebuy d3, sell d5
    _, trades, _ = go(m, ranks, top_n=1, **NO_FRICTION)
    sells = trades[trades.side == "SELL"]
    assert list(sells.pnl_pct.round(3)) == [-0.5, -0.2]    # second trade measured from 50


def test_circuit_locks_block_buys_and_sells():
    m = market({"A": [100.0] * 10}, up=[("A", 1)], down=[("A", 3)])
    ranks = {0: {"A": 1}, 1: {"A": 1}}                      # target on days 1-2, gone from day 3
    _, trades, _ = go(m, ranks, top_n=1, **NO_FRICTION)
    assert list(zip(trades.side, trades.date)) == [("BUY", IDX[2]), ("SELL", IDX[4])]


def test_walk_forward_carries_portfolio_across_quarters():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-01-01", periods=900)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, (900, 4)), 0)),
                         index=idx, columns=["A", "B", "C", "^NSEI"])
    m = E.Market.from_ohlc(close)
    eq, trades, chosen = E.walk_forward(m, E.Config(), idx[600], idx[-1], log=lambda *_: None)
    assert eq.index.is_monotonic_increasing and not eq.index.duplicated().any()
    assert len(chosen) == int(np.ceil((899 - 600) / 63))
    assert eq.iloc[0] == pytest.approx(100_000, rel=0.01)
