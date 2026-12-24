import numpy as np
import pandas as pd

import health_monitor as hm


def make_prices():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2026-01-01", periods=61)
    rets = pd.DataFrame({
        "HELD.NS": rng.normal(0.002, 0.01, 61),
        "PICK.NS": rng.normal(-0.01, 0.05, 61),   # scanner pick we do NOT hold
        "^NSEI": rng.normal(0.0, 0.03, 61),
    }, index=idx)
    rets.iloc[0] = 0
    return 100 * (1 + rets).cumprod()


def sharpe(r):
    r = r - 0.07 / 252
    return round(r.mean() / r.std() * np.sqrt(252), 2)


def test_sharpe_uses_only_held_positions():
    prices = make_prices()
    s, b = hm.calculate_rolling_metrics(prices, {"HELD.NS": 50_000})
    rets = prices.pct_change().dropna()
    assert s == sharpe(rets["HELD.NS"])
    assert b == sharpe(rets["^NSEI"])
    # the old calculation (mean of every column, benchmark included) differs
    assert s != sharpe(rets.mean(axis=1))


def test_sharpe_value_weights_two_holdings():
    prices = make_prices()
    s, _ = hm.calculate_rolling_metrics(prices, {"HELD.NS": 75_000, "PICK.NS": 25_000})
    rets = prices.pct_change().dropna()
    assert s == sharpe(0.75 * rets["HELD.NS"] + 0.25 * rets["PICK.NS"])


def test_all_cash_gives_no_strategy_sharpe():
    s, b = hm.calculate_rolling_metrics(make_prices(), {})
    assert s is None and b is not None


def test_main_runs_end_to_end(tmp_path, monkeypatch, capsys):
    import json
    (tmp_path / "portfolio.json").write_text(json.dumps({"v8_final": {
        "holdings": {"HELD.NS": {"qty": 10, "price": 100.0, "date": "2026-01-01"}},
        "cash": 1000.0, "initial_capital": 100000.0}}))
    pd.DataFrame({"Symbol": ["X.NS", "HELD.NS", "PICK.NS"], "Gate_Pass": ["FAIL", "PASS", "PASS"]}).to_csv(
        tmp_path / "scan_results_v8.csv", index=False)
    monkeypatch.setattr(hm, "PORTFOLIO_FILE", str(tmp_path / "portfolio.json"))
    monkeypatch.setattr(hm, "SCAN_RESULTS", str(tmp_path / "scan_results_v8.csv"))
    monkeypatch.setattr(hm, "get_live_data", lambda tickers: make_prices())
    hm.main()
    out = capsys.readouterr().out
    assert "Theoretical V8:   HELD.NS, PICK.NS" in out   # gate-failed X.NS excluded
    assert "Buy Needed:   PICK.NS" in out
    assert "FINAL STRATEGY HEALTH" in out
