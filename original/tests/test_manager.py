import json

import pandas as pd

import manager


def scan(rows):
    return pd.DataFrame(rows, columns=["Symbol", "Alpha_Score", "Gate_Pass"])


def test_select_targets_skips_gate_failures():
    df = scan([("KNIFE.NS", 9.0, "FAIL"), ("A.NS", 5.0, "PASS"), ("B.NS", 4.0, "PASS"), ("C.NS", 3.0, "PASS")])
    assert manager.select_targets(df) == ["A.NS", "B.NS"]


def test_select_targets_returns_fewer_when_few_pass():
    df = scan([("X.NS", 9.0, "FAIL"), ("A.NS", 5.0, "PASS"), ("Y.NS", 4.0, "FAIL")])
    assert manager.select_targets(df) == ["A.NS"]


def test_select_targets_legacy_scan_without_gate_column():
    df = pd.DataFrame({"Symbol": ["A.NS", "B.NS", "C.NS"]})
    assert manager.select_targets(df) == ["A.NS", "B.NS"]


def test_v8_menu_option_trades_v8_scan_and_respects_gate(tmp_path, monkeypatch):
    scan([("KNIFE.NS", 9.0, "FAIL"), ("A.NS", 5.0, "PASS"), ("B.NS", 4.0, "PASS")]).to_csv(
        tmp_path / "scan_results_v8.csv", index=False)
    monkeypatch.setattr(manager, "ROOT", str(tmp_path))
    monkeypatch.setattr(manager, "PORTFOLIO_FILE", str(tmp_path / "portfolio.json"))
    monkeypatch.setattr(manager, "HISTORY_FILE", str(tmp_path / "trade_history.csv"))
    answers = iter(["8", "y", "100", "200"])  # menu, confirm, BUY price A, BUY price B
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))

    manager.main()

    pf = json.loads((tmp_path / "portfolio.json").read_text())["v8_final"]
    assert set(pf["holdings"]) == {"A.NS", "B.NS"}
    assert pf["holdings"]["A.NS"]["qty"] == 500   # 50,000 / 100
    assert pf["holdings"]["B.NS"]["qty"] == 250   # 50,000 / 200
    assert pf["cash"] == 0.0
