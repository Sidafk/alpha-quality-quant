import numpy as np
import pandas as pd
import pytest

import scanner_v8_final
import universe
import update_universe as uu

TICKERS = ["BIG.NS", "SMALL.NS", "GONE.NS"]


def fake_download(*_, **__):
    idx = pd.bdate_range("2026-12-14", periods=5)
    close = pd.DataFrame({"BIG.NS": 1000.0, "SMALL.NS": 50.0, "GONE.NS": np.nan}, index=idx)
    vol = pd.DataFrame({"BIG.NS": 200_000.0, "SMALL.NS": 10_000.0, "GONE.NS": np.nan}, index=idx)
    return pd.concat({"Close": close, "Volume": vol}, axis=1)   # ₹20 Cr / ₹0.05 Cr / none


@pytest.fixture
def files(tmp_path, monkeypatch):
    master, liquid = tmp_path / "master_universe.txt", tmp_path / "liquid_universe.txt"
    master.write_text("\n".join(TICKERS) + "\n")
    for mod, attr, val in [(uu, "INPUT_FILE", master), (uu, "OUTPUT_FILE", liquid),
                           (universe, "MASTER_FILE", master), (universe, "LIQUID_FILE", liquid)]:
        monkeypatch.setattr(mod, attr, str(val))
    monkeypatch.setattr(uu.yf, "download", fake_download)
    return master, liquid


def test_filter_liquid_splits_by_turnover():
    liquid, dropped = uu.filter_liquid(fake_download(), TICKERS)
    assert liquid == ["BIG.NS"]
    assert [t for t, _ in dropped] == ["SMALL.NS", "GONE.NS"]


def test_update_leaves_master_untouched_and_is_repeatable(files):
    master, liquid = files
    uu.update()
    uu.update()   # the old code shrank master on every run
    assert master.read_text().split() == TICKERS
    assert liquid.read_text().split() == ["BIG.NS"]


def test_update_writes_nothing_when_no_stock_passes(files, monkeypatch):
    master, liquid = files
    monkeypatch.setattr(uu, "MIN_LIQUIDITY_INR", 10**15)
    uu.update()
    assert not liquid.exists()
    assert master.read_text().split() == TICKERS


def test_scanner_prefers_liquid_list_created_after_import(files):
    master, liquid = files
    assert "SMALL.NS" in scanner_v8_final.get_stock_list()   # only master exists yet
    uu.update()                                             # same session, after import
    stocks = scanner_v8_final.get_stock_list()
    assert "BIG.NS" in stocks and "SMALL.NS" not in stocks
