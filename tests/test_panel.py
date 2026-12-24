"""Build a panel from a tiny fake NSE archive that contains every trap the real one has.

All prices are flat apart from the event itself, so the correct total return is zero.
"""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from alphaquality.data.panel import Panel, build

DAYS = pd.bdate_range("2013-01-01", periods=340)
HEAD = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN"


def quote(symbol, isin, close, prev, opened=None, traded_at=None):
    opened = close if opened is None else opened
    vwap = close if traded_at is None else traded_at
    hi, lo = max(opened, close, vwap) * 1.01, min(opened, close, vwap) * 0.99
    return f"{symbol},EQ,{opened},{hi},{lo},{close},{close},{prev},100000,{vwap * 100000},x,1,{isin}"


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    price = {}
    for name, first, event, after in [
        ("BONUS", 100, 280, 50), ("SPECIAL", 140, 285, 100), ("RIGHTS", 30, 290, 18),
        ("SPINOFF", 600, 287, 110), ("CASHOUT", 1000, 295, 30), ("MOVED", 200, 298, 190),
        ("SILENT", 500, 283, 100), ("GONE", 80, 999, 80), ("NEWNAME", 60, 999, 60), ("CRASH", 90, 288, 40),
    ]:
        price[name] = [first if d < event else after for d in range(len(DAYS))]
    for d in range(296, len(DAYS)):                      # the empty shell then "doubles" many times over
        price["CASHOUT"][d] = price["CASHOUT"][d - 1] * 1.05

    (raw / "bhav").mkdir()
    for d, day in enumerate(DAYS):
        rows = [HEAD]
        for k, (name, p) in enumerate(price.items()):
            if name == "GONE" and d >= 300:
                continue
            prev = p[d - 1] if d else p[d]
            symbol = "OLDNAME" if name == "NEWNAME" and d < 200 else name
            stale = dict(opened=570, traded_at=115) if name == "SPINOFF" and d == 287 else {}
            stale = dict(opened=88, traded_at=60) if name == "CRASH" and d == 288 else stale
            rows.append(quote(symbol, f"INE{k:04d}01011"[:9] + "018", p[d], prev, **stale).replace("INE", "INE", 1))
        rows.append(quote("BONUS-RE", "INE000020018", 1 + d % 7, 1))        # a rights entitlement, not a share
        with zipfile.ZipFile(raw / "bhav" / f"{day:%Y%m%d}.zip", "w") as z:
            z.writestr("cm.csv", "\n".join(rows))

    notices = {280: ("BONUS", "BONUS 1:1"), 285: ("SPECIAL", "SPL INT DIV-RS.40/- PR SH"),
               290: ("RIGHTS", "RIGHTS 87:38@PRM RS 2.50"), 287: ("SPINOFF", "SCHEME OF ARRANGEMENT"),
               295: ("CASHOUT", "INTDIV-RS 970 PER SH"), 298: ("MOVED", "AGM/DIV-RS 10 PER SHARE")}
    (raw / "actions").mkdir()
    for d in range(0, len(DAYS), 4):
        out = io.StringIO("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n")
        out.seek(0, 2)
        for e, (symbol, text) in notices.items():
            listed = {e} if d <= e < d + 30 else set()
            if symbol == "MOVED" and d <= 284:
                listed = {292} if 292 < d + 30 else set()                   # first announced for day 292
            for x in listed:
                out.write(f"EQ,{symbol},x,,,,{DAYS[x]:%d/%m/%Y},,,{text}\n")
        (raw / "actions" / f"{DAYS[d]:%Y%m%d}.csv").write_text(out.getvalue())
    (raw / "symbolchange.csv").write_text("a,b,c,d\nx,OLDNAME,NEWNAME,01-JAN-2013\n")
    folder = tmp_path_factory.mktemp("panel")
    log = build(raw, folder, workers=0)
    p = Panel(folder)
    p.log, p.where = log, {s: j for j, s in enumerate(p.symbols)}
    return p


def total(p, name, a=253, b=None):
    return float(np.prod(1 + np.asarray(p.ret[a:b, p.where[name]], float)) - 1)


@pytest.mark.parametrize("name", ["BONUS", "SPECIAL", "RIGHTS", "MOVED", "SILENT"])
def test_the_event_does_not_look_like_a_gain_or_a_loss(panel, name):
    assert total(panel, name) == pytest.approx(0, abs=1e-4)


def test_spin_off_is_carried_at_the_days_average_price(panel):
    assert total(panel, "SPINOFF") == pytest.approx(110 / 115 - 1, abs=1e-4)


def test_a_real_crash_is_kept(panel):
    assert total(panel, "CRASH") == pytest.approx(40 / 90 - 1, abs=1e-4)


def test_a_holder_paid_out_in_cash_does_not_ride_the_empty_shell(panel):
    assert total(panel, "CASHOUT") == pytest.approx(0, abs=1e-4)
    assert not panel.member[320:, panel.where["CASHOUT"]].any()
    assert panel.log["cashed_out"] == [[str(DAYS[295].date()), "CASHOUT"]]


def test_a_postponed_dividend_is_counted_once(panel):
    assert panel.ret[292, panel.where["MOVED"]] == pytest.approx(0, abs=1e-6)


def test_delisted_and_renamed_companies(panel):
    assert "GONE" in panel.where and "NEWNAME" in panel.where and "OLDNAME" not in panel.where
    assert panel.traded[:300, panel.where["GONE"]].all() and not panel.traded[300:, panel.where["GONE"]].any()
    assert panel.traded[:, panel.where["NEWNAME"]].all()


def test_only_shares_and_only_with_a_year_of_history(panel):
    assert not any("RE" in s and "-" in s for s in panel.symbols)
    assert not panel.member[:252].any() and panel.member[270].sum() == 10
