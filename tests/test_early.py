import numpy as np
import pandas as pd
import pytest

from alphaquality import prepare
from alphaquality.data import early
from alphaquality.data.actions import old_face_value, parse
from alphaquality.data.panel import assemble

D = np.datetime64


def test_percentages_are_of_the_face_value():
    assert parse("Agm/Div.170%/Spl Div.600%", face=5).dividend == pytest.approx(38.5)      # Infosys, May 2006
    assert parse("Agm/Dividend-45%").dividend == 0                                         # unknown without a face value
    assert parse("Dividend Rs 3 (30%)", face=10).dividend == 3                             # rupees win
    assert old_face_value("Fv Split Rs.10/- To Rs.2/") == 10 and old_face_value("Dividend 20%") is None


def test_face_value_of_the_day_not_of_today():
    row = lambda day, text, face: dict(symbol="X", exDate=day, subject=text, faceVal=face)
    rows = [row("01-Jul-2006", "Dividend 50%", "2"), row("01-Oct-2008", "Fv Split Rs.10/- To Rs.2/-", "2"),
            row("01-Jul-2009", "Dividend 50%", "2"), row("01-Jul-1997", "Dividend 50%", "1")]
    out = early.notices({}, rows=rows[:3], later={})
    assert [out["X", D(d)][0].dividend for d in ("2006-07-01", "2009-07-01")] == [5.0, 1.0]
    assert out["X", D("2008-10-01")][0].ratio == 5
    assert early.notices({}, rows=rows[3:], later={})["X", D("1997-07-01")][0].dividend == 5     # Rs 10 was the minimum


def test_price_limits_of_the_time(tmp_path, monkeypatch):
    dates = np.array(["2001-06-27", "2001-06-29", "2001-07-02", "2001-07-03"], "datetime64[D]")
    pd.DataFrame(dict(Date=["2001-06-27", "2001-06-28", *dates[1:].astype(str)])).to_csv(tmp_path / "iima_four_factor_daily.csv")
    monkeypatch.setattr(early, "RAW", tmp_path)
    limit, everyone = early.widest(dates, np.array([[100.0, 15.0, 5.0]] * 4), np.ones((4, 3), int))
    assert limit[1].tolist() == pytest.approx([0.36, 0.60, 1.50])      # one market day is missing before this session
    assert limit[3].tolist() == pytest.approx([np.log(1.28)] * 3)
    assert everyone[:, 0].tolist() == [True, True, False, False]


def table(rows):
    f = pd.DataFrame(rows, columns=["symbol", "series", "date", "open", "high", "low", "close"])
    f = f.astype(dict.fromkeys(["open", "high", "low", "close"], float))
    return f.assign(isin="", prev=f["close"], qty=100.0, value=(f["low"] + f["high"]) * 50, date=pd.to_datetime(f["date"]))


def test_the_main_line_wins_and_empty_prices_are_mended():
    t = table([("A", "EQ", "2000-01-03", 10, 11, 9, 10), ("A", "BE", "2000-01-03", 12, 13, 11, 12), ("A", "BE", "2000-01-04", 12, 13, 11, 12)])
    assert early.main_line(t)["series"].tolist() == ["EQ", "BE"]
    t.loc[0, ["open", "high", "low"]], t.loc[0, "value"] = 0.0, 1010.0
    fixed = early.mend(t).iloc[0]
    assert (fixed.open, fixed.high, fixed.low) == pytest.approx((10.1, 10.1, 10.0))


@pytest.mark.parametrize("name, day, expected", [
    ("stray first trade", (10, 101, 10, 101), 0.01),       # one odd print, then normal trading
    ("split", (50, 51, 50, 50.5), 0.01),                   # everything at half the price
])
def test_jumps_are_judged_by_the_average_price(tmp_path, name, day, expected):
    days = pd.bdate_range("2003-01-01", periods=300)
    rows = [("A", "EQ", d, 100, 100, 100, 100) for d in days[:290]] + [("A", "EQ", days[290], *day)] + [
        ("A", "EQ", d, day[3], day[3], day[3], day[3]) for d in days[291:]]
    t = table(rows)
    t.loc[290, "value"] = 100.0 * day[3]
    widest = lambda dates, base, gap: (np.full(base.shape, 0.25), np.zeros((len(dates), 1), bool))
    assemble(t, [], lambda names: {}, tmp_path, widest=widest)
    assert np.load(tmp_path / "ret.npy")[290, 0] == pytest.approx(expected, abs=1e-3)


def test_missing_sessions_are_part_of_the_next_return(tmp_path, monkeypatch):
    pd.DataFrame(dict(Date=["1997-10-01", "1997-10-03", "1997-10-06"], SMB=0.0, HML=0.0, WML=0.0, MF=[1.0, 2.0, 3.0], RF=0.0)
                 ).to_csv(tmp_path / "iima_four_factor_daily.csv", index=False)
    monkeypatch.setattr(prepare, "RAW", tmp_path)
    f = prepare.factors(np.array(["1997-10-01", "1997-10-06"], "datetime64[D]"))
    assert f["MF"].tolist() == pytest.approx([0.01, 1.02 * 1.03 - 1])
