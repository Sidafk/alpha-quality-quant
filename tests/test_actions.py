"""Every string below is a real notice taken from NSE's archive files."""
import pytest

from alphaquality.data.actions import parse, price_factor


@pytest.mark.parametrize("text, ratio", [
    ("BONUS 1:1", 2.0),
    ("BONUS 3:1", 4.0),
    ("BONUS 1:1/DIV-RS 29      ", 2.0),
    ("FV SPLIT RS.10 TO RE.1", 10.0),
    ("FV SPLT FRM RS 10 TO RS 2", 5.0),
    ("FVSPLT FRM RS 2 TO RE 1  ", 2.0),
    ("FVSPLT FRM RS10 TO RS 5  ", 2.0),
    ("Annual General Meeting   ", 1.0),
    ("INTEREST PAYMENT", 1.0),
])
def test_split_and_bonus_ratios(text, ratio):
    assert parse(text).ratio == pytest.approx(ratio)


@pytest.mark.parametrize("text, dividend", [
    ("DIVIDEND-RE.1/- PER SHARE", 1.0),
    ("AGM/DIV-RS.3.50 PER SHARE", 3.5),
    ("AGM/DIV-RE.0.60 PER SHARE", 0.6),
    ("FIN DIV-RS.2.70 PER SHARE", 2.7),
    ("DIV - RS 6.05 PER SHARE  ", 6.05),
    ("BONUS 1:1/DIV-RS 29      ", 29.0),
    ("FV SPLT FRM RS 10 TO RS 2", 0.0),
    ("EGM", 0.0),
])
def test_dividends(text, dividend):
    assert parse(text).dividend == pytest.approx(dividend)


def test_bonus_halves_the_old_price():
    assert price_factor(parse("BONUS 1:1"), 3514.10) == pytest.approx(0.5)


def test_rights_use_the_theoretical_ex_rights_price():
    a = parse("RIGHTS 1:4 @ PREMIUM RS 60")
    assert a.rights == (1.0, 4.0, 60.0)
    assert price_factor(a, 100.0) == pytest.approx((4 * 100 + 60) / (5 * 100))
