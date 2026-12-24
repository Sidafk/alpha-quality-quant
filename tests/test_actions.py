"""Every string below is a real notice taken from NSE's archive files."""
import pytest

from alphaquality.data.actions import parse


@pytest.mark.parametrize("text, ratio", [
    ("BONUS 1:1", 2.0),
    ("BONUS 3:1", 4.0),
    ("BON1:1/FV SPLT RS10TO RS5", 4.0),
    ("BONUS 1:1/DIV-RS 29      ", 2.0),
    ("FV SPLIT RS.10 TO RE.1", 10.0),
    ("FV SPLT FRM RS 10 TO RS 2", 5.0),
    ("FVSPLT FRM RS 2 TO RE 1  ", 2.0),
    ("FVSPLT FRM RS10 TO RS 5  ", 2.0),
    ("FV SPLIT RS.10/- TO RE.1/-", 10.0),
    ("FV SPLT FRM RS 10 TO 2", 5.0),
    ("FVSPLTFRM10TO2", 5.0),
    ("SCH OF AGMT-BONUS DEB 1:1", 1.0),
    ("Annual General Meeting   ", 1.0),
    ("INTEREST PAYMENT", 1.0),
])
def test_split_and_bonus_ratios(text, ratio):
    assert parse(text).ratio == pytest.approx(ratio)


@pytest.mark.parametrize("text, dividend", [
    ("DIVIDEND-RE.1/- PER SHARE", 1.0),
    ("AGM/DIV-RS.3.50 PER SHARE", 3.5),
    ("AGM/DIV-RE.0.60 PER SHARE", 0.6),
    ("DIVIDEND-RE .75 PER SHARE", 0.75),          # 75 paise, not 75 rupees
    ("FIN DIV-RS.2.70 PER SHARE", 2.7),
    ("DIV - RS 6.05 PER SHARE  ", 6.05),
    ("BONUS 1:1/DIV-RS 29      ", 29.0),
    ("SPL INT DIV-RS.40/- PR SH", 40.0),
    ("DIV- FIN RS.6.5+SPL RS.60", 66.5),
    ("INT DIV-RS 29/- PER SHARE", 29.0),
    ("FV SPLT FRM RS 10 TO RS 2", 0.0),
    ("EGM", 0.0),
])
def test_dividends(text, dividend):
    assert parse(text).dividend == pytest.approx(dividend)


@pytest.mark.parametrize("text, unpriced", [
    ("RIGHTS 307:50@PREM RS.25", True),
    ("RHTS 13:4 @ PREMIUM RS.35", True),
    ("DIV RE 1 + RIGHTS 5:6", True),
    ("SCHEME OF ARRANGEMENT", True),
    ("DEMERGER", True),
    ("SCH OF AGMT-BONUS DEB 1:1", True),
    ("CAPITAL REDUCTION", True),
    ("BONUS 1:1", False),
    ("AGM/DIV-RS 35 PER SHARE", False),
    ("BUYBACK", False),
])
def test_value_leaving_by_an_unknown_amount(text, unpriced):
    assert parse(text).unpriced is unpriced
