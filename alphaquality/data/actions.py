"""Turn NSE's free-text corporate-action notices into price-adjustment factors.

NSE's PREVCLOSE is not adjusted: on a 1:1 bonus the raw price simply halves.
Left alone, that looks like a crash to any momentum signal, so every split,
bonus and rights issue has to be undone, and dividends added back.

`parse` reads one notice, for example "BONUS 1:1/DIV-RS 29" or
"FV SPLT FRM RS 10 TO RS 2", and returns the pieces that change the price.
"""
import re
from dataclasses import dataclass

NUM = r"(\d+(?:\.\d+)?|\.\d+)"
RUPEES = r"(?:RS|RE|INR|₹)\s*\.?\s*"

_BONUS = re.compile(r"BONUS[^0-9/]*" + NUM + r"\s*:\s*" + NUM)
_SPLIT = re.compile(
    r"(?:SPL|SUB[\s-]*DIV|CONSOL|F\.?V\.?)[^/]*?" + RUPEES + NUM + r"[^/]*?TO\s*" + RUPEES + NUM
)
_RIGHTS = re.compile(r"R(?:IGHTS?|GHTS|HTS)[^0-9]*" + NUM + r"\s*:\s*" + NUM + r"(.*)")
_PREMIUM = re.compile(r"(?:@|PREM[A-Z]*|PRM)[^0-9.]*" + NUM)
_DEMERGER = re.compile(r"DEMERG|SPIN|SCHEME|ARRANGEMENT|HIVE")
_DIV_PCT = re.compile(NUM + r"\s*%")
_DIV_RS = re.compile(RUPEES + NUM)
_DIV_WORD = re.compile(r"DIV|DVD")


@dataclass(frozen=True)
class Action:
    ratio: float = 1.0        # new shares per old share from splits and bonuses
    dividend: float = 0.0     # rupees per share held before the ex-date
    rights: tuple = ()        # (new, held, premium) when a rights issue goes ex
    demerger: bool = False    # value leaves the share by an unknown amount


def parse(purpose, face_value=None):
    """Read one PURPOSE string. Unrecognised text returns a no-op Action."""
    text = re.sub(r"\s+", " ", str(purpose).upper()).strip()
    ratio, dividend, rights, demerger = 1.0, 0.0, (), False

    m = _BONUS.search(text)
    if m and "DEB" not in text and "PREF" not in text:  # bonus debentures are not shares
        new, held = float(m[1]), float(m[2])
        if held > 0:
            ratio *= (new + held) / held

    m = _SPLIT.search(text)
    if m and float(m[2]) > 0:
        ratio *= float(m[1]) / float(m[2])

    m = _RIGHTS.search(text)
    if m:
        prem = _PREMIUM.search(m[3])
        rights = (float(m[1]), float(m[2]), float(prem[1]) if prem else 0.0)

    if _DEMERGER.search(text):
        demerger = True

    # Dividends: each part between slashes is its own payment ("FIN DIV-RS 2 + SPL DIV-RS 3")
    if _DIV_WORD.search(text) and not rights:
        part = _BONUS.sub(" ", _SPLIT.sub(" ", text))
        amounts = [float(x) for x in _DIV_RS.findall(part)]
        if amounts:
            dividend = sum(amounts)
        elif face_value:
            dividend = sum(float(x) for x in _DIV_PCT.findall(part)) / 100 * face_value
    return Action(ratio, dividend, rights, demerger)


def price_factor(action, prev_close):
    """Multiply prices before the ex-date by this to make them comparable.

    Dividends are not included here; they are added to the return instead.
    """
    f = 1.0 / action.ratio
    if action.rights and prev_close > 0:
        new, held, premium = action.rights
        issue = premium + 0.0
        if 0 < issue < prev_close:  # theoretical ex-rights price
            f *= (held * prev_close + new * issue) / ((held + new) * prev_close)
    return f
