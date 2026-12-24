"""Read NSE's free-text corporate-action notices.

NSE's PREVCLOSE is not adjusted: on a 1:1 bonus the raw price simply halves.
Left alone, that looks like a crash to any momentum signal, so every split and
bonus has to be undone and every dividend added back.

`parse` reads one notice, for example "BONUS 1:1/DIV-RS 29" or
"FV SPLT FRM RS 10 TO RS 2", and returns the pieces that change the price.
"""
import re
from dataclasses import dataclass

NUM = r"(\d+(?:\.\d+)?|\.\d+)"

_BONUS = re.compile(r"BON(?!D)(?:US)?[^0-9/]*" + NUM + r"\s*:\s*" + NUM)
_NOT_SHARES = re.compile(r"BON(?:US)?[^/]*(?:DEB|NCRPS|PREF)")   # bonus debentures or preference shares
_SPLIT = re.compile(
    r"(?:SPL|SUB[\s-]*DIV|CONSOL)[^/0-9]*" + NUM + r"[^/0-9]*TO\s*(?:RS|RE)?\s*\.?\s*" + NUM
)
_RIGHTS = re.compile(r"R(?:IGHT|GHT|HT|H)S?[^0-9/]*\d+\s*:\s*\d+")
_SPIN_OFF = re.compile(r"DE-?MERG|\bSCH(?:EME|M)?\b|ARRANG|SPIN|HIVE|REDUC|RED(?:N|TN|CTN)\b")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")          # the dot in "DIV.170%" is an abbreviation
_RUPEES = re.compile(r"(RS|(?<!A)RE|INR|₹)(\.?)\s*" + NUM)   # (?<!A) skips "SHARE"


@dataclass(frozen=True)
class Action:
    ratio: float = 1.0        # new shares per old share from splits and bonuses
    dividend: float = 0.0     # rupees per share held before the ex-date
    unpriced: bool = False    # value left the share by an amount the notice does not give


def _amount(unit, dot, number):
    """'RS.75' is 75 rupees, but 'RE.75' is 75 paise: 'RE' is only used for one rupee or less."""
    value = float(number)
    return float("0." + number) if unit == "RE" and dot and value > 1 and "." not in number else value


def parse(purpose, face=None):
    """Read one PURPOSE string. Unrecognised text returns a no-op Action.

    `face` is the share's face value on that day. Older notices quote dividends as a percentage of it.
    """
    text = re.sub(r"\s+", " ", str(purpose).upper().replace("/-", " ")).strip()

    # Rights issues: the notice leaves out the face value, so the issue price is unknown.
    # Spin-offs, capital reductions and bonus debentures give no value at all.
    if _RIGHTS.search(text) or _SPIN_OFF.search(text) or _NOT_SHARES.search(text):
        return Action(unpriced=True)

    ratio, dividend = 1.0, 0.0
    m = _BONUS.search(text)
    if m and float(m[2]) > 0:
        ratio *= (float(m[1]) + float(m[2])) / float(m[2])
    m = _SPLIT.search(text)
    if m and float(m[2]) > 0:
        ratio *= float(m[1]) / float(m[2])
    if re.search(r"DIV|DVD", text):
        rest = _BONUS.sub(" ", _SPLIT.sub(" ", text))
        dividend = sum(_amount(*x) for x in _RUPEES.findall(rest))
        if face and not dividend:
            dividend = sum(map(float, _PERCENT.findall(rest))) / 100 * face
    return Action(ratio, dividend)


def old_face_value(purpose):
    """The face value before a split, or None if the notice is about something else."""
    m = _SPLIT.search(re.sub(r"\s+", " ", str(purpose).upper().replace("/-", " ")))
    return float(m[1]) if m else None
