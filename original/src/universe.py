"""Which stock list the scanners read.

master_universe.txt  - the full candidate list (Nifty Midcap 100). Never
                       overwritten by the liquidity filter.
liquid_universe.txt  - output of update_universe.py: master filtered for
                       turnover. Preferred when present.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER_FILE = os.path.join(ROOT, "master_universe.txt")
LIQUID_FILE = os.path.join(ROOT, "liquid_universe.txt")


def universe_file():
    """Path the scanners should read, decided at call time."""
    return LIQUID_FILE if os.path.exists(LIQUID_FILE) else MASTER_FILE
