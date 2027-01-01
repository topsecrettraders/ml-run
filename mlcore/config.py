"""Settings. Change a number here, push, and run again."""
import os

HORIZONS = [1, 3, 5, 10, 15, 30]        # minutes ahead
TARGET, STOP, TARGET_WAIT = 20, 20, 30  # NIFTY points, and minutes to reach either
COST_POINTS = 5.0                       # a signal counts only if the move beats this (ASSUMPTION: change to your cost)
WINDOWS = [1, 3, 5, 10, 15, 30, 60, 120]
RANGES = list(range(1, 41)) + [999]     # strikes on each side of ATM; 999 = all
OFFSETS = list(range(-40, 41))
SLOTS = ["C", "N", "M", "O1", "O2", "O3", "O4", "O5"]   # current, next, monthly, the others by nearness
PREFERENCE = {"C": 1.0, "M": 0.97, "N": 0.95}           # small preference only; other expiries 0.9
# which index: NIFTY unless the run says otherwise
INDEX = os.environ.get("INDEX") or "NIFTY"
ROOT, CONS = INDEX, {"NIFTY": "NIFTY50", "BANKNIFTY": "BANKNIFTY", "SENSEX": "SENSEX"}[INDEX]
TOP_STOCKS = 5 if INDEX == "BANKNIFTY" else 10
SUFFIX = "" if INDEX == "NIFTY" else "_" + INDEX.lower()
