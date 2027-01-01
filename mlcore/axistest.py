"""How right were the Axis page's signals on every recorded day? Its code is kept locked; only the scores come out."""
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
from nacl.secret import SecretBox

from . import data, features

HORIZONS = [1, 5, 15, 30, 60]
NEW_FROM = "2026-12-24"
ROOTS = ["NIFTY", "BANKNIFTY", "SENSEX"]


def unlock():
    name = features.private.NAME
    source = open(name, "rb").read() if os.path.exists(name) else data.raw(name)
    with open("axis.locked", "rb") as f:
        code = SecretBox(hashlib.sha256(source).digest()).decrypt(f.read())
    os.makedirs("work", exist_ok=True)
    with open("work/axis.js", "wb") as f:
        f.write(code)


def flat_price(doc):
    for syms in doc.values():
        for a in syms.values():
            return features.price_readings(a[data.P]).reshape(data.T * 6)
    return None


def one_day(date, files, root):
    exps = sorted(e for e in (n[len(root) + 8:-8] for n in files if n.startswith(f"{root}/option-")) if e >= date)
    want = [f"{root}/spot.json.gz", f"{root}/futures.json.gz"] + ([f"{root}/option-{exps[0]}.json.gz"] if exps else [])
    if not exps or any(w not in files for w in want):
        return None
    folder = f"work/axis/{date}"
    os.makedirs(f"{folder}/{root}", exist_ok=True)

    def save(n):
        with open(f"{folder}/{n}", "wb") as f:
            f.write(data.raw(f"days/{date}/{n}"))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(save, want))
    done = subprocess.run(["node", "work/axis.js", folder, date, root], capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise RuntimeError(f"{root} {date}: {done.stderr[-800:]}")
    out = json.loads(done.stdout)
    spot = flat_price(data.parse(data.get(f"days/{date}/{root}/spot.json.gz")))
    fut = data.parse(data.get(f"days/{date}/{root}/futures.json.gz"))
    keys = sorted((k for k in fut if k[1][-10:] >= date), key=lambda k: k[1][-10:])
    fut = flat_price({keys[0]: fut[keys[0]]}) if keys else None
    for n in want:
        os.remove(f"{folder}/{n}")
    if spot is None or fut is None or np.isfinite(spot).sum() < 1800:
        return None
    return {"date": date, "signals": out["signals"], "index": spot, "future": fut}


def moves(flat, minute, horizon):
    """Points from 10 seconds into the next minute to `horizon` minutes later: what could have been acted on."""
    entry = (minute + 1) * 6 + 1
    if entry + horizon * 6 >= data.T * 6:
        return np.nan
    return float(flat[entry + horizon * 6] - flat[entry])


def share(pairs):
    p = [way * m for way, m in pairs if np.isfinite(m) and m != 0]
    return (100 * sum(x > 0 for x in p) / len(p), len(p), float(np.mean(p))) if p else None


def chance(days, which, horizon, rng):
    """The same number of signals, the same directions, at random minutes of the same days: 95 out of 100 fall below this."""
    got = []
    table = [np.array([moves(d[which], m, horizon) for m in range(15, 375)]) for d in days]
    for _ in range(400):
        pairs = []
        for d, t in zip(days, table):
            for s, i in zip(d["signals"], rng.integers(0, len(t), len(d["signals"]))):
                pairs.append((s["way"], t[i]))
        got.append(share(pairs)[0])
    return float(np.quantile(got, 0.95))


def run(report):
    unlock()
    today = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    listed = {d: f for d, f in data.days().items() if d < today}
    rng = np.random.default_rng(3)
    report("# Axis signals on every recorded day (default settings)")
    for root in ROOTS:
        days = [x for x in (one_day(d, f, root) for d, f in listed.items()) if x]
        total = sum(len(d["signals"]) for d in days)
        report(f"\n## {root}: {len(days)} days, {total} signals ({total / max(len(days), 1):.1f} a day)")
        if not total:
            continue
        seen = [s["way"] * s["seen"] for d in days for s in d["signals"] if s["seen"] not in (None, 0)]
        report(f"As the screen counts it (from the signal minute's close, 5 minutes on): {100 * np.mean([x > 0 for x in seen]):.1f}% of {len(seen)}, average {np.mean(seen):+.2f} points.")
        report("\n| | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
        for which in ("index", "future"):
            cells, bar, points = [], [], []
            for h in HORIZONS:
                got = share([(s["way"], moves(d[which], s["m"], h)) for d in days for s in d["signals"]])
                cells.append(f"{got[0]:.1f}% ({got[1]})" if got else "-")
                points.append(f"{got[2]:+.2f}" if got else "-")
                bar.append(f"{chance(days, which, h, rng):.1f}%")
            report(f"| {which}: right, acting the next minute | " + " | ".join(cells) + " |")
            report(f"| {which}: luck alone reaches (95 of 100 below) | " + " | ".join(bar) + " |")
            report(f"| {which}: average points a signal | " + " | ".join(points) + " |")
        for label, group in (("days before " + NEW_FROM, [d for d in days if d["date"] < NEW_FROM]), ("days from " + NEW_FROM, [d for d in days if d["date"] >= NEW_FROM])):
            cells = []
            for h in HORIZONS:
                got = share([(s["way"], moves(d["index"], s["m"], h)) for d in group for s in d["signals"]])
                cells.append(f"{got[0]:.1f}% ({got[1]})" if got else "-")
            report(f"| index, {label} | " + " | ".join(cells) + " |")
