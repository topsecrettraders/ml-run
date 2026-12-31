"""Build the values for every day, then walk forward: learn from past days only, test on the next day.
Three models are run side by side: all values, price and time only, and all values with shuffled answers (pure luck)."""
import os
import shutil
import time

import lightgbm as lgb
import numpy as np

from . import data, features
from .config import (CONS, COST_POINTS, HORIZONS, PREFERENCE, ROOT, STOP, TARGET, TARGET_WAIT, TOP_STOCKS)
from .data import T

WORK = "work"
TARGETS = [f"{h}m" for h in HORIZONS] + [f"target{TARGET}"]
WAIT = HORIZONS + [TARGET_WAIT]
PARAMS = {"objective": "multiclass", "num_class": 3, "num_leaves": 15, "max_depth": 4, "learning_rate": 0.02,
          "min_data_in_leaf": 200, "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1,
          "lambda_l2": 5.0, "max_bin": 63, "verbosity": -1, "seed": 7, "num_threads": os.cpu_count() or 2}
ROUNDS = 120
VARIANTS = ["all values", "price and time only", "shuffled answers"]


# ---------------------------------------------------------------- answers
def outcomes(six):
    """[T, targets] points moved. Entry is 10 to 20 seconds into the minute after the signal."""
    flat = six.reshape(T * 6)
    out = np.full((T, len(TARGETS)), np.nan)
    for t in range(T - 1):
        entry = (t + 1) * 6 + 1
        for j, h in enumerate(HORIZONS):
            if entry + h * 6 < T * 6:
                out[t, j] = flat[entry + h * 6] - flat[entry]
        path = flat[entry + 1: entry + TARGET_WAIT * 6 + 1] - flat[entry]
        hit = np.nonzero((path >= TARGET) | (path <= -STOP))[0]
        if len(hit):
            out[t, -1] = TARGET if path[hit[0]] > 0 else -STOP
        elif len(path) == TARGET_WAIT * 6:
            out[t, -1] = path[-1]
    return out


def classes(move, j):
    """0 down, 1 flat, 2 up."""
    up = TARGET if j == len(HORIZONS) else COST_POINTS
    down = STOP if j == len(HORIZONS) else COST_POINTS
    eps = 1e-6 if j == len(HORIZONS) else 0
    return np.where(move > up - eps, 2, np.where(move < -(down - eps), 0, 1))


def zscore(x):
    have = np.isfinite(x)
    n = have.sum(axis=0)
    x0 = np.where(have, x, 0).astype(np.float64)
    mean = x0.sum(axis=0) / np.maximum(n, 1)
    x0 = np.where(have, x0 - mean, 0)
    std = np.sqrt((x0 ** 2).sum(axis=0) / np.maximum(n, 1))
    z = np.where(std > 1e-9, x0 / np.where(std > 1e-9, std, 1), 0)
    return np.clip(z, -4, 4).astype(np.float32), n


# ---------------------------------------------------------------- build
def build(report):
    days = data.days()
    cons = {}
    for date in days:
        rows = (data.get(f"days/{date}/constituents.json") or {}).get(CONS)
        if rows:
            cons[date] = {r["symbol"]: float(r.get("weight_pct") or 0) for r in rows}
    if not cons:
        raise RuntimeError("no constituents file in any day")
    first = cons[min(cons)]
    members = sorted({s for w in cons.values() for s in w})
    top = sorted(first, key=lambda s: -first[s])[:TOP_STOCKS]

    built, names, weights, prev = [], {}, first, None
    for date, files in days.items():
        weights = cons.get(date, weights)
        try:
            data.prefetch([f"days/{date}/{f}" for f in files
                           if f.startswith(ROOT + "/") or (f.startswith("stocks/") and f[7:-8] in members)])
            day = features.build_day(date, files, members, weights, top, prev)
        except Exception as e:
            report(f"- {date} left out: {type(e).__name__}: {str(e)[:200]}")
            continue
        if day is None:
            report(f"- {date} left out: price or expiry data too short")
            continue
        folder = os.path.join(WORK, date)
        os.makedirs(folder, exist_ok=True)
        for block, (cols, x) in day.pop("blocks").items():
            if block not in names:
                names[block] = cols
            elif names[block] != cols:
                raise RuntimeError(f"columns of {block} differ on {date}")
            np.save(os.path.join(folder, block + ".npy"), np.asfortranarray(x))   # columns are read one by one
        prev = day["close"]
        built.append(day)
        print(f"built {date} ({len(built)})", flush=True)

    # size against the usual for that minute, from earlier days only
    if "C.range" in names:
        total, count = 0, 0
        for day in built:
            path = os.path.join(WORK, day["date"], "C.range.npy")
            x = np.load(path) if os.path.exists(path) else np.full((T, len(names["C.range"])), np.nan, np.float32)
            usual = total / np.maximum(count, 1)
            rel = np.where(count > 0, (x - usual) / (np.abs(usual) + 1), np.nan)
            np.save(os.path.join(WORK, day["date"], "usual.npy"), np.asfortranarray(rel.astype(np.float32)))
            total = total + np.nan_to_num(x.astype(np.float64))
            count = count + np.isfinite(x)
        names["usual"] = [n + "|against usual" for n in names["C.range"]]
    return built, names


class Store:
    """Columns of all blocks in one fixed order, read from disk when asked."""

    def __init__(self, days, names):
        self.days = days
        self.blocks = ["price"] + sorted(b for b in names if b != "price")
        self.names = [n for b in self.blocks for n in names[b]]
        self.size = [len(names[b]) for b in self.blocks]
        self.start = np.cumsum([0] + self.size)

    def block(self, date, i):
        path = os.path.join(WORK, date, self.blocks[i] + ".npy")
        if not os.path.exists(path):
            return np.full((T, self.size[i]), np.nan, np.float32)
        return np.load(path, mmap_mode="r")

    def take(self, dates, cols):
        which = np.searchsorted(self.start, cols, side="right") - 1
        out = np.empty((len(dates) * T, len(cols)), np.float32)
        for i in np.unique(which):
            sel = which == i
            local = cols[sel] - self.start[i]
            for d, date in enumerate(dates):
                out[d * T:(d + 1) * T, sel] = self.block(date, i)[:, local]
        return out


def screen(store, days, Y, Ys):
    """For every day and value: how it moved with the answers that day. [days, columns, 4 * targets]."""
    stats = np.zeros((len(days), len(store.names), 4 * len(TARGETS)), np.float32)
    for d, day in enumerate(days):
        answers = np.concatenate([Y[d], np.abs(Y[d]), Ys[d], np.abs(Ys[d])], axis=1)
        zy, n = zscore(answers)
        zy /= np.maximum(n, 1)
        for i in range(len(store.blocks)):
            zx, _ = zscore(store.block(day["date"], i))
            stats[d, store.start[i]:store.start[i + 1]] = zx.T @ zy
    return stats


def select(store, stats, train_idx, k_signed, k_size, pref, sample_dates, price_cols):
    """The values that moved with the answer on most past days, dropping near copies."""
    chosen = list(price_cols)
    for k, keep in ((k_signed, 220), (k_size, 70)):
        part = stats[train_idx, :, k]
        score = np.abs(part.mean(axis=0)) / (part.std(axis=0) + 0.03) * pref
        score[price_cols] = 0
        cand = np.argsort(-score)[:1200]
        z, _ = zscore(store.take(sample_dates, cand)[::3])
        corr = np.abs(z.T @ z) / len(z)
        picked = []
        for i in range(len(cand)):
            if score[cand[i]] <= 0 or len(picked) >= keep:
                break
            if not picked or corr[i, picked].max() < 0.92:
                picked.append(i)
        chosen += [c for c in cand[picked] if c not in set(chosen)]
    return np.array(chosen)


def fit(X, y, contri):
    keep = np.isfinite(y)
    params = dict(PARAMS, feature_contri=contri)
    return lgb.train(params, lgb.Dataset(X[keep], y[keep].astype(int), params={"feature_pre_filter": False}), ROUNDS)


def trades(edge, level, move, j, dates, expiry_days):
    """One position at a time: after a signal, wait until its time is over."""
    out = []
    for d, date in enumerate(dates):
        free = 0
        for t in range(T):
            i = d * T + t
            if t < free or not np.isfinite(move[i]) or abs(edge[i]) <= level[i]:
                continue
            side = 1 if edge[i] > 0 else -1
            out.append((date, t, side, side * move[i] - COST_POINTS, expiry_days[date]))
            free = t + WAIT[j]
    return out


def summary(tr, dates):
    if not tr:
        return {"n": 0, "right": 0, "avg": 0.0, "total": 0.0, "plus": 0, "traded": 0}
    pts = np.array([x[3] for x in tr])
    by_day = {d: sum(x[3] for x in tr if x[0] == d) for d in dates if any(x[0] == d for x in tr)}
    return {"n": len(tr), "right": 100 * float((pts > 0).mean()), "avg": float(pts.mean()), "total": float(pts.sum()),
            "plus": sum(v > 0 for v in by_day.values()), "traded": len(by_day)}


def level_study(report, days):
    """When the price first reaches a level, does it turn back more often than at an ordinary price?"""
    rng = np.random.default_rng(3)

    def count(series, day):
        flat = day["six"].reshape(T * 6)
        spot = day["spot"]
        turned = broke = free = 0
        for t in range(1, T - 2):
            if t < free:                                  # one test at a time, so the same move is not counted twice
                continue
            # the price itself must have come to the line: both minutes are measured from where the line is now
            if not (abs(spot[t] - series[t]) <= 8 < abs(spot[t - 1] - series[t])):
                continue
            side = 1 if spot[t - 1] > series[t] else -1      # the side it came from
            path = (flat[(t + 1) * 6 + 1: (t + 31) * 6 + 1] - flat[(t + 1) * 6]) * side
            hit = np.nonzero(np.abs(path) >= 20)[0]
            if len(hit):
                turned += path[hit[0]] > 0
                broke += path[hit[0]] < 0
                free = t + 30
        return turned, broke

    report("\n## Do the levels work?\nPrice reaches a level (within 8 points). From there, does it move 20 points away from "
           "the level before it moves 20 points through it? 'Ordinary' is the same line shifted by a random 25 to 80 points. "
           "A level helps only if 'turned back' is clearly higher than 'ordinary' and the last column says no.\n\n"
           "| level | times reached | turned back | ordinary | difference | could be luck? |\n|---|---|---|---|---|---|")
    keys = sorted({k for d in days for k in d["levels"]})
    for key in keys:
        t1 = b1 = t0 = b0 = 0
        for day in days:
            series = day["levels"].get(key)
            if series is None:
                continue
            a, b = count(series, day)
            t1, b1 = t1 + a, b1 + b
            for _ in range(10):
                a, b = count(series + rng.choice([-1, 1]) * rng.uniform(25, 80), day)
                t0, b0 = t0 + a, b0 + b
        if t1 + b1 >= 10 and t0 + b0:
            real, usual = 100 * t1 / (t1 + b1), 100 * t0 / (t0 + b0)
            margin = 200 * (usual / 100 * (1 - usual / 100) / (t1 + b1)) ** 0.5   # two standard errors
            report(f"| {key.replace('|', ' ')} | {t1 + b1} | {real:.0f}% | {usual:.0f}% | {real - usual:+.0f} "
                   f"| {'yes' if abs(real - usual) <= margin else 'no'} |")
        else:
            report(f"| {key.replace('|', ' ')} | {t1 + b1} | too few | - | - | - |")


def run(report):
    began = time.time()
    shutil.rmtree(WORK, ignore_errors=True)
    report("# Training report\n")
    days, names = build(report)
    n = len(days)
    report(f"\nDays used: **{n}**" + (f" ({days[0]['date']} to {days[-1]['date']})" if n else ""))
    if n < 9:
        report("Fewer than 9 usable days: not enough to learn from and also test. Nothing was trained.")
        return
    store = Store(days, names)
    report(f"Values per minute: **{len(store.names):,}**. Built in {(time.time() - began) / 60:.0f} minutes.")
    level_study(report, days)
    report("\nSo many levels are tested that one or two 'no' in the last column can appear by chance alone.")

    dates = [d["date"] for d in days]
    Y = np.stack([outcomes(d["six"]) for d in days])
    rng = np.random.default_rng(11)
    Ys = np.stack([np.roll(y, int(rng.integers(90, T - 90)), axis=0) for y in Y])   # same numbers, wrong minutes
    stats = screen(store, days, Y, Ys)
    print("screened", flush=True)

    pref = np.ones(len(store.names))
    for i, name in enumerate(store.names):
        slot = name.split("|")[0]
        if slot in ("C", "N", "M") or slot.startswith("O"):
            pref[i] = PREFERENCE.get(slot, 0.9)
    price_cols = np.arange(store.size[0])

    k0 = max(8, n // 2)
    test_dates = dates[k0:]
    expiry_days = {d["date"]: d["expiry_day"] for d in days}
    nt = len(TARGETS)
    edge = np.full((3, nt, len(test_dates) * T), 0.0)
    level = np.full((3, nt, len(test_dates) * T), np.inf)
    move = np.full((3, nt, len(test_dates) * T), np.nan)
    gains = [dict() for _ in range(nt)]

    for f, k in enumerate(range(k0, n)):
        train_dates = dates[:k]
        sample = train_dates[-6:]
        for j in range(nt):
            for v, variant in enumerate(VARIANTS):
                answers = Ys if v == 2 else Y
                if v == 1:
                    cols = price_cols
                else:
                    cols = select(store, stats, list(range(k)), (2 * nt if v == 2 else 0) + j,
                                  (3 * nt if v == 2 else nt) + j, pref, sample, price_cols)
                contri = [float(pref[c]) for c in cols]
                move_train = answers[:k, :, j].reshape(-1)
                y = np.where(np.isfinite(move_train), classes(move_train, j), np.nan)
                X = store.take(train_dates, cols)
                # how sure it must be is set on the last two training days, with a model that has not seen them
                early = fit(X[:-2 * T], y[:-2 * T], contri)
                p = early.predict(X[-2 * T:])
                need = np.quantile(np.abs(p[:, 2] - p[:, 0]), 0.9)
                model = fit(X, y, contri)
                p = model.predict(store.take([dates[k]], cols))
                span = slice(f * T, (f + 1) * T)
                edge[v, j, span] = p[:, 2] - p[:, 0]
                level[v, j, span] = need
                move[v, j, span] = answers[k, :, j]
                if v == 0:
                    for c, g in zip(cols, model.feature_importance("gain")):
                        gains[j][store.names[c]] = gains[j].get(store.names[c], 0) + float(g)
        print(f"tested {dates[k]} ({f + 1}/{n - k0}), {(time.time() - began) / 60:.0f} min", flush=True)

    report(f"\n## Results on unseen days\nTest days: {len(test_dates)}. A signal counts as right only if the move is bigger than "
           f"the cost of **{COST_POINTS:g} points** (an assumption, set it to your real cost). One position at a time.\n\n"
           "| time frame | model | signals | right | points per signal after cost | total points | days up | verdict |\n"
           "|---|---|---|---|---|---|---|---|")
    passed, kept = [], {}
    for j, target in enumerate(TARGETS):
        res = []
        for v in range(3):
            tr = trades(edge[v, j], level[v, j], move[v, j], j, test_dates, expiry_days)
            res.append(summary(tr, test_dates))
            if v == 0:
                kept[target] = tr
        a, price, luck = res
        good = (a["n"] >= 20 and a["avg"] > 0 and a["avg"] > price["avg"] + 0.5 and a["avg"] > luck["avg"] + 0.5
                and a["plus"] >= 0.6 * max(a["traded"], 1))
        passed += [target] if good else []
        label = target if j < len(HORIZONS) else f"+{TARGET} or -{STOP} first"
        for v, r in enumerate(res):
            verdict = ("**PASS**" if good else "no") if v == 0 else ""
            report(f"| {label} | {VARIANTS[v]} | {r['n']} | {r['right']:.0f}% | {r['avg']:+.1f} | {r['total']:+.0f} "
                   f"| {r['plus']}/{r['traded']} | {verdict} |")
    report(f"\n**Passed: {', '.join(passed) if passed else 'none'}.** With {len(TARGETS)} time frames tried, one pass alone "
           "can still be luck. Trust it only if it keeps passing as more days are added.")

    report("\n## When the signals came (all values)\n| time frame | 9:15-11:00 | 11:00-13:30 | 13:30-15:30 | expiry days |\n|---|---|---|---|---|")
    for target, tr in kept.items():
        parts = [[x[3] for x in tr if x[1] < 105], [x[3] for x in tr if 105 <= x[1] < 255],
                 [x[3] for x in tr if x[1] >= 255], [x[3] for x in tr if x[4]]]
        report(f"| {target.replace('target', 'target ')} | " + " | ".join(f"{np.mean(p):+.1f} ({len(p)})" if p else "-" for p in parts) + " |")

    report("\n## Values the model used most")
    for j, target in enumerate(TARGETS):
        total = sum(gains[j].values()) or 1
        best = sorted(gains[j].items(), key=lambda kv: -kv[1])[:12]
        report(f"\n**{target}**: " + "; ".join(f"{name.replace('|', ' ')} ({100 * g / total:.0f}%)" for name, g in best))
    report(f"\nRun time: {(time.time() - began) / 60:.0f} minutes")
