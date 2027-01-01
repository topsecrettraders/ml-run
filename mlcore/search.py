"""Looks for the best learner it can find, honestly.

Readings come from live/engine.js, the same file the site runs. Many learners of four kinds are tried on the
earlier days; the best few for each time ahead vote together. The last days are held back: they play no part in
the choosing, so what the vote scores there is what to expect. The same search is then repeated on wrong answers,
to show what "the best of many tries" scores when there is nothing to find."""
import base64
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
from nacl.public import PublicKey, SealedBox
from nacl.secret import SecretBox
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from . import data, features
from .bias import HORIZONS, START, cell, outcomes, score, usual_side
from .config import CONS, INDEX, ROOT, SUFFIX, TOP_STOCKS
from .data import P, T
from .slim import slim

warnings.filterwarnings("ignore")
H = len(HORIZONS)
HOLD_FROM = "2026-12-24"      # this day and later: never used for choosing
FIRST_SAID = 5                # days needed before anything is said
FIRST_DEV = 6
STEP = 2                      # learn from every second minute; neighbouring minutes are near copies
LATE = 5                      # minutes: how far the site can be behind the market
DIMS = 30
SEARCH_MINUTES, END_MINUTES = 55, 235
KEEP = 7                      # voters for each time ahead
SETS = ["all", "nospot", "option", "strikes", "windows", "aggfut", "stocks"]
WORKERS = max(1, os.cpu_count() or 1)
# the site can only carry so much: the other indices go without the large "nearest past minutes" learners
LIGHT = INDEX != "NIFTY"

G = {}                        # what the worker processes read (they are forked after it is filled)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def in_set(name, s):
    spot = name.startswith("spot:")
    part = name.split(":")[0]
    if s == "price":
        return spot
    if s == "all":
        return True
    if s == "nospot":
        return not spot
    if s == "option":
        return spot or part == "opt"
    if s == "strikes":
        return spot or name.startswith(("opt:C s", "opt:N s"))
    if s == "windows":
        return spot or name.startswith(("opt:C w", "opt:C all", "opt:N w", "opt:N all", "opt:C most", "opt:N most"))
    if s == "aggfut":
        return spot or part in ("agg", "fut")
    return spot or part in ("stk", "cash", "agg")


# ---------------------------------------------------------------- the days
def fetch_day(date, files, members, cfg_file):
    """Downloads one day, lets the site's own code build the readings. None if the day is too thin."""
    spot = data.parse(data.get(f"days/{date}/{ROOT}/spot.json.gz"))
    spot_a = next((a for syms in spot.values() for a in syms.values()), None)
    fut = data.parse(data.get(f"days/{date}/{ROOT}/futures.json.gz"))
    keys = sorted((k for k in fut if k[1][-10:] >= date), key=lambda k: k[1][-10:])
    fut_a = next(iter(fut[keys[0]].values()), None) if keys else None
    exps = sorted(n[len(ROOT) + 8:-8] for n in files if n.startswith(f"{ROOT}/option-"))
    exps = [e for e in exps if e >= date][:2]
    if spot_a is None or fut_a is None or not exps or data.minutes_with(spot_a, P).sum() < 300:
        return None
    want = [f"{ROOT}/spot.json.gz", f"{ROOT}/futures.json.gz", "constituents.json"]
    want += [f"{ROOT}/option-{e}.json.gz" for e in exps]
    want += [f"stocks/{s}.json.gz" for s in members if f"stocks/{s}.json.gz" in files]
    folder = f"work/days/{date}"

    def save(f):
        blob = data.raw(f"days/{date}/{f}")
        if blob is None:
            return
        os.makedirs(os.path.dirname(f"{folder}/{f}"), exist_ok=True)
        with open(f"{folder}/{f}", "wb") as out:
            out.write(blob)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, want))
    done = subprocess.run(["node", "--max-old-space-size=6144", "live/dump.mjs", folder, date, cfg_file,
                           "work/dump"], capture_output=True, text=True, timeout=900)
    if done.returncode:
        raise RuntimeError(f"readings of {date}: {(done.stderr or done.stdout)[-2000:]}")
    with open("work/dump.json") as f:
        names = json.load(f)["names"]
    x = np.fromfile("work/dump.bin", dtype=np.float32).reshape(len(names), T).T
    six = features.price_readings(fut_a[P])                 # the future is what can be traded
    return {"date": date, "names": names, "x": x, "move": outcomes(six), "late": outcomes(six, LATE), "folder": folder}


def extra():
    """Settings kept out of this code. They are locked with a key only the holder of the private calculations has."""
    key = hashlib.sha256(data.raw(features.private.NAME) if not os.path.exists(features.private.NAME)
                         else open(features.private.NAME, "rb").read()).digest()
    with open("extra.locked", "rb") as f:
        return json.loads(SecretBox(key).decrypt(f.read()))


def load(report):
    kept = extra()
    today = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    days = {d: f for d, f in data.days().items() if d < today}   # a day still being recorded is left alone
    cons = {}
    for date in days:
        rows = (data.get(f"days/{date}/constituents.json") or {}).get(CONS)
        if rows:
            cons[date] = {r["symbol"]: float(r.get("weight_pct") or 0) for r in rows}
    first = cons[min(cons)]
    members = sorted({s for w in cons.values() for s in w})
    top = sorted(first, key=lambda s: -first[s])[:TOP_STOCKS]
    cfg = {"root": ROOT, "cons": CONS, "sums": {k: [a, b] for k, (a, b) in features.F.SUMS.items()}, "members": members, "top": top,
           "weights": cons[max(cons)], "agg": kept["agg"], "bars": kept["bars"]}
    os.makedirs("work", exist_ok=True)
    with open("work/cfg.json", "w") as f:
        json.dump(cfg, f)
    built = []
    for date, files in days.items():
        day = fetch_day(date, files, members, "work/cfg.json")
        if day is None:
            report(f"- {date} left out: too little price data")
            continue
        if built:
            shutil.rmtree(built[-1]["folder"], ignore_errors=True)
        built.append(day)
    names = []
    seen = set()
    for d in built:
        for n in d["names"]:
            if n not in seen:
                seen.add(n)
                names.append(n)
    X = []
    for d in built:
        at = {n: i for i, n in enumerate(d["names"])}
        x = np.full((T, len(names)), np.nan, dtype=np.float32)
        for j, n in enumerate(names):
            if n in at:
                x[:, j] = d["x"][:, at[n]]
        x[~np.isfinite(x)] = np.nan
        X.append(x)
        del d["x"]
    # readings that never change tell nothing
    lo = np.nanmin(np.stack([np.nanmin(x, axis=0) for x in X]), axis=0)
    hi = np.nanmax(np.stack([np.nanmax(x, axis=0) for x in X]), axis=0)
    keep = np.nonzero(np.isfinite(lo) & (hi > lo))[0]
    return built, [names[i] for i in keep], [x[:, keep] for x in X], cfg


# ---------------------------------------------------------------- what a learner is taught with
def train_days(k, window):
    return range(max(0, k - window) if window else 0, k)


def scale_of(tr):
    mean = np.nan_to_num(np.nanmean(tr, axis=0)).astype(np.float32)
    std = np.nan_to_num(np.nanstd(tr, axis=0)).astype(np.float32)
    std[std < 1e-9] = 1
    return mean, std


def scaled(x, mean, std):
    return np.nan_to_num(np.clip((x - mean) / std, -4, 4)).astype(np.float32)


def make_space(setname, window, k, test=True):
    """Scaling and the squeeze to a few numbers, from the training days only."""
    cols = G["sets"][setname]
    tr = np.concatenate([G["X"][d][:, cols] for d in train_days(k, window)], axis=0)
    mean, std = scale_of(tr)
    z = scaled(tr, mean, std)
    pca = PCA(n_components=min(DIMS, len(cols)), svd_solver="randomized", random_state=3).fit(z[::STEP])
    q = pca.transform(z).astype(np.float32)
    squeeze = float(q.std(axis=0).mean() + 1e-9)
    out = {"mean": mean, "std": std, "pmean": pca.mean_.astype(np.float32), "comps": pca.components_,
           "squeeze": squeeze, "q": q / squeeze}
    if test:
        out["te"] = (pca.transform(scaled(G["X"][k][:, cols], mean, std)) / squeeze).astype(np.float32)
    return out


def agreement(X, moves):
    """[days, columns, horizons]: how each reading moved with the direction inside each day."""
    out = []
    for x, m in zip(X, moves):
        have = np.isfinite(x)
        n = np.maximum(have.sum(axis=0), 1)
        mean = np.where(have, x, 0).sum(axis=0) / n
        z = np.where(have, x - mean, 0)
        z /= np.sqrt((z ** 2).sum(axis=0) / n) + 1e-9
        y = np.sign(m)
        y = np.where(np.isfinite(y), y - np.nan_to_num(np.nanmean(y, axis=0)), 0)
        ic = (np.clip(z, -4, 4).T @ y) / T
        ic[have.sum(axis=0) < 60] = np.nan
        out.append(ic.astype(np.float32))
    return np.stack(out)


# ---------------------------------------------------------------- one learner
def configs(count):
    rng = np.random.default_rng(1)
    pick = lambda options: options[int(rng.integers(len(options)))]
    out = []
    for i in range(count):
        kind = pick(["trees"] * 9 + ["line"] * 5 + ["net"] * 3 + ["near"] * (0 if LIGHT else 3))
        c = {"id": i, "kind": kind, "set": pick(SETS), "window": pick([0, 0, 8]), "big": pick([False, False, True])}
        if kind == "trees":
            depth = pick([2, 3, 4])
            c.update(depth=depth, leaves=min(pick([4, 7, 12]), 2 ** depth), rate=pick([0.01, 0.02, 0.04]),
                     rounds=pick([40, 80, 150]), leaf=pick([100, 300, 700]), share=pick([0.05, 0.15, 0.4]),
                     l2=pick([3.0, 10.0, 30.0]))
        elif kind == "line":
            c.update(C=pick([0.0001, 0.0003, 0.001, 0.003, 0.01]), top=pick([20, 60, 200, 100000]))
        elif kind == "net":
            c.update(dims=pick([8, 16] if LIGHT else [8, 16, 30]), hidden=pick([(8,), (24, 12)]), alpha=pick([1.0, 3.0, 10.0]))
        else:
            c.update(dims=pick([5, 10, 20]), near=pick([50, 150, 400]))
        out.append(c)
    return out


def targets(c, h, k):
    """The direction of every training minute (+1, -1, 0 = not counted)."""
    move = np.concatenate([G["moves"][d][:, h] for d in train_days(k, c["window"])])
    sign = np.nan_to_num(np.sign(move)).astype(np.int8)
    if c["big"]:                                # only the moves that were worth something
        size = np.abs(move[np.isfinite(move) & (move != 0)])
        if len(size):
            sign[~(np.abs(np.nan_to_num(move)) >= np.median(size))] = 0
    return sign


def fit(c, h, k, space, x_tr, z_tr):
    """A fitted learner, or None if there is too little to learn from."""
    sign = targets(c, h, k)
    y = sign[::STEP]
    seen = y != 0
    up = (y[seen] > 0).astype(int)
    if seen.sum() < 200 or up.min() == up.max():
        return None
    if c["kind"] == "trees":
        params = {"objective": "binary", "max_depth": c["depth"], "num_leaves": c["leaves"], "learning_rate": c["rate"],
                  "min_data_in_leaf": c["leaf"], "feature_fraction": c["share"], "bagging_fraction": 0.7,
                  "bagging_freq": 1, "lambda_l2": c["l2"], "max_bin": 63, "verbosity": -1, "seed": 7,
                  "num_threads": 1, "feature_pre_filter": False}
        return {"model": lgb.train(params, lgb.Dataset(x_tr[::STEP][seen], up, params={"feature_pre_filter": False}),
                                   c["rounds"])}
    if c["kind"] == "line":
        part = G["ic"][list(train_days(k, c["window"]))][:, G["sets"][c["set"]], h]
        have = np.isfinite(part).sum(axis=0)
        mean = np.nan_to_num(np.nanmean(part, axis=0))
        strength = np.where(have >= 3, np.abs(mean) / (np.nan_to_num(np.nanstd(part, axis=0)) + 0.02), 0)
        chosen = np.argsort(-strength)[:c["top"]]
        model = LogisticRegression(C=c["C"], max_iter=80).fit(z_tr[::STEP][seen][:, chosen], up)
        w = np.zeros(z_tr.shape[1], dtype=np.float32)
        w[chosen] = model.coef_[0]
        return {"w": w, "b": float(model.intercept_[0])}
    q = space["q"]
    if c["kind"] == "net":
        nets = [MLPClassifier(hidden_layer_sizes=c["hidden"], alpha=c["alpha"], batch_size=256,
                              learning_rate_init=0.003, max_iter=50, random_state=seed)
                .fit(q[::STEP][seen][:, :c["dims"]], up) for seed in (1, 2)]
        return {"nets": nets}
    return {"sign": sign}


def answer(c, model, x, z, q, bank):
    """[T]: the chance of up a fitted learner gives for these minutes. NaN where there is nothing to go on."""
    out = np.full(T, np.nan)
    have = np.isfinite(x[:, :: max(1, x.shape[1] // 200)]).any(axis=1)
    have[:START] = False
    if model is None or not have.any():
        return out
    if c["kind"] == "trees":
        out[have] = model["model"].predict(x[have], num_threads=1)
    elif c["kind"] == "line":
        out[have] = 1 / (1 + np.exp(-(z[have].astype(np.float64) @ model["w"] + model["b"])))
    elif c["kind"] == "net":
        out[have] = sum(n.predict_proba(q[have][:, :c["dims"]])[:, 1] for n in model["nets"]) / len(model["nets"])
    else:
        a, b = q[have][:, :c["dims"]], bank[:, :c["dims"]]
        where, far = [], []
        for d in range(len(bank) // T):
            part = b[d * T: (d + 1) * T]
            dist = (a ** 2).sum(axis=1)[:, None] + (part ** 2).sum(axis=1)[None, :] - 2 * a @ part.T
            near = np.argsort(dist, axis=1, kind="stable")[:, :25]
            where.append(near + d * T)
            far.append(np.take_along_axis(dist, near, axis=1))
        where, far = np.concatenate(where, axis=1), np.concatenate(far, axis=1)
        order = np.argsort(far, axis=1, kind="stable")[:, :min(c["near"], where.shape[1])]
        moves = model["sign"][np.take_along_axis(where, order, axis=1)]
        out[have] = (moves > 0).sum(axis=1) / np.maximum((moves != 0).sum(axis=1), 1)
    return out


def speak(c, days, horizons=range(H)):
    """[days, T, horizons]: for each day, taught only with the days before it."""
    out = np.full((len(days), T, H), np.nan, dtype=np.float32)
    cols = G["sets"][c["set"]]
    for i, k in enumerate(days):
        space = G["spaces"].get((c["set"], c["window"], k))
        if space is None:
            space = make_space(c["set"], c["window"], k)
        x_tr = np.concatenate([G["X"][d][:, cols] for d in train_days(k, c["window"])], axis=0)
        z_tr = scaled(x_tr, space["mean"], space["std"]) if c["kind"] == "line" else None
        x = G["X"][k][:, cols]
        z = scaled(x, space["mean"], space["std"]) if c["kind"] == "line" else None
        for h in horizons:
            model = fit(c, h, k, space, x_tr, z_tr)
            out[i, :, h] = answer(c, model, x, z, space["te"], space["q"])
    return out


def rights(said, days, moves):
    """[days, horizons]: share right on each day."""
    out = np.full((len(days), H), np.nan)
    for i, k in enumerate(days):
        for h in range(H):
            p, m = said[i, :, h], moves[k][:, h]
            use = np.isfinite(p) & np.isfinite(m) & (m != 0)
            if use.sum() >= 30:
                out[i, h] = ((p[use] > 0.5) == (m[use] > 0)).mean()
    return out


def merit(r):
    """[horizons]: the average day, marked down for swinging from day to day."""
    n = np.maximum(np.isfinite(r).sum(axis=0), 1)
    return np.nan_to_num(np.nanmean(r, axis=0) - 0.5 * np.nanstd(r, axis=0) / np.sqrt(n))


def quiet():
    warnings.filterwarnings("ignore")
    threadpool_limits(1)


def try_one(c):
    said = speak(c, G["dev"])
    r = rights(said, G["dev"], G["moves"])
    return c["id"], merit(r), r, said.astype(np.float16)


def search(todo, minutes=None):
    """{config id: (merit, day scores, what it said on the search days)}"""
    out, began = {}, time.time()
    pool = mp.get_context("fork").Pool(WORKERS, initializer=quiet)
    try:
        for cid, m, r, said in pool.imap_unordered(try_one, todo, chunksize=1):
            out[cid] = (m, r, said)
            if minutes and time.time() - began > 60 * minutes:
                break
    finally:
        pool.terminate()
        pool.join()
    return out


def choose(found, todo):
    """The voters of each time ahead: the best found, not all of one kind."""
    by_id = {c["id"]: c for c in todo}
    out = []
    for h in range(H):
        picked, kinds, sets = [], {}, {}
        for cid in sorted(found, key=lambda i: (-found[i][0][h], i)):
            c = by_id[cid]
            if kinds.get(c["kind"], 0) >= 3 or sets.get(c["set"], 0) >= 3:
                continue
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
            sets[c["set"]] = sets.get(c["set"], 0) + 1
            picked.append(cid)
            if len(picked) == KEEP:
                break
        out.append(picked)
    return out


def vote(said_by_id, chosen):
    """[days, T, horizons]: the average of the voters of each time ahead."""
    return np.stack([np.nanmean([said_by_id[i][:, :, h].astype(np.float64) for i in chosen[h]], axis=0) for h in range(H)],
                    axis=2)


# ---------------------------------------------------------------- the simple rule on the aggregate flow values
def rule_table(report, built, names, X, bars):
    at = {n: i for i, n in enumerate(names)}
    cols = {k: at.get(f"agg:{k} value") for k in ("FUT", "EQ", "BEQ")}
    if any(v is None for v in cols.values()):
        report("\n(No aggregate flow values in these days.)")
        return
    have = [d for d in range(len(X)) if np.isfinite(X[d][:, cols["FUT"]]).sum() >= 100]
    v = {k: np.concatenate([X[d][:, i] for d in have]) for k, i in cols.items()}
    day = np.concatenate([np.full(T, d) for d in have])
    report(f"\n## How big the aggregate values are, {len(have)} days\n"
           "| value | lowest 1 in 20 | lower quarter | middle | upper quarter | highest 1 in 20 |\n|---|---|---|---|---|---|")
    for k, a in v.items():
        report(f"| {k} | " + " | ".join(f"{q:,.0f}" for q in np.nanquantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])) + " |")
    before = np.concatenate([_past(built[d]["move"]) for d in have])
    report("\n## The simple rule: aggregate value below -X says down, above +X says up\nRight % (minutes, days). "
           "\"Already\" = how often the market had ALREADY moved that way in the 15 minutes before.\n\n"
           "| rule | X | already | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|---|---|" + "---|" * H)
    for label, lead, confirm in (("FUT", "FUT", None), ("EQ", "EQ", None), ("BSE EQ", "BEQ", None),
                                 ("FUT, BSE agrees", "FUT", "BEQ"), ("EQ, BSE agrees", "EQ", "BEQ")):
        for bar in bars:
            a = np.nan_to_num(v[lead])
            says = np.where(a > bar, 1, np.where(a < -bar, -1, 0))
            if confirm:
                says = np.where(says * np.nan_to_num(np.sign(v[confirm])) > 0, says, 0)
            row = []
            for h in range(H):
                m = np.concatenate([built[d]["move"][:, h] for d in have])
                use = (says != 0) & np.isfinite(m) & (m != 0)
                row.append(f"{100 * (np.sign(m[use]) == says[use]).mean():.0f}% ({int(use.sum())}, {len(set(day[use]))})"
                           if use.sum() >= 20 else "-")
            use = (says != 0) & np.isfinite(before) & (before != 0)
            already = f"{100 * (np.sign(before[use]) == says[use]).mean():.0f}%" if use.sum() >= 20 else "-"
            report(f"| {label} | {bar:,} | {already} | " + " | ".join(row) + " |")


def _past(move):
    """The move of the 15 minutes before each minute (from the 15-minute-ahead column)."""
    out = np.full(T, np.nan)
    out[16:] = move[:-16, HORIZONS.index(15)]
    return out


# ---------------------------------------------------------------- packing for the site
def squeeze_tree(t):
    f, th, left, right, dl, m = [], [], [], [], [], []

    def add(node):
        i = len(f)
        leaf = "leaf_value" in node
        f.append(-1 if leaf else node["split_feature"])
        th.append(node["leaf_value"] if leaf else node["threshold"])
        left.append(0)
        right.append(0)
        dl.append(0 if leaf else int(node["default_left"]))
        m.append(0 if leaf else int(node["missing_type"] == "NaN"))
        if not leaf:
            left[i] = add(node["left_child"])
            right[i] = add(node["right_child"])
        return i

    add(t["tree_structure"])
    return {"f": f, "t": th, "l": left, "r": right, "d": dl, "m": m}


def final_fit(job):
    """One voter taught with every day."""
    c, h = job
    n = len(G["X"])
    cols = G["sets"][c["set"]]
    space = G["spaces"][(c["set"], c["window"], n)]
    x_tr = np.concatenate([G["X"][d][:, cols] for d in train_days(n, c["window"])], axis=0)
    z_tr = scaled(x_tr, space["mean"], space["std"]) if c["kind"] == "line" else None
    return c["id"], h, fit(c, h, n, space, x_tr, z_tr)


def pack(chosen, by_id, fitted, names):
    """The packed voters, and what they say on the last day (worked out here, to hold the site's code against)."""
    n = len(G["X"])
    spaces, keys, voters, mine = [], {}, [], np.full((T, H, KEEP), np.nan)
    for h in range(H):
        row = []
        for slot, cid in enumerate(chosen[h]):
            c, model = by_id[cid], fitted[(cid, h)]
            if model is None:
                continue
            space = G["spaces"][(c["set"], c["window"], n)]
            cols = G["sets"][c["set"]]
            key = (c["set"], c["window"], c["big"])
            if key not in keys:
                keys[key] = len(spaces)
                spaces.append({"cols": [names[i] for i in cols], "mean": b64(space["mean"].astype("<f4")),
                               "std": b64(space["std"].astype("<f4")), "pca": None})
            s = keys[key]
            x = G["X"][n - 1][:, cols]
            z = scaled(x, space["mean"], space["std"])
            q, bank = None, None
            if c["kind"] in ("net", "near"):
                scales = [float(np.abs(v).max()) / 32767 or 1.0 for v in space["comps"]]
                comps = [np.round(v / sc).astype("<i2") for v, sc in zip(space["comps"], scales)]
                bank_scale = float(np.abs(space["q"]).max()) / 127 or 1.0
                small = np.round(space["q"] / bank_scale).astype(np.int8)
                if spaces[s]["pca"] is None:
                    moves = [targets({**c, "big": c["big"]}, hh, n) for hh in range(H)]
                    spaces[s]["pca"] = {"mean": b64(space["pmean"].astype("<f4")), "squeeze": space["squeeze"],
                                        "comps": [{"scale": sc, "v": b64(v)} for sc, v in zip(scales, comps)],
                                        "bank": {"scale": bank_scale, "v": b64(small)},
                                        "moves": [b64(m) for m in moves]}
                whole = np.stack([v.astype(np.float64) * sc for v, sc in zip(comps, scales)])
                q = ((z.astype(np.float64) - space["pmean"]) @ whole.T / space["squeeze"]).astype(np.float32)
                bank = (small.astype(np.float64) * bank_scale).astype(np.float32)
            voter = {"kind": c["kind"], "space": s}
            if c["kind"] == "trees":
                voter["trees"] = [squeeze_tree(t) for t in model["model"].dump_model()["tree_info"]]
            elif c["kind"] == "line":
                voter.update(w=b64(model["w"].astype("<f4")), b=model["b"])
            elif c["kind"] == "net":
                voter["nets"] = [[{"w": b64(w.astype("<f4")), "b": b64(v.astype("<f4")), "rows": w.shape[0],
                                   "cols": w.shape[1]} for w, v in zip(net.coefs_, net.intercepts_)]
                                 for net in model["nets"]]
            else:
                voter.update(dims=c["dims"], k=c["near"])
            mine[:, h, len(row)] = answer(c, model, x, z, q, bank)
            row.append(voter)
        voters.append(row)
    return spaces, voters, mine


def check_live(report, day, voters, mine):
    done = subprocess.run(["node", "--max-old-space-size=4096", "live/parity.mjs", day["folder"], day["date"],
                           "work/model.json", "work/parity.json"], capture_output=True, text=True, timeout=1800)
    if done.returncode:
        report("## The site's code failed\n```\n" + (done.stderr or done.stdout)[-3000:] + "\n```")
        return
    with open("work/parity.json") as f:
        live = json.load(f)
    worst, compared, alone = 0.0, 0, 0
    for t in range(T):
        got = live["said"][t]
        have = np.isfinite(mine[t, 0, 0])
        if (got is None) != (not have):
            alone += 1
        elif got is not None:
            for h in range(H):
                each = mine[t, h, :len(voters[h])]
                worst = max(worst, float(np.abs(np.array(got[h][1:]) - each).max()))
            compared += 1
    report(f"\n## The site's code against this code, {day['date']}\nTime taken (ms): {live['ms']}. Minutes compared: "
           f"{compared}, only on one side: {alone}. Largest gap in any voter's chance: {worst:.4f}.")


# ---------------------------------------------------------------- the run
def table(report, title, rows):
    report(f"\n{title}\n\n| | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * H)
    for label, values in rows:
        report(f"| {label} | " + " | ".join(values) + " |")


def run(report):
    began = time.time()
    spent = lambda: (time.time() - began) / 60
    threadpool_limits(1)
    report(f"# Search for the best learner, {INDEX}\n")
    built, names, X, cfg = load(report)
    n = len(built)
    dates = [d["date"] for d in built]
    moves = [d["move"] for d in built]
    late = [d["late"] for d in built]
    hold = [k for k in range(n) if dates[k] >= HOLD_FROM]
    dev = [k for k in range(n) if FIRST_DEV <= k and dates[k] < HOLD_FROM]
    report(f"Days: **{n}** ({dates[0]} to {dates[-1]}). Readings every minute: **{len(names):,}** "
           + str({p: sum(x.startswith(p + ':') for x in names) for p in ('opt', 'spot', 'fut', 'agg', 'cash', 'stk')})
           + f". Search days: {len(dev)}. Held back: {len(hold)} ({', '.join(dates[k] for k in hold)}). "
           f"Built in {spent():.0f} minutes.")
    rule_table(report, built, names, X, cfg["bars"])

    G.update(X=X, moves=moves, dev=dev, ic=agreement(X, moves),
             sets={s: np.array([i for i, x in enumerate(names) if in_set(x, s)]) for s in SETS + ["price"]})
    G["spaces"] = {(s, w, k): make_space(s, w, k) for s in SETS + ["price"] for w in (0, 8) for k in dev}
    todo = configs(900)
    found = search(todo, SEARCH_MINUTES)
    tried = [c for c in todo if c["id"] in found]
    took = spent()
    by_id = {c["id"]: c for c in todo}
    chosen = choose(found, tried)
    best = [max(found[i][0][h] for i in found) for h in range(H)]
    report(f"\n## The search\nLearners tried: **{len(tried)}** "
           + str({k: sum(c['kind'] == k for c in tried) for k in ('trees', 'line', 'net', 'near')})
           + f", each at {H} times ahead. {took:.0f} minutes so far.")

    # the voters on every day, each taught only with earlier days; price alone as the bar to beat
    days = list(range(FIRST_SAID, n))
    base = [{"id": -1 - i, "kind": kind, "set": "price", "window": 0, "big": False, "depth": 3, "leaves": 6,
             "rate": 0.02, "rounds": 80, "leaf": 200, "share": 1.0, "l2": 10.0, "C": 0.003, "top": 100}
            for i, kind in enumerate(["trees", "line"])]
    wanted = sorted({i for row in chosen for i in row})
    pool = mp.get_context("fork").Pool(WORKERS, initializer=quiet)
    said_all = dict(zip(wanted + [c["id"] for c in base],
                        pool.starmap(speak, [(c, days) for c in [by_id[i] for i in wanted] + base])))
    pool.terminate()
    pool.join()
    ensemble = vote(said_all, chosen)                                  # [days, T, horizons]
    price = vote(said_all, [[c["id"] for c in base]] * H)
    single = vote(said_all, [row[:1] for row in chosen])

    def by_day(p, h):
        out = np.full((n, T), np.nan)
        out[days] = p[:, :, h]
        return out

    def line(p, which, m):
        return [cell(score(by_day(p, h), m, which, h)) for h in range(H)]

    for which, title in ((hold, f"## Held-back days: never used for choosing ({len(hold)} days). THIS is what to expect."),
                         (dev, "## Search days: the voters were chosen for doing well here, so this looks better than it is")):
        usual = [f"{usual_side(moves, which, h)[0]:.1f}%" for h in range(H)]
        table(report, title + "\nRight % (95% range).", [
            ("**the vote**", line(ensemble, which, moves)), (f"same, {LATE} minutes late", line(ensemble, which, late)),
            ("best single learner", line(single, which, moves)), ("price changes only", line(price, which, moves)),
            ("always the more common side", usual)])
    report("\n| held-back day | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * H)
    for k in hold:
        r = rights(ensemble[[days.index(k)]], [k], moves)[0]
        report(f"| {dates[k]} | " + " | ".join("-" if not np.isfinite(v) else f"{100 * v:.0f}%" for v in r) + " |")
    old_end = 375                                                     # the column of 15:30
    moved = sum(int((np.nan_to_num(moves[k][old_end:, 0]) != 0).sum()) for k in range(n))
    report(f"\nMinutes from 15:30 on in which the future's price changed, all {n} days: {moved}.")
    early, late_part = ({k: (np.arange(T) < old_end) == first for k in hold} for first in (True, False))
    table(report, "Held-back days, the vote, by time of day.", [
        (label, [cell(score(by_day(ensemble, h), moves, hold, h, part)) for h in range(H)])
        for label, part in (("09:15 to 15:29", early), ("15:30 to 15:44", late_part))])
    report("\n## The voters chosen\n| minutes ahead | kind | readings | days taught | only big moves | search score |\n|---|---|---|---|---|---|")
    for h in range(H):
        for i in chosen[h]:
            c = by_id[i]
            report(f"| {HORIZONS[h]} | {c['kind']} | {c['set']} | {c['window'] or 'all'} | "
                   f"{'yes' if c['big'] else 'no'} | {100 * found[i][0][h]:.1f}% |")

    # ---- pack and check first, so a long luck check can never lose the model
    for c in [by_id[i] for i in wanted]:
        G["spaces"].setdefault((c["set"], c["window"], n), make_space(c["set"], c["window"], n, test=False))
    pool = mp.get_context("fork").Pool(WORKERS, initializer=quiet)
    fitted = {(cid, h): m for cid, h, m in pool.map(final_fit, [(by_id[i], h) for h in range(H) for i in chosen[h]])}
    pool.terminate()
    pool.join()
    spaces, voters, mine = pack(chosen, by_id, fitted, names)
    strength = []
    for h in range(H):
        past = np.abs(ensemble[:, :, h] - 0.5)
        strength.append([float(q) for q in np.quantile(past[np.isfinite(past)], [0.5, 0.8])])
    history = {}
    for i, k in enumerate(days):
        whole = np.where(np.isfinite(ensemble[i].T), np.round(100 * np.nan_to_num(ensemble[i].T)), 255)
        history[dates[k]] = b64(whole.astype(np.uint8))
    right = {}
    for delay, m in (("0", moves), (str(LATE), late)):
        right[delay] = []
        for h in range(H):
            s = score(by_day(ensemble, h), m, hold, h)
            right[delay].append(s and {key: s[key] for key in ("right", "low", "high", "n", "days")})
    packed = {"version": 2, "root": ROOT, "cons": CONS, "horizons": HORIZONS, "sums": cfg["sums"], "members": cfg["members"], "top": cfg["top"],
              "weights": cfg["weights"], "agg": cfg["agg"], "spaces": spaces, "voters": voters, "strength": strength, "right": right,
              "heldBack": [dates[k] for k in hold], "picked": [dates[k] for k in days if k not in hold],
              "trainedThrough": dates[-1], "history": history}
    text = json.dumps(slim(packed), separators=(",", ":"))
    with open("work/model.json", "w") as f:
        f.write(text)
    small = gzip.compress(text.encode(), 9)
    with open("reports.pub") as f:
        key = PublicKey(bytes.fromhex(f.read().strip()))
    with open(f"reports/model{SUFFIX}.locked", "wb") as f:
        f.write(SealedBox(key).encrypt(small))
    report(f"\nPacked model: {len(text) / 1e6:.1f} MB, {len(small) / 1e6:.2f} MB compressed.")
    check_live(report, built[-1], voters, mine)

    report("\n## What the tree voters leaned on most")
    for h in range(H):
        total = {}
        for i in chosen[h]:
            if by_id[i]["kind"] == "trees" and fitted[(i, h)]:
                gain = fitted[(i, h)]["model"].feature_importance("gain")
                for j in np.nonzero(gain)[0]:
                    name = names[G["sets"][by_id[i]["set"]][j]]
                    total[name] = total.get(name, 0) + gain[j] / gain.sum()
        report(f"- {HORIZONS[h]}m: " + "; ".join(sorted(total, key=lambda x: -total[x])[:8]))

    # ---- the whole search again on wrong answers
    rng = np.random.default_rng(11)
    wrong_runs, last = [], took
    while len(wrong_runs) < 4 and spent() + 1.2 * last < END_MINUTES:
        start = spent()
        G["moves"] = [np.roll(m, int(rng.integers(60, T - 60)), axis=0) for m in moves]   # same moves, wrong minutes
        G["ic"] = agreement(X, G["moves"])
        fake = search(tried)
        picked = choose(fake, tried)
        voted = vote({i: fake[i][2] for i in fake}, picked)
        wrong_runs.append(([max(fake[i][0][h] for i in fake) for h in range(H)],
                           np.nanmean(rights(voted, dev, G["moves"]), axis=0)))
        last = spent() - start
        real = np.nanmean(rights(vote({i: found[i][2] for i in found}, chosen), dev, moves), axis=0)
        table(report, f"## Was there anything to find? (after {len(wrong_runs)} runs on wrong answers)\n"
              "The same search on answers put on the wrong minutes. Unless the real numbers are clearly higher, "
              "the search is only finding luck.", [
                  ("best learner, real", [f"{100 * v:.1f}%" for v in best]),
                  ("best learner, wrong answers (highest run)",
                   [f"{100 * max(r[0][h] for r in wrong_runs):.1f}%" for h in range(H)]),
                  ("the vote on search days, real", [f"{100 * v:.1f}%" for v in real]),
                  ("the vote on search days, wrong answers (highest run)",
                   [f"{100 * max(r[1][h] for r in wrong_runs):.1f}%" for h in range(H)])])
    report(f"\nAll done in {spent():.0f} minutes.")
