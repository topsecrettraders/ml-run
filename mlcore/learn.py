"""One learner. It gets every flow and every buyer/seller reading together, finds the patterns itself, and gives
one answer: up or down, and how sure. Nothing is picked by hand. Three kinds of learning are added up:
trees (if this and that, then), a neural net, and 'what happened the last times the market looked like this'.
Every "right %" comes from days it had not seen."""
import time
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier

from .bias import (FIRST_OOS, FIRST_TEST, HORIZONS, PRICE, START, build, cell, right_of, score, usual_side)
from .data import T

warnings.filterwarnings("ignore")
KINDS = ["trees", "neural net", "similar past moments"]
SHUFFLES = 20
STEP = 2                                   # learn from every second minute; neighbouring minutes are near copies
TREES = {"objective": "binary", "num_leaves": 12, "max_depth": 4, "learning_rate": 0.02, "min_data_in_leaf": 200,
         "feature_fraction": 0.15, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 63,
         "verbosity": -1, "seed": 7, "num_threads": 4}
ROUNDS = 150


def prepare(X, k, cols):
    """Everything about day k that does not depend on what the market did: done once, used by every run."""
    tr = np.concatenate([X[d][:, cols] for d in range(k)], axis=0).astype(np.float32)
    te = X[k][:, cols].astype(np.float32)
    mean = np.nan_to_num(np.nanmean(tr, axis=0))
    std = np.nan_to_num(np.nanstd(tr, axis=0))
    std[std < 1e-9] = 1
    a = np.nan_to_num(np.clip((tr - mean) / std, -4, 4))
    b = np.nan_to_num(np.clip((te - mean) / std, -4, 4))
    # the same readings squeezed to a few dozen numbers, for the net and for finding similar moments
    squeeze = PCA(n_components=min(30, len(cols)), svd_solver="randomized", random_state=3).fit(a[::STEP])
    a, b = squeeze.transform(a).astype(np.float32), squeeze.transform(b).astype(np.float32)
    scale = a.std(axis=0).mean() + 1e-9
    a, b = a / scale, b / scale

    # nearest past minutes: at most 25 from any one day, then the nearest 150
    where, far = [], []
    for d in range(k):
        part = a[d * T: (d + 1) * T]
        dist = (b ** 2).sum(axis=1)[:, None] + (part ** 2).sum(axis=1)[None, :] - 2 * b @ part.T
        near = np.argpartition(dist, 25, axis=1)[:, :25]
        where.append(near + d * T)
        far.append(np.take_along_axis(dist, near, axis=1))
    where, far = np.concatenate(where, axis=1), np.concatenate(far, axis=1)
    keep = min(150, where.shape[1])
    order = np.argsort(far, axis=1)[:, :keep]
    have = np.isfinite(X[k][:, cols[:: max(1, len(cols) // 200)]]).any(axis=1)
    have[:START] = False
    return {"tr": tr[::STEP], "te": te, "a": a[::STEP], "b": b, "near": np.take_along_axis(where, order, axis=1),
            "have": have}


def learn_day(ready, moves, h, k):
    """[kinds, T]: the chance of 'up' for every minute of day k, learned from days 0..k-1."""
    out = np.full((len(KINDS), T), np.nan)
    everyone = np.concatenate([moves[d][:, h] for d in range(k)])
    y = everyone[::STEP]
    seen = np.isfinite(y) & (y != 0)
    have = ready["have"]
    if seen.sum() < 300 or not have.any():
        return out
    up = (y[seen] > 0).astype(int)
    if up.min() == up.max():
        return out
    model = lgb.train(TREES, lgb.Dataset(ready["tr"][seen], up, params={"feature_pre_filter": False}), ROUNDS)
    out[0][have] = model.predict(ready["te"][have])
    total = 0
    for seed in (1, 2):
        net = MLPClassifier(hidden_layer_sizes=(24, 12), alpha=3.0, batch_size=256, learning_rate_init=0.003,
                            max_iter=60, random_state=seed).fit(ready["a"][seen], up)
        total = total + net.predict_proba(ready["b"][have])[:, 1]
    out[1][have] = total / 2
    near = everyone[ready["near"][have]]
    counted = np.isfinite(near) & (near != 0)
    out[2][have] = np.where(counted, near > 0, 0).sum(axis=1) / np.maximum(counted.sum(axis=1), 1)
    return out


def walk(ready, moves, n):
    """[kinds + together, horizons, days, T]: each day is answered knowing only the days before it."""
    said = np.full((len(KINDS) + 1, len(HORIZONS), n, T), np.nan)
    for k in range(FIRST_OOS, n):
        for h in range(len(HORIZONS)):
            made = learn_day(ready[k], moves, h, k)
            said[:len(KINDS), h, k] = made
            said[len(KINDS), h, k] = made.mean(axis=0)
    return said


def one_call(together):
    """All times ahead added into a single answer."""
    return np.mean([together[h] for h, ahead in enumerate(HORIZONS) if ahead > 1], axis=0)


def numbers(said, moves, test):
    """Right % for [together per horizon] and [one call per horizon]."""
    out = np.full((2, len(HORIZONS)), np.nan)
    one = one_call(said[len(KINDS)])
    for h in range(len(HORIZONS)):
        for i, p in enumerate((said[len(KINDS), h], one)):
            s = score(p, moves, test, h)
            out[i, h] = s["right"] if s else np.nan
    return out


def patterns(report, X, moves, names, cols):
    """The 'if this and this, then up/down' rules the trees learned on the earlier days, tried on the later days."""
    n = len(X)
    split = max(9, int(n * 0.65))
    later = n - split
    report(f"\n## Patterns it learned\nLearned from the first {split} days only, then tried on the last {later} days.\n\n"
           "| minutes ahead | pattern | says | on the days it learned | on later days |\n|---|---|---|---|---|")
    early_x = np.concatenate([X[d][:, cols] for d in range(split)], axis=0).astype(np.float32)
    later_x = np.concatenate([X[d][:, cols] for d in range(split, n)], axis=0).astype(np.float32)
    for h, ahead in enumerate(HORIZONS):
        if ahead == 1:
            continue
        early_y = np.concatenate([moves[d][:, h] for d in range(split)])
        later_y = np.concatenate([moves[d][:, h] for d in range(split, n)])
        seen = np.isfinite(early_y) & (early_y != 0)
        model = lgb.train({**TREES, "max_depth": 3, "num_leaves": 8},
                          lgb.Dataset(early_x[seen], (early_y[seen] > 0).astype(int),
                                      params={"feature_pre_filter": False}), ROUNDS)
        frame = model.trees_to_dataframe()
        rows = {r.node_index: r for r in frame.itertuples()}
        found, done = [], set()
        for leaf in frame[frame.left_child.isna()].itertuples():
            path, node = [], leaf
            while isinstance(node.parent_index, str):
                parent = rows[node.parent_index]
                path.append((int(parent.split_feature.split("_")[1]), parent.left_child == node.node_index,
                             float(parent.threshold)))
                node = parent
            key = tuple(sorted((c, low) for c, low, _ in path))
            if not path or key in done:
                continue
            done.add(key)
            mask = np.ones(len(early_x), bool)
            for c, low, at in path:
                mask &= (early_x[:, c] <= at) if low else (early_x[:, c] > at)
            use = mask & seen
            days = sum(int(use[d * T: (d + 1) * T].sum() >= 10) for d in range(split))
            if use.sum() < 200 or days < 5:
                continue
            share = float((early_y[use] > 0).mean())
            found.append((abs(share - 0.5) * days ** 0.5, share, path, int(use.sum()), days))
        found.sort(key=lambda f: -f[0])
        shown = []
        for _, share, path, minutes, days in found:
            if len(shown) >= 5:
                break
            columns = {c for c, _, _ in path}
            if any(len(columns & other) >= 2 for other in shown):
                continue
            shown.append(columns)
            mask = np.ones(len(later_x), bool)
            for c, low, at in path:
                mask &= (later_x[:, c] <= at) if low else (later_x[:, c] > at)
            use = mask & np.isfinite(later_y) & (later_y != 0)
            says_up = share > 0.5
            words = " AND ".join(f"{names[cols[c]]} {'at most' if low else 'above'} {at:.3g}" for c, low, at in reversed(path))
            after = (f"{100 * ((later_y[use] > 0) == says_up).mean():.0f}% of {int(use.sum())} minutes"
                     if use.any() else "did not happen")
            report(f"| {ahead} | {words} | {'UP' if says_up else 'DOWN'} | "
                   f"{100 * (share if says_up else 1 - share):.0f}% of {minutes} minutes, {days} days | {after} |")


def run(report):
    began = time.time()
    report("# What happens next\n\nOne learner gets all the flow and buyer/seller readings together and finds the patterns "
           "itself. Price direction is the NIFTY future's.\n")
    built, names, signal = build(report)
    n = len(built)
    dates = [d["date"] for d in built]
    X = [d["x"] for d in built]
    moves = [d["move"] for d in built]
    late = [d["late"] for d in built]
    if n < FIRST_TEST + 4:
        report("Too few days to learn and also test.")
        return
    # plain big totals only tell the days apart (their size drifts), so their changes are used, not their size
    size_only = np.array(["number (now)" in m or "number (average" in m for m in names])
    cols = np.nonzero((signal != PRICE) & ~size_only)[0]
    price = np.nonzero(signal == PRICE)[0]
    report(f"\nDays: **{n}** ({dates[0]} to {dates[-1]}). Readings it learns from, every minute: **{len(cols):,}**.")

    ready = {k: prepare(X, k, cols) for k in range(FIRST_OOS, n)}
    said = walk(ready, moves, n)
    together = said[len(KINDS)]
    one = one_call(together)
    base = walk({k: prepare(X, k, price) for k in range(FIRST_OOS, n)}, moves, n)[len(KINDS)]
    test = list(range(FIRST_TEST, n))
    usual = [usual_side(moves, test, h) for h in range(len(HORIZONS))]
    head = "| | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS)

    def line(label, p, m=moves):
        report(f"| {label} | " + " | ".join(cell(score(p[h] if p.ndim == 3 else p, m, test, h)) for h in range(len(HORIZONS))) + " |")

    report(f"\n## Right on days it had not seen\nTest days: {len(test)} ({dates[test[0]]} to {dates[-1]}). "
           "Right % (95% range).\n\n" + head)
    line("**the learner**", together)
    line("**one single call for all times**", one)
    line("same, entering 1 minute later", together, late)
    for i, kind in enumerate(KINDS):
        line(f"only {kind}", said[i])
    line("learner given price moves only (bar to beat)", base)
    report("| always saying the more common side | " + " | ".join(f"{u[0]:.1f}%" for u in usual) + " |")

    report("\n## How sure it is\nStrong = among the surest 20% it has said before, weak = the least sure half.\n\n"
           "| minutes ahead | strength | says | right | minutes | days |\n|---|---|---|---|---|---|")
    for label, p, h in [(str(a), together[h], h) for h, a in enumerate(HORIZONS)] + \
                       [(f"one call, {a}", one, h) for h, a in enumerate(HORIZONS) if a in (15, 30)]:
        level = np.full((n, T), -1)
        for k in test:
            past = np.abs(p[FIRST_OOS:k] - 0.5)
            past = past[np.isfinite(past)]
            if len(past):
                mid, high = np.quantile(past, [0.5, 0.8])
                now = np.abs(p[k] - 0.5)
                level[k] = np.where(now >= high, 2, np.where(now >= mid, 1, 0))
        green = p > 0.5
        for lv, word in ((2, "strong"), (1, "medium"), (0, "weak")):
            for colour, mask in (("UP", (level == lv) & green), ("DOWN", (level == lv) & ~green)):
                s = score(p, moves, test, h, mask)
                if s:
                    report(f"| {label} | {word} | {colour} | {cell(s)} | {s['n']} | {s['days']} |")

    report("\n## Day by day\n| day | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
    for k in test:
        row = []
        for h in range(len(HORIZONS)):
            r, c = right_of(together[h, k], moves[k][:, h])
            row.append(f"{100 * r / c:.0f}%" if c else "-")
        report(f"| {dates[k]} | " + " | ".join(row) + " |")

    patterns(report, X, moves, names, cols)
    report(f"\nMain results took {(time.time() - began) / 60:.0f} minutes. Now the luck check.")

    real = numbers(said, moves, test)
    base_right = [(score(base[h], moves, test, h) or {"right": 0})["right"] for h in range(len(HORIZONS))]
    rng = np.random.default_rng(11)
    luck = []
    for i in range(SHUFFLES):
        wrong = [np.roll(m, int(rng.integers(60, T - 60)), axis=0) for m in moves]   # same moves, wrong minutes
        luck.append(numbers(walk(ready, wrong, n), wrong, test))
        if i in (1, 4, 9, 14, SHUFFLES - 1):
            high = np.nanmax(np.array(luck), axis=0) if i < 19 else np.nanquantile(np.array(luck), 0.95, axis=0)
            report(f"\n## Is it more than luck? ({i + 1} meaningless runs so far)\nThe same learner was taught wrong answers "
                   "(moves put on the wrong minutes). **REAL** = the learner is above the best such run, above the price-only "
                   "learner and above the common side.\n\n" + head)
            for row, label in ((0, "the learner"), (1, "one single call")):
                out = []
                for h in range(len(HORIZONS)):
                    bar = max(high[row, h], usual[h][0], base_right[h])
                    out.append(f"{real[row, h]:.1f} vs {high[row, h]:.1f}" + (" **REAL**" if real[row, h] > bar else ""))
                report(f"| {label} | " + " | ".join(out) + " |")
    report(f"\nAll done in {(time.time() - began) / 60:.0f} minutes.")
