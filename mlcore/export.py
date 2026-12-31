"""Packs the learner for the live site, keeps what it would have said on past days, and checks that the live
code (live/engine.js) gives the same numbers as this code on a real recorded day."""
import base64
import gzip
import json
import os
import subprocess

import lightgbm as lgb
import numpy as np
from nacl.public import PublicKey, SealedBox
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier

from . import bias, data, features
from .bias import FIRST_OOS, FIRST_TEST, HORIZONS, PRICE, START, outcomes, score
from .data import T
from .learn import ROUNDS, STEP, TREES, prepare, walk


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def whole(a):
    """16-bit copy: (scale, numbers)."""
    scale = float(np.abs(a).max()) / 32767 or 1.0
    return scale, np.round(a / scale).astype("<i2")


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


def final(X, moves, cols):
    """The learner taught with every day. Returns what the live code needs, and what python needs to compare."""
    n = len(X)
    tr = np.concatenate([X[d][:, cols] for d in range(n)], axis=0).astype(np.float32)
    mean = np.nan_to_num(np.nanmean(tr, axis=0)).astype(np.float32)
    std = np.nan_to_num(np.nanstd(tr, axis=0)).astype(np.float32)
    std[std < 1e-9] = 1
    a = np.nan_to_num(np.clip((tr - mean) / std, -4, 4))
    pca = PCA(n_components=min(30, len(cols)), svd_solver="randomized", random_state=3).fit(a[::STEP])
    q = pca.transform(a).astype(np.float32)
    squeeze = float(q.std(axis=0).mean() + 1e-9)
    q = q / squeeze
    comps = [whole(c) for c in pca.components_]
    bank_scale, bank = whole(q)
    nets, trees, keep_models = [], [], []
    for h in range(len(HORIZONS)):
        everyone = np.concatenate([moves[d][:, h] for d in range(n)])
        y = everyone[::STEP]
        seen = np.isfinite(y) & (y != 0)
        up = (y[seen] > 0).astype(int)
        model = lgb.train(TREES, lgb.Dataset(tr[::STEP][seen], up, params={"feature_pre_filter": False}), ROUNDS)
        pair = [MLPClassifier(hidden_layer_sizes=(24, 12), alpha=3.0, batch_size=256, learning_rate_init=0.003,
                              max_iter=60, random_state=seed).fit((q[::STEP])[seen], up) for seed in (1, 2)]
        trees.append([squeeze_tree(t) for t in model.dump_model()["tree_info"]])
        nets.append([[{"w": b64(w.astype("<f4")), "b": b64(b.astype("<f4")), "rows": w.shape[0], "cols": w.shape[1]}
                      for w, b in zip(net.coefs_, net.intercepts_)] for net in pair])
        keep_models.append((model, pair))
    signs = [np.nan_to_num(np.sign(np.concatenate([moves[d][:, h] for d in range(n)]))).astype(np.int8)
             for h in range(len(HORIZONS))]
    packed = {"horizons": HORIZONS, "days": n, "mean": b64(mean), "std": b64(std),
              "pcaMean": b64(pca.mean_.astype("<f4")), "comps": [{"scale": s, "v": b64(v)} for s, v in comps],
              "squeeze": squeeze, "bank": {"scale": bank_scale, "v": b64(bank)}, "moves": [b64(s) for s in signs],
              "nets": nets, "trees": trees}
    mine = {"mean": mean, "std": std, "pca_mean": pca.mean_.astype(np.float32),
            "comps": np.stack([v.astype(np.float64) * s for s, v in comps]), "squeeze": squeeze,
            "bank": bank.astype(np.float64) * bank_scale, "signs": signs, "models": keep_models}
    return packed, mine


def said_for(x, cols, mine, days):
    """[T, horizons, 4] the same sums the live code does."""
    te = x[:, cols].astype(np.float32)
    z = np.nan_to_num(np.clip((te - mine["mean"]) / mine["std"], -4, 4)).astype(np.float64)
    q = (z - mine["pca_mean"]) @ mine["comps"].T / mine["squeeze"]
    bank = mine["bank"]
    rows = []
    for d in range(days):
        part = bank[d * T: (d + 1) * T]
        dist = (q ** 2).sum(axis=1)[:, None] + (part ** 2).sum(axis=1)[None, :] - 2 * q @ part.T
        near = np.argsort(dist, axis=1, kind="stable")[:, :25]
        rows.append((near + d * T, np.take_along_axis(dist, near, axis=1)))
    where = np.concatenate([r[0] for r in rows], axis=1)
    far = np.concatenate([r[1] for r in rows], axis=1)
    near = np.take_along_axis(where, np.argsort(far, axis=1, kind="stable")[:, :min(150, where.shape[1])], axis=1)
    out = np.full((T, len(HORIZONS), 4), np.nan)
    have = np.isfinite(te[:, :: max(1, len(cols) // 200)]).any(axis=1)
    have[:START] = False
    for h, (model, pair) in enumerate(mine["models"]):
        trees = model.predict(te[have])
        net = sum(m.predict_proba(q[have].astype(np.float32))[:, 1] for m in pair) / len(pair)
        moves = mine["signs"][h][near[have]]
        past = (moves > 0).sum(axis=1) / np.maximum((moves != 0).sum(axis=1), 1)
        out[have, h] = np.stack([(trees + net + past) / 3, trees, net, past], axis=1)
    return out


def check_live(report, date, files, x, names, cols, mine, days):
    folder = f"work/parity/{date}"
    for f in files:
        blob = data.raw(f"days/{date}/{f}")
        if blob is None:
            continue
        os.makedirs(os.path.dirname(f"{folder}/{f}"), exist_ok=True)
        with open(f"{folder}/{f}", "wb") as out:
            out.write(blob)
    done = subprocess.run(["node", "--max-old-space-size=4096", "live/parity.mjs", folder, date, "work/model.json",
                           "work/parity.json"], capture_output=True, text=True, timeout=1800)
    if done.returncode:
        report("## Live code failed\n```\n" + (done.stderr or done.stdout)[-3000:] + "\n```")
        return
    with open("work/parity.json") as f:
        live = json.load(f)
    report(f"\n## Live code against this code, {date}\nTime taken (ms): {live['ms']}")
    worst, missing, bad = 0.0, 0, {}
    for t, row in live["sample"].items():
        for j, v in enumerate(row):
            mine_v = float(x[int(t), cols[j]])
            if v == "missing":
                missing += 1
                continue
            a_nan, b_nan = v is None, not np.isfinite(mine_v)
            gap = 0.0 if a_nan and b_nan else 1.0 if a_nan != b_nan else abs(v - mine_v) / max(1.0, abs(mine_v))
            worst = max(worst, gap)
            if gap > 1e-4:
                bad.setdefault(names[cols[j]], (t, v, mine_v))
    report(f"Readings compared: {len(live['sample']) * len(cols):,}. Missing: {missing}. Different: {len(bad)}. "
           f"Largest relative gap: {worst:.2e}.")
    for name, (t, v, m) in list(bad.items())[:15]:
        report(f"- {name} at minute {t}: live {v} / here {m}")
    want = said_for(x, cols, mine, days)
    gaps, compared, alone = [], 0, 0
    for t in range(T):
        got = live["said"][t]
        have = np.isfinite(want[t, 0, 0])
        if (got is None) != (not have):
            alone += 1
        elif got is not None:
            gaps.append(np.abs(np.array(got) - want[t]).max(axis=0))
            compared += 1
    if gaps:
        g = np.array(gaps)
        report(f"Minutes compared: {compared}, only on one side: {alone}. Largest gap in the chance: together "
               f"{g[:, 0].max():.4f}, trees {g[:, 1].max():.4f}, net {g[:, 2].max():.4f}, past {g[:, 3].max():.4f}; "
               f"typical gap together {np.median(g[:, 0]):.5f}.")


def run(report):
    report("# Live model\n")
    built, names, signal = bias.build(report)
    n = len(built)
    dates = [d["date"] for d in built]
    X = [d["x"] for d in built]
    moves = [d["move"] for d in built]
    size_only = np.array(["number (now)" in m or "number (average" in m for m in names])
    cols = np.nonzero((signal != PRICE) & ~size_only)[0]

    ready = {k: prepare(X, k, cols) for k in range(FIRST_OOS, n)}
    together = walk(ready, moves, n)[3]                                  # [horizons, days, T], earlier days only
    test = list(range(FIRST_TEST, n))
    report(f"Days {n} ({dates[0]} to {dates[-1]}), readings {len(cols):,}.\n\n## If the answer reaches the screen late\n"
           "| minutes late | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
    lates = {}
    for delay in (0, 1, 3, 5):
        late = [outcomes(d["six"], delay) for d in built]
        row = [score(together[h], late, test, h) for h in range(len(HORIZONS))]
        lates[delay] = row
        report(f"| {delay} | " + " | ".join(bias.cell(s) for s in row) + " |")

    strength = []
    for h in range(len(HORIZONS)):
        past = np.abs(together[h, FIRST_OOS:] - 0.5)
        strength.append([float(q) for q in np.quantile(past[np.isfinite(past)], [0.5, 0.8])])
    history = {}
    for k in range(FIRST_OOS, n):
        whole_day = np.where(np.isfinite(together[:, k]), np.round(100 * np.nan_to_num(together[:, k])), 255)
        history[dates[k]] = b64(whole_day.astype(np.uint8))

    packed, mine = final(X, moves, cols)
    info = bias.INFO
    packed.update(cols=[names[i] for i in cols], members=info["members"], top=info["top"], weights=info["weights"],
                  sums={name: [num, den] for name, (num, den) in features.F.SUMS.items()},
                  trainedThrough=dates[-1], history=history, strength=strength,
                  late={str(d): [s and {k: s[k] for k in ("right", "low", "high", "n", "days")} for s in row]
                        for d, row in lates.items()})
    os.makedirs("work", exist_ok=True)
    text = json.dumps(packed, separators=(",", ":"))
    with open("work/model.json", "w") as f:
        f.write(text)
    small = gzip.compress(text.encode(), 9)
    with open("reports.pub") as f:
        key = PublicKey(bytes.fromhex(f.read().strip()))
    with open("reports/model.locked", "wb") as f:
        f.write(SealedBox(key).encrypt(small))
    report(f"\nPacked model: {len(text) / 1e6:.1f} MB, {len(small) / 1e6:.2f} MB compressed.")

    last = dates[-1]
    check_live(report, last, data.days()[last], X[-1], names, cols, mine, n)
