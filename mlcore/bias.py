"""Directional bias from option flows and stock buyer/seller quantities: green or red, and how sure.
Every "right %" in the report comes from days the model had not seen."""
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import data, features
from .config import CONS, ROOT, TOP_STOCKS
from .data import B, P, S, T

warnings.filterwarnings("ignore")
F = features.F                                     # the calculations kept out of this code
FLOWS = ["Overall", "Net", "Absolute"]
LEGS = ["cb", "cs", "pb", "ps"]
RANGES = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 999]
STOCK_RANGES = [1, 2, 3, 4, 5, 10]
HORIZONS = [1, 5, 15, 30, 60]                      # minutes ahead
SIGNALS = ["NIFTY option flow", "Stock option flow", "Stocks NSE cash", "Stocks BSE cash", "Stock futures"]
NAMES = SIGNALS + ["OVERALL", "price only (bar to beat)"]
OVERALL, PRICE = 5, 6
METHODS = ["simple average", "logistic", "trees"]
START = 5                                          # minutes after the open before anything counts
FIRST_OOS, FIRST_TEST = 5, 9                       # predictions start after 5 days; the score counts from day 10
SHUFFLES = 20
TREES = {"objective": "binary", "num_leaves": 7, "max_depth": 3, "learning_rate": 0.03, "min_data_in_leaf": 300,
         "feature_fraction": 0.6, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0, "verbosity": -1,
         "seed": 7, "num_threads": 4}


def rname(r):
    return "all strikes" if r == 999 else f"ATM±{r}"


def percent(n, d):
    return np.where(d > 0, 100 * n / np.where(d > 0, d, 1), np.nan)


class Table:
    """The columns of one day, always in the same order."""

    def __init__(self):
        self.names, self.signal, self.cols = [], [], []

    def add(self, signal, names, mat, shapes="all"):
        df = pd.DataFrame(mat)
        made = [("now", mat)]
        for w in ((5, 15, 30, 60) if shapes == "all" else (15,)):
            made.append((f"average {w}m", df.rolling(w, min_periods=w).mean().to_numpy()))
        for w in ((1, 3, 5, 10, 15, 30, 60) if shapes == "all" else (15,)):
            made.append((f"change {w}m", mat - features.lag(mat, w)))
        if shapes == "all":
            since = mat - mat[START]
            since[:START] = np.nan
            made.append(("since 9:20", since))
        for label, m in made:
            self.names += [f"{n} ({label})" for n in names]
            self.signal += [signal] * len(names)
            self.cols.append(np.asarray(m, dtype=np.float32))

    def done(self):
        x = np.concatenate(self.cols, axis=1)
        x[~np.isfinite(x)] = np.nan
        return x


def leg_totals(ch, spot, ranges):
    """{range: {call/put buyers/sellers: [T]}} - the total from ATM - r to ATM + r, as in the aggregate view."""
    k, K = ch["k"], len(ch["k"])
    cut = np.searchsorted(k, np.nan_to_num(spot), side="left")
    rows = np.arange(T)
    cum = {n: np.hstack([np.zeros((T, 1)), np.cumsum(ch[n], axis=1)]) for n in LEGS}
    out = {}
    for r in ranges:
        lo = np.zeros(T, int) if r == 999 else np.clip(cut - r, 0, K)
        hi = np.full(T, K) if r == 999 else np.clip(cut + r, 0, K)
        out[r] = {n: cum[n][rows, hi] - cum[n][rows, lo] for n in LEGS}
    return out


def flows(tot):
    """{flow: (number, what it is a share of)}"""
    out = {}
    for name in FLOWS:
        num, den = F.SUMS[name]
        out[name] = (sum(tot[k] * c for k, c in num.items()), sum(tot[k] * c for k, c in den.items()))
    return out


def buy_sell(a):
    """Buyers and sellers waiting, one value a minute."""
    b = features.clean(features.ffill(features.last_reading(a[B]))[:, None])[:, 0]
    s = features.clean(features.ffill(features.last_reading(a[S]))[:, None])[:, 0]
    have = np.nan_to_num(b) + np.nan_to_num(s) > 0
    return np.where(have, np.nan_to_num(b), np.nan), np.where(have, np.nan_to_num(s), np.nan)


def weighted(m, w):
    """[T, stocks] -> [T]: average by weight, only when at least half the weight is there."""
    have = np.isfinite(m)
    there = (have * w).sum(axis=1)
    return np.where(there >= 0.5 * max(w.sum(), 1e-9), np.nansum(m * w, axis=1) / np.maximum(there, 1e-9), np.nan)


def index_part(table, date, exps, spot):
    """NIFTY option flows: current, next, monthly expiry and all of them together."""
    slots = features.slots_of(exps)
    want = {"current": slots.get("C"), "next": slots.get("N"), "monthly": slots.get("M")}
    totals = {g: None for g in list(want) + ["all expiries"]}
    for e in exps:
        doc = data.parse(data.get(f"days/{date}/{ROOT}/option-{e}.json.gz"))
        ch = features.read_chain({s: a for d in doc.values() for s, a in d.items()}, ROOT, e)
        if ch is None:
            continue
        tot = leg_totals(ch, spot, RANGES)
        for g, expiry in want.items():
            if expiry == e:
                totals[g] = tot
        if totals["all expiries"] is None:
            totals["all expiries"] = {r: dict(v) for r, v in tot.items()}
        else:
            for r in RANGES:
                for n in LEGS:
                    totals["all expiries"][r][n] = totals["all expiries"][r][n] + tot[r][n]
    names, cols = [], []
    for g, tot in totals.items():
        for r in RANGES:
            made = flows(tot[r]) if tot else {}
            for name in FLOWS:
                n, d = made.get(name, (np.full(T, np.nan), np.full(T, np.nan)))
                names += [f"{g} {name} {rname(r)}, number", f"{g} {name} {rname(r)}, %"]
                cols += [np.where(d > 0, n, np.nan), percent(n, d)]
    table.add(0, names, np.stack(cols, axis=1))


def stock_part(table, date, files, members, weights, top):
    """Stocks: only buyers and sellers. Cash on NSE and BSE, futures, and the option flows of the biggest."""
    seg = {k: (np.full((T, len(members)), np.nan), np.full((T, len(members)), np.nan)) for k in ("NSE", "BSE", "fut", "next fut")}
    none = {r: {name: (np.full(T, np.nan), np.full(T, np.nan)) for name in FLOWS} for r in STOCK_RANGES}
    options = [none] * TOP_STOCKS
    for j, sym in enumerate(members):
        if f"stocks/{sym}.json.gz" not in files:
            continue
        doc = data.parse(data.get(f"days/{date}/stocks/{sym}.json.gz"))
        first = lambda key: next(iter(doc[key].values()), None) if doc.get(key) else None
        futs = sorted((k for k in doc if k[1].startswith("Stock Fut")), key=lambda k: k[1][-10:])[:2]
        found = {"NSE": first(("NSE", "Stock Cash")), "BSE": first(("BSE", "Stock Cash")),
                 "fut": first(futs[0]) if futs else None, "next fut": first(futs[1]) if len(futs) > 1 else None}
        for k, a in found.items():
            if a is not None:
                seg[k][0][:, j], seg[k][1][:, j] = buy_sell(a)
        if sym in top and found["NSE"] is not None:
            keys = sorted((k for k in doc if k[1].startswith("Option")), key=lambda k: k[1][7:])
            ch = features.read_chain(doc[keys[0]], sym, keys[0][1][7:]) if keys else None
            if ch is not None:
                spot = features.price_readings(found["NSE"][P])[:, 5]
                tot = leg_totals(ch, spot, STOCK_RANGES)
                options[top.index(sym)] = {r: flows(tot[r]) for r in STOCK_RANGES}

    w = np.array([weights.get(s, 0) for s in members], dtype=np.float64)
    big = np.array([1.0 if s in top else 0.0 for s in members]) * w
    for signal, k, label in ((2, "NSE", "NSE cash"), (3, "BSE", "BSE cash"), (4, "fut", "near future"), (4, "next fut", "next future")):
        b, s = seg[k]
        pct = percent(b - s, b + s)
        names, cols = [], []
        for group, gw, mask in (("all stocks", w, np.ones(len(members), bool)), ("top 10", big, big > 0)):
            up = np.where(np.isfinite(pct), (pct > 0) * 1.0, np.nan)
            both = np.nansum((b + s)[:, mask], axis=1)
            names += [f"{label}, {group}: buyers against sellers by weight", f"{label}, {group}: stocks with more buyers",
                      f"{label}, {group}: all quantities together"]
            cols += [weighted(pct, gw), weighted(up, gw) * 200 - 100, percent(np.nansum((b - s)[:, mask], axis=1), both)]
        table.add(signal, names, np.stack(cols, axis=1))
        if k != "next fut":
            table.add(signal, [f"{label}, {sym}: buyers against sellers" for sym in members], pct, shapes="few")

    ow = np.array([weights.get(s, 0) for s in top] + [0] * (TOP_STOCKS - len(top)), dtype=np.float64)
    names, cols = [], []
    for r in STOCK_RANGES:
        for name in FLOWS:
            n = np.stack([o[r][name][0] for o in options], axis=1)
            d = np.stack([o[r][name][1] for o in options], axis=1)
            have = d > 0
            total_n, total_d = np.where(have, n, 0).sum(axis=1), np.where(have, d, 0).sum(axis=1)
            names += [f"top 10 options {name} {rname(r)}: by weight", f"top 10 options {name} {rname(r)}: aggregate %",
                      f"top 10 options {name} {rname(r)}: aggregate number"]
            cols += [weighted(percent(n, d), ow), percent(total_n, total_d), np.where(total_d > 0, total_n, np.nan)]
    table.add(1, names, np.stack(cols, axis=1))
    names, cols = [], []
    for i in range(TOP_STOCKS):
        for name in FLOWS:
            names.append(f"{top[i] if i < len(top) else i} options {name} ATM±5")
            cols.append(percent(*options[i][5][name]))
    table.add(1, names, np.stack(cols, axis=1), shapes="few")


def outcomes(six, delay=0):
    """[T, horizons] points moved. Entry is 10 seconds into the minute after the reading."""
    flat = six.reshape(T * 6)
    out = np.full((T, len(HORIZONS)), np.nan)
    for t in range(START, T):
        entry = (t + 1 + delay) * 6 + 1
        for j, h in enumerate(HORIZONS):
            if entry + h * 6 < T * 6:
                out[t, j] = flat[entry + h * 6] - flat[entry]
    return out


INFO = {}                                          # filled by build(): who the stocks are


def build(report):
    days = data.days()
    cons = {}
    for date in days:
        rows = (data.get(f"days/{date}/constituents.json") or {}).get(CONS)
        if rows:
            cons[date] = {r["symbol"]: float(r.get("weight_pct") or 0) for r in rows}
    first = cons[min(cons)]
    members = sorted({s for w in cons.values() for s in w})
    top = sorted(first, key=lambda s: -first[s])[:TOP_STOCKS]
    built, names, signal, weights = [], None, None, first
    INFO.update(members=members, top=top, weights=first)
    for date, files in days.items():
        weights = cons.get(date, weights)
        data.prefetch([f"days/{date}/{f}" for f in files
                       if f.startswith(ROOT + "/") or (f.startswith("stocks/") and f[7:-8] in members)])
        spot_doc = data.parse(data.get(f"days/{date}/{ROOT}/spot.json.gz"))
        spot_a = next((a for syms in spot_doc.values() for a in syms.values()), None)
        fut_doc = data.parse(data.get(f"days/{date}/{ROOT}/futures.json.gz"))
        keys = sorted((k for k in fut_doc if k[1][-10:] >= date), key=lambda k: k[1][-10:])
        fut_a = next(iter(fut_doc[keys[0]].values()), None) if keys else None
        exps = sorted(n[len(ROOT) + 8:-8] for n in files if n.startswith(f"{ROOT}/option-"))
        exps = [e for e in exps if e >= date]
        if spot_a is None or fut_a is None or not exps or data.minutes_with(spot_a, P).sum() < 300:
            report(f"- {date} left out: too little price data")
            continue
        spot = features.price_readings(spot_a[P])[:, 5]
        six = features.price_readings(fut_a[P])                    # the future is what can be traded
        fut = six[:, 5]
        table = Table()
        index_part(table, date, exps, spot)
        stock_part(table, date, files, members, weights, top)
        changes = [fut - features.lag(fut, w) for w in (1, 3, 5, 10, 15, 30, 60)]
        changes.append(fut - fut[np.argmax(np.isfinite(fut))])
        table.names += [f"price change {w}" for w in ("1m", "3m", "5m", "10m", "15m", "30m", "60m", "from open")]
        table.signal += [PRICE] * len(changes)
        table.cols.append(np.stack(changes, axis=1).astype(np.float32))
        x = table.done()
        if names is None:
            names, signal = table.names, np.array(table.signal)
        elif names != table.names:
            raise RuntimeError(f"columns differ on {date}")
        INFO["weights"] = weights
        built.append({"date": date, "x": x, "move": outcomes(six), "late": outcomes(six, 1), "six": six})
    return built, names, signal


# ---------------------------------------------------------------- learning
def standard(x):
    """Within one day: mean 0, size 1, missing 0."""
    have = np.isfinite(x)
    n = have.sum(axis=0)
    x0 = np.where(have, x, 0).astype(np.float64)
    mean = x0.sum(axis=0) / np.maximum(n, 1)
    x0 = np.where(have, x0 - mean, 0)
    std = np.sqrt((x0 ** 2).sum(axis=0) / np.maximum(n, 1))
    z = np.where(std > 1e-9, x0 / np.where(std > 1e-9, std, 1), 0)
    return np.clip(z, -4, 4).astype(np.float32), n


def agreement_by_day(Z, has, moves):
    """[days, columns, horizons]: how each reading moved with the direction that day; NaN with no data."""
    out = np.full((len(Z), Z[0].shape[1], len(HORIZONS)), np.nan, dtype=np.float32)
    for d in range(len(Z)):
        zy, n = standard(np.sign(moves[d]))
        ic = Z[d].T @ (zy / np.maximum(n, 1))
        ic[~has[d]] = np.nan
        out[d] = ic
    return out


def t_values(ic):
    n = np.isfinite(ic).sum(axis=0)
    mean = np.nanmean(ic, axis=0)
    std = np.nanstd(ic, axis=0, ddof=1)
    t = mean / (std / np.sqrt(np.maximum(n, 1)) + 1e-9)
    return np.where((n >= 8) & (std > 1e-6), t, 0), np.nan_to_num(mean)


def pick(ic, Z, train, cols, h, most=80):
    """The readings that agreed with the direction on most earlier days, leaving out near copies."""
    part = ic[train][:, cols, h]
    count = np.isfinite(part).sum(axis=0)
    mean = np.nan_to_num(np.nanmean(part, axis=0))
    score = np.where(count >= 3, np.abs(mean) / (np.nan_to_num(np.nanstd(part, axis=0)) + 0.02), 0)
    order = np.argsort(-score)[:500]
    order = order[score[order] > 0]
    if not len(order):
        return cols[:0], mean[:0]
    z = np.concatenate([Z[d][::5][:, cols[order]] for d in train], axis=0).astype(np.float64)
    z /= np.sqrt((z ** 2).mean(axis=0)) + 1e-9
    corr = np.abs(z.T @ z) / len(z)
    chosen = []
    for i in range(len(order)):
        if not chosen or corr[i, chosen].max() < 0.9:
            chosen.append(i)
        if len(chosen) >= most:
            break
    where = order[chosen]
    return cols[where], np.sign(mean[where])


def fit_day(X, moves, ic, Z, h, k, cols):
    """Three ways of learning from days 0..k-1; each gives the chance of 'up' for every minute of day k."""
    train = list(range(k))
    chosen, sign = pick(ic, Z, train, cols, h)
    out = np.full((len(METHODS), T), np.nan)
    if len(chosen) < 5:
        return out, chosen
    tr = np.concatenate([X[d][:, chosen] for d in train], axis=0).astype(np.float64)
    y = np.concatenate([moves[d][:, h] for d in train])
    mean = np.nan_to_num(np.nanmean(tr, axis=0))
    std = np.nan_to_num(np.nanstd(tr, axis=0))
    std[std < 1e-9] = 1
    tr = np.clip((tr - mean) / std, -4, 4)
    te = np.clip((X[k][:, chosen].astype(np.float64) - mean) / std, -4, 4)
    seen = np.isfinite(y) & (y != 0) & np.isfinite(tr[:, :20]).any(axis=1)
    if seen.sum() < 500:
        return out, chosen
    up = (y[seen] > 0).astype(int)
    if up.min() == up.max():
        return out, chosen
    tr0, te0 = np.nan_to_num(tr), np.nan_to_num(te)
    have = np.isfinite(te[:, :20]).any(axis=1)
    have[:START] = False
    if not have.any():
        return out, chosen
    a, b = tr0[:, :20] @ sign[:20] / 20, te0[:, :20] @ sign[:20] / 20
    model = LogisticRegression(C=0.05, max_iter=200).fit(a[seen, None], up)
    out[0][have] = model.predict_proba(b[have, None])[:, 1]
    model = LogisticRegression(C=0.003, max_iter=200).fit(tr0[seen][:, :40], up)
    out[1][have] = model.predict_proba(te0[have][:, :40])[:, 1]
    model = lgb.train(TREES, lgb.Dataset(tr[seen], up, params={"feature_pre_filter": False}), 80)
    out[2][have] = model.predict(te[have])
    return out, chosen


def right_of(p, move):
    """(right, counted) of one day."""
    use = np.isfinite(p) & np.isfinite(move) & (move != 0)
    return int(((p[use] > 0.5) == (move[use] > 0)).sum()), int(use.sum())


def walk_forward(X, moves, ic, Z, groups, keep_used=False):
    """Chance of up for every group, horizon and day. For each day the method that did best on earlier unseen days
    is the one that speaks."""
    n = len(X)
    said = np.full((len(groups), len(HORIZONS), n, T), np.nan)
    how = np.zeros((len(groups), len(HORIZONS), n), dtype=int)
    used = {}
    for g, cols in enumerate(groups):
        for h in range(len(HORIZONS)):
            tried = np.full((len(METHODS), n, T), np.nan)
            score = np.zeros((len(METHODS), 2))
            for k in range(FIRST_OOS, n):
                tried[:, k], chosen = fit_day(X, moves, ic, Z, h, k, cols)
                best = int(np.argmax(np.where(score[:, 1] > 0, score[:, 0] / np.maximum(score[:, 1], 1), 0.5)))
                said[g, h, k], how[g, h, k] = tried[best, k], best
                for m in range(len(METHODS)):
                    r, c = right_of(tried[m, k], moves[k][:, h])
                    score[m] += (r, c)
                if keep_used and k == n - 1:
                    used[g, h] = chosen[:12]
    return said, how, used


def score(said, moves, days, h, mask=None):
    """Right % over the test days, with a 95% range from drawing whole days again."""
    rows = []
    for k in days:
        p = said[k] if mask is None else np.where(mask[k], said[k], np.nan)
        rows.append(right_of(p, moves[k][:, h]))
    rows = np.array(rows, dtype=float)
    total = rows[:, 1].sum()
    if not total:
        return None
    rng = np.random.default_rng(5)
    draw = rng.integers(0, len(rows), (2000, len(rows)))
    sums = rows[draw].sum(axis=1)
    each = sums[:, 0] / np.maximum(sums[:, 1], 1)
    return {"right": 100 * rows[:, 0].sum() / total, "n": int(total), "days": int((rows[:, 1] > 0).sum()),
            "low": 100 * float(np.quantile(each, 0.025)), "high": 100 * float(np.quantile(each, 0.975))}


def cell(s):
    return "-" if s is None else f"{s['right']:.1f}% ({s['low']:.0f} to {s['high']:.0f})"


def usual_side(moves, days, h):
    y = np.concatenate([moves[k][START:, h] for k in days])
    y = y[np.isfinite(y) & (y != 0)]
    up = float((y > 0).mean())
    return 100 * max(up, 1 - up), 100 * up


# ---------------------------------------------------------------- patterns
def two_conditions(report, X, moves, names, signal, ic):
    """Pairs of 'this is high / low': found on the earlier days only, then checked on the later ones."""
    n = len(X)
    split = max(9, int(n * 0.65))
    early, later = list(range(split)), list(range(split, n))
    report(f"\n## Two-condition patterns\nFound on the first {split} days, then checked on the last {len(later)} "
           "days which played no part in finding them.\n\n| minutes ahead | when | and | says | on the days it was found | on later days |\n|---|---|---|---|---|---|")
    flow_cols = np.array([i for i in range(len(names)) if signal[i] != PRICE and "buyers against sellers (" not in names[i]])
    for h, ahead in enumerate(HORIZONS):
        if ahead == 1:
            continue
        part = ic[early][:, flow_cols, h]
        count = np.isfinite(part).sum(axis=0)
        strength = np.where(count >= 6, np.abs(np.nan_to_num(np.nanmean(part, axis=0))) / (np.nan_to_num(np.nanstd(part, axis=0)) + 0.02), 0)
        chosen = flow_cols[np.argsort(-strength)[:60]]
        x = np.concatenate([X[d][:, chosen] for d in early], axis=0).astype(np.float64)
        high, low = np.nanquantile(x, 0.75, axis=0), np.nanquantile(x, 0.25, axis=0)

        def conditions(d):
            v = X[d][:, chosen].astype(np.float64)
            return np.concatenate([v > high, v < low], axis=1).astype(np.float32)

        counts, ups, days_with = 0, 0, 0
        for d in early:
            c = conditions(d)
            y = moves[d][:, h]
            ok = np.isfinite(y) & (y != 0)
            c = c[ok]
            both = c.T @ c
            counts = counts + both
            ups = ups + c.T @ (c * (y[ok] > 0)[:, None])
            days_with = days_with + (both >= 10)
        share = ups / np.maximum(counts, 1)
        value = np.where((counts >= 200) & (days_with >= 5), np.abs(share - 0.5) * np.sqrt(days_with), 0)
        value = np.triu(value, 1)
        shown = []
        for flat in np.argsort(-value, axis=None):
            i, j = np.unravel_index(flat, value.shape)
            if value[i, j] <= 0 or len(shown) >= 4:
                break
            a, b = int(i), int(j)
            if any(a in pair or b in pair for pair in shown):
                continue
            shown.append((a, b))
            says_up = share[i, j] > 0.5
            yes = total = seen_days = 0
            for d in later:
                c = conditions(d)
                y = moves[d][:, h]
                use = (c[:, a] > 0) & (c[:, b] > 0) & np.isfinite(y) & (y != 0)
                yes += int(((y[use] > 0) == says_up).sum())
                total += int(use.sum())
                seen_days += int(use.sum() >= 10)
            word = lambda c: f"{names[chosen[c % len(chosen)]]} is {'high' if c < len(chosen) else 'low'}"
            was = 100 * (share[i, j] if says_up else 1 - share[i, j])
            now = f"{100 * yes / total:.0f}% of {total} minutes on {seen_days} days" if total else "did not happen"
            report(f"| {ahead} | {word(a)} | {word(b)} | {'UP' if says_up else 'DOWN'} | {was:.0f}% | {now} |")


# ---------------------------------------------------------------- the run
def run(report):
    began = time.time()
    report("# Bias report\n\nOnly overall, net and absolute flow, and buyers and sellers of stocks. Price direction is the NIFTY future's.\n")
    built, names, signal = build(report)
    n = len(built)
    dates = [d["date"] for d in built]
    X = [d["x"] for d in built]
    moves = [d["move"] for d in built]
    late = [d["late"] for d in built]
    report(f"\nDays used: **{n}** ({dates[0]} to {dates[-1]}). Readings per minute: **{len(names):,}**. "
           f"Built in {(time.time() - began) / 60:.0f} minutes.")
    if n < FIRST_TEST + 4:
        report("Too few days to learn and also test.")
        return
    Z, has = [], []
    for d in range(n):
        z, count = standard(X[d])
        Z.append(z)
        has.append(count >= 60)
    ic = agreement_by_day(Z, has, moves)
    flow_cols = np.nonzero(signal != PRICE)[0]
    groups = [np.nonzero(signal == g)[0] for g in range(len(SIGNALS))] + [flow_cols, np.nonzero(signal == PRICE)[0]]
    said, how, used = walk_forward(X, moves, ic, Z, groups, keep_used=True)
    test = list(range(FIRST_TEST, n))

    report(f"\n## Right on unseen days\nTest days: {len(test)} ({dates[test[0]]} to {dates[-1]}). Each value: right % (95% range). "
           "Green = up, red = down.\n\n| signal | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
    real = np.full((len(NAMES), len(HORIZONS)), np.nan)
    for g, name in enumerate(NAMES):
        row = []
        for h in range(len(HORIZONS)):
            s = score(said[g, h], moves, test, h)
            real[g, h] = s["right"] if s else np.nan
            row.append(cell(s))
        report(f"| {name} | " + " | ".join(row) + " |")
    usual = [usual_side(moves, test, h) for h in range(len(HORIZONS))]
    report("| (always saying the more common side) | " + " | ".join(f"{u[0]:.1f}%" for u in usual) + " |")
    report("| (share of minutes that went up) | " + " | ".join(f"{u[1]:.1f}%" for u in usual) + " |")
    report("| OVERALL, but entering 1 minute later | " + " | ".join(cell(score(said[OVERALL, h], late, test, h)) for h in range(len(HORIZONS))) + " |")
    report("| (method used by OVERALL on the last day) | " + " | ".join(METHODS[how[OVERALL, h, n - 1]] for h in range(len(HORIZONS))) + " |")

    # how sure: compared with how sure it had been on earlier unseen days
    report("\n## Strong or weak\nHow far the chance is from 50-50, ranked against earlier days.\n\n"
           "| minutes ahead | strength | colour | right | minutes | days |\n|---|---|---|---|---|---|")
    for h, ahead in enumerate(HORIZONS):
        level = np.zeros((n, T), dtype=int) - 1
        for k in test:
            past = np.abs(said[OVERALL, h, FIRST_OOS:k] - 0.5)
            past = past[np.isfinite(past)]
            if len(past):
                mid, high = np.quantile(past, [0.5, 0.8])
                now = np.abs(said[OVERALL, h, k] - 0.5)
                level[k] = np.where(now >= high, 2, np.where(now >= mid, 1, 0))
        green = said[OVERALL, h] > 0.5
        for lv, word in ((2, "strong"), (1, "medium"), (0, "weak")):
            for colour, mask in (("GREEN", (level == lv) & green), ("RED", (level == lv) & ~green)):
                s = score(said[OVERALL, h], moves, test, h, mask)
                if s:
                    report(f"| {ahead} | {word} | {colour} | {cell(s)} | {s['n']} | {s['days']} |")

    report("\n## When the five signals agree\n| minutes ahead | green of 5 | market went up | minutes | days | average points |\n|---|---|---|---|---|---|")
    for h, ahead in enumerate(HORIZONS):
        buckets = {}
        for k in test:
            votes = said[:len(SIGNALS), h, k]
            y = moves[k][:, h]
            full = np.isfinite(votes).all(axis=0) & np.isfinite(y) & (y != 0)
            green = (votes > 0.5).sum(axis=0)
            for g in range(len(SIGNALS) + 1):
                use = full & (green == g)
                if use.any():
                    b = buckets.setdefault(g, [0, 0, 0, 0.0])
                    b[0] += int((y[use] > 0).sum())
                    b[1] += int(use.sum())
                    b[2] += 1
                    b[3] += float(y[use].sum())
        for g in sorted(buckets, reverse=True):
            up, total, days, points = buckets[g]
            report(f"| {ahead} | {g} | {100 * up / total:.0f}% | {total} | {days} | {points / total:+.1f} |")

    report("\n## Day by day (OVERALL)\n| day | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
    for k in test:
        row = []
        for h in range(len(HORIZONS)):
            r, c = right_of(said[OVERALL, h, k], moves[k][:, h])
            row.append(f"{100 * r / c:.0f}%" if c else "-")
        report(f"| {dates[k]} | " + " | ".join(row) + " |")

    report("\n## The plain reading, with no learning\nThe flow is positive = say up; negative = say down. All days. "
           "Below 50% means the opposite worked.\n\n| reading | " + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
    plain = [f"{g} {f} {r}, % (now)" for g in ("current", "all expiries") for f in FLOWS for r in ("ATM±5", "ATM±10", "all strikes")]
    plain += [f"top 10 options {f} ATM±5: aggregate % (now)" for f in FLOWS]
    plain += [f"{s}, all stocks: buyers against sellers by weight (now)" for s in ("NSE cash", "BSE cash", "near future")]
    at = {name: i for i, name in enumerate(names)}
    for name in plain:
        i = at.get(name)
        if i is None:
            continue
        p = np.stack([np.where(np.isfinite(x[:, i]), np.where(x[:, i] > 0, 1.0, 0.0), np.nan) for x in X])
        p[:, :START] = np.nan
        report(f"| {name.replace(' (now)', '')} | " + " | ".join(cell(score(p, moves, range(n), h)) for h in range(len(HORIZONS))) + " |")

    two_conditions(report, X, moves, names, signal, ic)

    # one reading at a time, against what luck gives with this many tries
    rng = np.random.default_rng(11)
    shifted = lambda: [np.roll(m, int(rng.integers(60, T - 60)), axis=0) for m in moves]   # same moves, wrong minutes
    luck_max = np.array([np.abs(t_values(agreement_by_day(Z, has, shifted())[:, flow_cols])[0]).max(axis=0) for _ in range(100)])
    need = np.quantile(luck_max, 0.95, axis=0)
    tv, mean = t_values(ic)
    report("\n## Single readings that beat luck\nA reading counts only if it is stronger than the best that 100 meaningless runs "
           "produced.\n\n| minutes ahead | how many beat luck | strongest reading | higher means | days agreeing |\n|---|---|---|---|---|")
    for h, ahead in enumerate(HORIZONS):
        over = flow_cols[np.abs(tv[flow_cols, h]) > need[h]]
        best = flow_cols[np.argmax(np.abs(tv[flow_cols, h]))]
        have = ic[:, best, h][np.isfinite(ic[:, best, h])]
        same = int((np.sign(have) == np.sign(mean[best, h])).sum())
        report(f"| {ahead} | {len(over)} | {names[best]} | {'UP' if mean[best, h] > 0 else 'DOWN'} | {same} of {len(have)} |")

    report("\n## What the OVERALL signal looked at on the last day")
    for h, ahead in enumerate(HORIZONS):
        report(f"- {ahead}m: " + "; ".join(names[i] for i in used.get((OVERALL, h), [])[:8]))
    report(f"\nMain results took {(time.time() - began) / 60:.0f} minutes. Now the luck check.")

    # the whole procedure again on wrong minutes: what it scores when there is nothing to find
    luck = []
    for i in range(SHUFFLES):
        wrong = shifted()
        fake, _, _ = walk_forward(X, wrong, agreement_by_day(Z, has, wrong), Z, groups)
        table = np.full(real.shape, np.nan)
        for g in range(len(NAMES)):
            for h in range(len(HORIZONS)):
                s = score(fake[g, h], wrong, test, h)
                table[g, h] = s["right"] if s else np.nan
        luck.append(table)
        stack = np.array(luck)
        if i in (4, 9, SHUFFLES - 1):
            high = np.nanquantile(stack, 0.95, axis=0)
            report(f"\n## Against luck ({i + 1} meaningless runs)\nRight % that only 1 meaningless run in 20 reached. "
                   "**BEATS** = the real result is above it, above the price-only signal and above the common side.\n\n| signal | "
                   + " | ".join(f"{h}m" for h in HORIZONS) + " |\n|---|" + "---|" * len(HORIZONS))
            for g, name in enumerate(NAMES):
                row = []
                for h in range(len(HORIZONS)):
                    bar = max(high[g, h], usual[h][0], real[PRICE, h] if g != PRICE else 0)
                    row.append(f"{real[g, h]:.1f} vs {high[g, h]:.1f}" + (" **BEATS**" if real[g, h] > bar else ""))
                report(f"| {name} | " + " | ".join(row) + " |")
    report(f"\nAll done in {(time.time() - began) / 60:.0f} minutes.")
