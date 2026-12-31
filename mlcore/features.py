"""One recorded day -> blocks of values, one row per minute. Every value uses only what was known by that minute."""
import warnings
from datetime import date as Date

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import data, private
from .config import CONS, OFFSETS, RANGES, ROOT, SLOTS, TOP_STOCKS, WINDOWS
from .data import B, O, P, S, T, V

warnings.filterwarnings("ignore", category=RuntimeWarning)
LEGS = ["cb", "cs", "pb", "ps", "coi", "poi", "cv", "pv"]
F = private.load()                   # the calculations kept out of this code
SUMS = F.SUMS
RANGE_NAMES = LEGS + [n for n in SUMS] + [n + "%" for n in SUMS] + ["OIchgPE-CE", "VolCE-PE"]


def rname(r):
    return "all" if r == 999 else f"±{r}"


# ---------------------------------------------------------------- small tools
def ffill(a):
    mask = np.isnan(a)
    idx = np.where(~mask, np.arange(a.shape[0]).reshape((-1,) + (1,) * (a.ndim - 1)), 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def last_reading(a):
    """[..., T, 6] -> the last reading that exists in each minute."""
    i = 5 - np.argmax(~np.isnan(a[..., ::-1]), axis=-1)
    return np.take_along_axis(a, i[..., None], axis=-1)[..., 0]


def price_readings(a):
    """[T, 6] one price per 10 seconds, gaps carried forward only (never backward)."""
    flat = np.where(a > 0, a, np.nan).reshape(T * 6)
    return ffill(flat).reshape(T, 6)


def clean(x):
    """[T, n]: a value far from the previous 15 minutes (only the past is used) is replaced by their middle."""
    df = pd.DataFrame(x)
    past = df.shift(1)
    med = past.rolling(15, min_periods=5).median()
    mad = (past - med).abs().rolling(15, min_periods=5).median()
    bad = ((df - med).abs() > 7 * 1.4826 * mad) & (mad > 0)
    return df.mask(bad, med).to_numpy(np.float64)


def lag(x, w):
    """x as it was w minutes earlier (NaN before the open)."""
    out = np.full(x.shape, np.nan, dtype=x.dtype)
    out[w:] = x[:-w]
    return out


class Block:
    def __init__(self):
        self.names, self.cols = [], []

    def add(self, name, col):
        self.names.append(name)
        self.cols.append(np.asarray(col, dtype=np.float32).reshape(T))

    def many(self, names, mat):
        self.names += list(names)
        self.cols += list(np.asarray(mat, dtype=np.float32).T)

    def done(self):
        x = np.stack(self.cols, axis=1)
        x[~np.isfinite(x)] = np.nan
        return self.names, x


# ---------------------------------------------------------------- one option chain
def read_chain(syms, root, expiry):
    """Per strike [T, K] series of one expiry. None if there is too little."""
    found = {}
    for sym, a in syms.items():
        k, side = data.strike_of(sym, root, expiry)
        if k is not None:
            found[(k, side)] = a
    strikes = np.array(sorted({k for k, _ in found}), dtype=np.float64)
    if len(strikes) < 3:
        return None
    empty = np.full((5, T, 6), np.nan, dtype=np.float32)
    out = {"k": strikes}
    for side, s in (("CE", "c"), ("PE", "p")):
        st = np.stack([found.get((k, side), empty) for k in strikes], axis=1).astype(np.float64)   # [5, K, T, 6]
        last = {f: ffill(last_reading(st[f]).T) for f in (P, V, O, B, S)}                          # [T, K]
        out[s + "e_px"] = np.where(last[P] > 0, last[P], np.nan)
        out[s + "b"] = np.nan_to_num(clean(last[B]))
        out[s + "s"] = np.nan_to_num(clean(last[S]))
        oi = clean(last[O])
        first = np.argmax(~np.isnan(oi), axis=0)
        out[s + "_oi"] = np.nan_to_num(oi)
        out[s + "oi"] = np.nan_to_num(oi - np.take_along_axis(oi, first[None], axis=0))             # change since open
        per = np.zeros_like(last[V])
        per[1:] = np.clip(np.nan_to_num(last[V][1:] - last[V][:-1]), 0, None)
        out[s + "v"] = np.nan_to_num(clean(per))
    return out


def range_values(ch, spot, back):
    """[T, ranges, names]: totals `back` minutes ago, for the strikes that are in range NOW."""
    k, K = ch["k"], len(ch["k"])
    cut = np.searchsorted(k, np.nan_to_num(spot), side="left")
    lo = np.stack([np.zeros(T, int) if r == 999 else np.clip(cut - r, 0, K) for r in RANGES], axis=1)
    hi = np.stack([np.full(T, K) if r == 999 else np.clip(cut + r, 0, K) for r in RANGES], axis=1)
    sums = {}
    for name in LEGS:
        cum = np.hstack([np.zeros((T, 1)), np.cumsum(ch[name], axis=1)])
        if back:
            cum = lag(cum, back)
        sums[name] = np.take_along_axis(cum, hi, axis=1) - np.take_along_axis(cum, lo, axis=1)
    cols = [sums[n] for n in LEGS]
    nums, pcts = [], []
    for num, den in SUMS.values():
        n = sum(sums[k_] * c for k_, c in num.items())
        d = sum(sums[k_] * c for k_, c in den.items())
        nums.append(n)
        pcts.append(np.where(d != 0, 100 * n / d, 0))
    cols += nums + pcts + [sums["poi"] - sums["coi"], sums["cv"] - sums["pv"]]
    return np.stack(cols, axis=2)


def greeks(px, spot, k, years, call):
    """Implied volatility by halving, then delta, gamma, theta (per day), vega (per 1%). Rate taken as zero."""
    s = spot[:, None]
    t = years[:, None]
    lo, hi = np.full(px.shape, 0.01), np.full(px.shape, 5.0)
    for _ in range(32):
        mid = (lo + hi) / 2
        sd = mid * np.sqrt(t)
        d1 = np.log(s / k) / sd + sd / 2
        model = s * ndtr(d1) - k * ndtr(d1 - sd) if call else k * ndtr(sd - d1) - s * ndtr(-d1)
        lo = np.where(model < px, mid, lo)
        hi = np.where(model < px, hi, mid)
    iv = (lo + hi) / 2
    sd = iv * np.sqrt(t)
    d1 = np.log(s / k) / sd + sd / 2
    pdf = np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi)
    delta = ndtr(d1) if call else ndtr(d1) - 1
    bad = ~np.isfinite(px) | (iv <= 0.0101) | (iv >= 4.99)
    out = [iv * 100, delta, pdf / (s * sd), -s * pdf * iv / (2 * np.sqrt(t)) / 365, s * pdf * np.sqrt(t) / 100]
    out = [np.where(bad, np.nan, v) for v in out]
    # deep in or out of the money the price barely depends on volatility: delta is then 0 or 1
    edge = ndtr(np.log(s / k) / 1e-3) if call else ndtr(np.log(s / k) / 1e-3) - 1
    out[1] = np.where(np.isnan(out[1]) & np.isfinite(px), edge, out[1])
    return out


def years_left(date, expiry):
    days = (Date.fromisoformat(expiry) - Date.fromisoformat(date)).days
    left = days * 1440 + (15 * 60 + 30) - (9 * 60 + 15 + np.arange(T) + 1)
    return np.maximum(left, 2) / (365 * 1440)


def expiry_block(date, slot, expiry, ch, spot, hi_min, lo_min):
    """All values of one expiry. Returns {block name: (names, matrix)} and the levels kept for the level study."""
    K = len(ch["k"])
    step = np.median(np.diff(ch["k"]))
    atm = np.argmin(np.abs(ch["k"][None, :] - np.nan_to_num(spot)[:, None]), axis=1)
    idx = atm[:, None] + np.array(OFFSETS)[None, :]
    ok = (idx >= 0) & (idx < K)
    idx = np.clip(idx, 0, K - 1)

    def at(m):                                     # [T, K] by strike -> [T, offsets] around ATM
        return np.where(ok, np.take_along_axis(m, idx, axis=1), np.nan)

    years = years_left(date, expiry)
    g_c = greeks(ch["ce_px"], spot, ch["k"][None, :], years, True)
    g_p = greeks(ch["pe_px"], spot, ch["k"][None, :], years, False)
    own = F.option_values(ch, spot, g_c[1], g_p[1], atm, step)

    out = {}
    base = {0: range_values(ch, spot, 0)}
    names = [f"{slot}|range {rname(r)}|{n}" for r in RANGES for n in RANGE_NAMES]
    out["range"] = (names, base[0].reshape(T, -1).astype(np.float32))
    for w in WINDOWS:
        now = range_values(ch, spot, 0)
        one, two = range_values(ch, spot, w), range_values(ch, spot, 2 * w) if 2 * w < T else None
        speed = now - one
        out[f"speed{w}"] = ([f"{n}|change {w}m" for n in names], speed.reshape(T, -1).astype(np.float32))
        accel = speed - (one - two) if two is not None else np.full(speed.shape, np.nan)
        out[f"accel{w}"] = ([f"{n}|acceleration {w}m" for n in names], accel.reshape(T, -1).astype(np.float32))

    b = Block()
    tag = [f"ATM{o:+d}" for o in OFFSETS]
    for label, m in (("cb", ch["cb"]), ("cs", ch["cs"]), ("pb", ch["pb"]), ("ps", ch["ps"]), ("call OI", ch["c_oi"]),
                     ("put OI", ch["p_oi"]), ("call OI change", ch["coi"]), ("put OI change", ch["poi"]),
                     ("call volume", ch["cv"]), ("put volume", ch["pv"]), ("call price", ch["ce_px"]), ("put price", ch["pe_px"]),
                     ("call time value", ch["ce_px"] - np.maximum(spot[:, None] - ch["k"][None, :], 0)),
                     ("put time value", ch["pe_px"] - np.maximum(ch["k"][None, :] - spot[:, None], 0)),
                     ("call buy %", 100 * (ch["cb"] - ch["cs"]) / (ch["cb"] + ch["cs"])),
                     ("put sell %", 100 * (ch["ps"] - ch["pb"]) / (ch["ps"] + ch["pb"])),
                     *own["per_strike"],
                     ("call IV", g_c[0]), ("put IV", g_p[0]), ("call delta", g_c[1]), ("put delta", g_p[1]),
                     ("call gamma", g_c[2]), ("put gamma", g_p[2]), ("call theta", g_c[3]), ("put theta", g_p[3]),
                     ("call vega", g_c[4]), ("put vega", g_p[4]),
                     *own["per_strike_last"]):
        b.many([f"{slot}|strike {t}|{label}" for t in tag], at(m))
    out["strike"] = b.done()

    # -------- levels on the price axis
    lv = own["levels"]
    b = Block()
    for label, series in lv.items():
        d = series - spot
        b.add(f"{slot}|level {label}|pts", d)
        for w in (1, 5, 15, 30, 60):
            move = series - lag(series, w)
            b.add(f"{slot}|level {label}|moved {w}m", move)
            b.add(f"{slot}|level {label}|speed change {w}m", move - lag(move, w))
        for w in (1, 5, 15):
            lo_w = pd.Series(lo_min).rolling(w, min_periods=1).min().to_numpy()
            hi_w = pd.Series(hi_min).rolling(w, min_periods=1).max().to_numpy()
            before = lag(spot, w)
            b.add(f"{slot}|level {label}|touched {w}m", np.where(np.isfinite(series), (lo_w <= series) & (hi_w >= series), np.nan))
            b.add(f"{slot}|level {label}|crossed {w}m", np.where(np.isfinite(series) & np.isfinite(before),
                                                               np.sign(spot - series) - np.sign(before - series), np.nan))
    for o in range(-5, 6):                                   # how each line near the money moves
        i = np.clip(atm + o, 0, K - 1)
        for label, m in own["lines"].items():
            fixed = m[np.arange(T), i]
            for w in (1, 5, 15, 30, 60):
                past = np.full(T, np.nan)
                past[w:] = m[np.arange(T - w), i[w:]]        # the same strike w minutes earlier
                b.add(f"{slot}|strike ATM{o:+d}|{label} moved {w}m", fixed - past)
    lines = np.concatenate([at(m)[:, 30:51] for m in own["lines"].values()], axis=1)
    for width in (10, 25):
        b.add(f"{slot}|lines within {width} pts of price", (np.abs(lines - spot[:, None]) <= width).sum(axis=1))
    straddle = (ch["ce_px"] + ch["pe_px"])[np.arange(T), atm]
    b.add(f"{slot}|ATM straddle", straddle)
    for w in (5, 15, 30):
        b.add(f"{slot}|ATM straddle change {w}m", straddle - lag(straddle, w))
    for name, value in own["extra"]:
        b.add(f"{slot}|{name}", value)
    out["level"] = b.done()
    keep = {n: lv[n] for n in own["keep"]}
    keep.update({f"{n} (as 15 minutes before)": lag(lv[n], 15) for n in own["keep_old"]})
    return out, keep


# ---------------------------------------------------------------- stocks, futures, price
def imbalance(a):
    b, s = np.nan_to_num(ffill(last_reading(a[B]))), np.nan_to_num(ffill(last_reading(a[S])))
    b, s = clean(b[:, None])[:, 0], clean(s[:, None])[:, 0]
    return np.nan_to_num(b - s), np.where(b + s > 0, 100 * (b - s) / np.where(b + s > 0, b + s, 1), np.nan)


def stock_blocks(date, names, weights, members, top):
    """Every NIFTY stock: cash on both exchanges, futures; the top ten also their options."""
    b = Block()
    agg = {}
    nothing = np.full(T, np.nan)
    opt_names = LEGS + [n + "%" for n in SUMS]
    small = list(range(1, 11))
    per_strike = ["cb", "cs", "pb", "ps", "c_oi", "p_oi", "cv", "pv", "ce_px", "pe_px"]
    total_w = sum(weights.get(s, 0) for s in members) or 1

    def total(key, value, w):
        have = np.isfinite(value)
        num, den = agg.setdefault(key, [np.zeros(T), np.zeros(T)])
        num[have] += w * value[have]
        den[have] += w

    for sym in members:
        doc = data.parse(data.get(f"days/{date}/stocks/{sym}.json.gz")) if f"stocks/{sym}.json.gz" in names else {}
        w = weights.get(sym, 0) / total_w
        first = lambda key: next(iter(doc[key].values()), None) if doc.get(key) else None
        price = None
        for ex in ("NSE", "BSE"):
            a = first((ex, "Stock Cash"))
            value = imbalance(a)[1] if a is not None else nothing
            b.add(f"stock {sym}|{ex} cash buy %", value)
            total(f"{ex} cash buy %", value, w)
            if a is not None and price is None:
                price = price_readings(a[P])[:, 5]
        fut_keys = sorted((k for k in doc if k[1].startswith("Stock Fut")), key=lambda k: k[1][-10:])[:2]
        for n, label in enumerate(("near", "next")):
            a = first(fut_keys[n]) if len(fut_keys) > n else None
            value = imbalance(a)[1] if a is not None else nothing
            b.add(f"stock {sym}|{label} future buy %", value)
            total(f"{label} future buy %", value, w)
            oi = ffill(last_reading(a[O])) if a is not None else nothing
            start = oi[np.argmax(np.isfinite(oi))] if np.isfinite(oi).any() else np.nan
            change = 100 * (oi / start - 1) if start and np.isfinite(start) else nothing
            b.add(f"stock {sym}|{label} future OI change %", change)
            total(f"{label} future OI change %", change, w)
        if price is None:
            price = nothing
        move = 100 * (price / price[np.argmax(np.isfinite(price))] - 1) if np.isfinite(price).any() else nothing
        b.add(f"stock {sym}|price from open %", move)
        total("stocks price from open %", move, w)
        for wmin in (1, 5, 15):
            b.add(f"stock {sym}|price change {wmin}m %", 100 * (price / lag(price, wmin) - 1))
            total(f"stocks price change {wmin}m %", 100 * (price / lag(price, wmin) - 1), w)
        total("stocks up share", np.sign(price - lag(price, 1)), w)

    for rank in range(TOP_STOCKS):                        # fixed columns by weight rank, so days line up
        sym = top[rank] if rank < len(top) else None
        doc = data.parse(data.get(f"days/{date}/stocks/{sym}.json.gz")) if sym and f"stocks/{sym}.json.gz" in names else {}
        keys = sorted((k for k in doc if k[1].startswith("Option")), key=lambda k: k[1][7:])
        ch = read_chain(doc[keys[0]], sym, keys[0][1][7:]) if keys else None
        spot = None
        a = next(iter(doc.get(("NSE", "Stock Cash"), {}).values()), None)
        if a is not None:
            spot = price_readings(a[P])[:, 5]
        w = weights.get(sym, 0) / total_w if sym else 0
        labels = [f"top stock {rank + 1}|options {rname(r)}|{n}" for r in small for n in opt_names]
        strike_labels = [f"top stock {rank + 1}|strike ATM{o:+d}|{n}" for n in
                         ("cb", "cs", "pb", "ps", "call OI", "put OI", "call volume", "put volume", "call price", "put price")
                         for o in range(-10, 11)]
        if ch is None or spot is None:
            b.many(labels, np.full((T, len(labels)), np.nan))
            b.many(strike_labels, np.full((T, len(strike_labels)), np.nan))
            continue
        cols = [LEGS.index(n) for n in LEGS] + [RANGE_NAMES.index(n + "%") for n in SUMS]
        vals = range_values(ch, spot, 0)[:, :10][:, :, cols]
        b.many(labels, vals.reshape(T, -1))
        for j, r in enumerate(small):
            for n_i, n in enumerate(opt_names):
                total(f"top stock options {rname(r)}|{n}", vals[:, j, n_i], w)
        K = len(ch["k"])
        atm = np.argmin(np.abs(ch["k"][None, :] - np.nan_to_num(spot)[:, None]), axis=1)
        idx = atm[:, None] + np.arange(-10, 11)[None, :]
        ok = (idx >= 0) & (idx < K)
        idx = np.clip(idx, 0, K - 1)
        b.many(strike_labels, np.concatenate([np.where(ok, np.take_along_axis(ch[n], idx, axis=1), np.nan)
                                              for n in per_strike], axis=1))

    keys = [f"{e} cash buy %" for e in ("NSE", "BSE")] + [f"{n} future {x}" for n in ("near", "next") for x in ("buy %", "OI change %")]
    keys += ["stocks price from open %", "stocks up share"] + [f"stocks price change {w}m %" for w in (1, 5, 15)]
    keys += [f"top stock options {rname(r)}|{n}" for r in small for n in opt_names]
    for key in keys:
        num, den = agg.get(key, [np.zeros(T), np.zeros(T)])
        value = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        b.add(f"weighted|{key}", value)
        for w in (1, 5, 15, 30, 60):
            b.add(f"weighted|{key}|change {w}m", value - lag(value, w))
    return b.done()


def future_block(date, spot):
    b = Block()
    doc = data.parse(data.get(f"days/{date}/{ROOT}/futures.json.gz"))
    keys = sorted((k for k in doc if k[1][-10:] >= date), key=lambda k: k[1][-10:])[:2]
    for n, label in enumerate(("near", "next")):
        a = next(iter(doc[keys[n]].values()), None) if len(keys) > n else None
        if a is None:
            price = diff = pct = oi = per = np.full(T, np.nan)
        else:
            price = price_readings(a[P])[:, 5]
            diff, pct = imbalance(a)
            oi = ffill(last_reading(a[O]))
            vol = ffill(last_reading(a[V]))
            per = np.clip(vol - lag(vol, 1), 0, None)
        for name, value in (("premium pts", price - spot), ("buy-sell", diff), ("buy %", pct), ("OI", oi), ("volume per minute", per)):
            b.add(f"index future {label}|{name}", value)
            for w in (1, 5, 15, 30, 60):
                b.add(f"index future {label}|{name}|change {w}m", value - lag(value, w))
    return b.done()


def price_block(date, spot, hi_min, lo_min, prev_close):
    """Price and time only, no flow: the flow model has to beat a model that sees just this."""
    b = Block()
    for w in (1, 2, 3, 5, 10, 15, 30, 60):
        b.add(f"price|change {w}m", spot - lag(spot, w))
    first = spot[np.argmax(np.isfinite(spot))]
    b.add("price|from open", spot - first)
    b.add("price|below day high", np.fmax.accumulate(hi_min) - spot)
    b.add("price|above day low", spot - np.fmin.accumulate(lo_min))
    b.add("price|gap at open", np.full(T, first - prev_close if prev_close else np.nan))
    step = pd.Series(spot).diff()
    for w in (5, 15, 60):
        b.add(f"price|swing {w}m", step.rolling(w, min_periods=3).std())
        b.add(f"price|range {w}m", pd.Series(hi_min).rolling(w, min_periods=1).max() - pd.Series(lo_min).rolling(w, min_periods=1).min())
    minute = np.arange(T)
    b.add("time|minutes since open", minute)
    b.add("time|minutes to close", T - minute)
    b.add("time|day of week", np.full(T, Date.fromisoformat(date).weekday()))
    return b


def monthly(e, exps):
    return int(e[8:10]) >= 22 and not any(x > e and x[:7] == e[:7] for x in exps)


def slots_of(exps):
    """current, next, the nearest monthly that is neither, then the rest by nearness."""
    out = {}
    if exps:
        out["C"] = exps[0]
    if len(exps) > 1:
        out["N"] = exps[1]
    m = next((e for e in exps[2:] if monthly(e, exps)), None)
    if m:
        out["M"] = m
    for slot, e in zip(SLOTS[3:], [e for e in exps[2:] if e != m]):
        out[slot] = e
    return out


def build_day(date, names, members, weights, top, prev_close):
    """Everything about one day. Returns None if the day cannot be used."""
    spot_doc = data.parse(data.get(f"days/{date}/{ROOT}/spot.json.gz"))
    spot_a = next((a for syms in spot_doc.values() for a in syms.values()), None)
    exps = sorted(n[len(ROOT) + 8:-8] for n in names if n.startswith(f"{ROOT}/option-"))
    exps = [e for e in exps if e >= date]
    if spot_a is None or not exps or data.minutes_with(spot_a, P).sum() < 300:
        return None
    six = price_readings(spot_a[P])
    spot = six[:, 5]
    hi_min, lo_min = np.nanmax(six, axis=1), np.nanmin(six, axis=1)

    blocks, keep, info = {}, {}, {}
    slots = slots_of(exps)
    for slot, e in slots.items():
        doc = data.parse(data.get(f"days/{date}/{ROOT}/option-{e}.json.gz"))
        ch = read_chain({s: a for d in doc.values() for s, a in d.items()}, ROOT, e)
        if ch is None:
            continue
        out, lv = expiry_block(date, slot, e, ch, spot, hi_min, lo_min)
        for name, value in out.items():
            blocks[f"{slot}.{name}"] = value
        if slot in ("C", "N", "M"):
            keep.update({f"{slot}|{n}": v for n, v in lv.items()})
        info[slot] = e

    b = price_block(date, spot, hi_min, lo_min, prev_close)
    for slot in SLOTS:
        left = (Date.fromisoformat(slots[slot]) - Date.fromisoformat(date)).days if slot in slots else np.nan
        b.add(f"time|days to expiry {slot}", np.full(T, left))
    b.add("time|expiry day", np.full(T, float(slots.get("C") == date)))
    blocks["price"] = b.done()
    blocks["future"] = future_block(date, spot)
    blocks["stocks"] = stock_blocks(date, names, weights, members, top)
    return {"date": date, "six": six, "spot": spot, "blocks": blocks, "levels": keep, "expiries": info,
            "expiry_day": slots.get("C") == date, "close": float(spot[np.isfinite(spot)][-1])}
