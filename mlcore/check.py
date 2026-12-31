"""Data check: what is really recorded, day by day, for NIFTY."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import data
from .data import B, O, P, S, T, V

ROOT, CONS = "NIFTY", "NIFTY50"


def pct(x):
    return f"{100 * float(np.mean(x)):.0f}%" if np.size(x) else "-"


def one_index(date, names):
    out = {"date": date, "notes": [], "samples": {}}
    meta = data.get(f"days/{date}/index.json") or {}
    out["complete"], out["missing"] = meta.get("complete"), len(meta.get("missing_minutes") or [])

    spot = data.parse(data.get(f"days/{date}/{ROOT}/spot.json.gz"))
    arrays = [(s, a) for syms in spot.values() for s, a in syms.items()]
    out["spot_min"] = int(data.minutes_with(arrays[0][1], P).sum()) if arrays else 0
    if arrays:
        out["samples"]["spot"] = arrays[0][0]

    fut = data.parse(data.get(f"days/{date}/{ROOT}/futures.json.gz"))
    out["fut"] = []
    for (_, expiry), syms in sorted(fut.items()):
        for s, a in syms.items():
            out["fut"].append(f"{expiry[-10:]} ({int(data.minutes_with(a, P).sum())} min)")
            out["samples"].setdefault("index future", s)

    exps = sorted(n[len(ROOT) + 8:-8] for n in names if n.startswith(f"{ROOT}/option-"))
    out["expiries"] = []
    for e in exps:
        doc = data.parse(data.get(f"days/{date}/{ROOT}/option-{e}.json.gz"))
        syms = {s: a for d in doc.values() for s, a in d.items()}
        strikes, bad = set(), 0
        for s in syms:
            k, side = data.strike_of(s, ROOT, e)
            if k is None:
                bad += 1
            else:
                strikes.add(k)
        if not syms:
            continue
        stack = np.stack(list(syms.values()))            # [n, 5, T, 6]
        have = (np.nan_to_num(stack) > 0).any(axis=3)    # [n, 5, T]
        live = have[:, P].any(axis=0)
        ks = sorted(strikes)
        out["expiries"].append({"expiry": e, "symbols": len(syms), "strikes": len(ks), "unread": bad,
                                "range": f"{ks[0]:.0f}-{ks[-1]:.0f}" if ks else "-",
                                "minutes": int(live.sum()),
                                **{k: pct(have[:, f][:, live]) if live.any() else "-"
                                   for k, f in (("price", P), ("volume", V), ("oi", O), ("buy", B), ("sell", S))}})
        out["samples"].setdefault("option", sorted(syms)[len(syms) // 2])
        out["samples"].setdefault("option expiry", e)

    cons = (data.get(f"days/{date}/constituents.json") or {}).get(CONS) or []
    out["members"] = {c["symbol"]: float(c.get("weight_pct") or 0) for c in cons}
    return out


def one_stock(date, sym):
    doc = data.parse(data.get(f"days/{date}/stocks/{sym}.json.gz"))
    got = {"nse": False, "bse": False, "fut": 0, "opt": 0, "samples": {}}
    for (exchange, expiry), syms in doc.items():
        if not syms:
            continue
        first = sorted(syms)[len(syms) // 2]
        if expiry == "Stock Cash":
            got["nse" if exchange == "NSE" else "bse"] = any(data.minutes_with(a, B).sum() > 60 for a in syms.values())
            got["samples"][f"stock {exchange} cash"] = first
        elif expiry.startswith("Stock Fut"):
            got["fut"] += 1
            got["samples"]["stock future"] = first
        elif expiry.startswith("Option"):
            got["opt"] = max(got["opt"], len(syms))
            got["samples"]["stock option"] = f"{first} (expiry {expiry[7:]})"
    return got


def run(report):
    began = time.time()
    days = data.days()
    report(f"# Data check\n\nDays found: **{len(days)}**" + (f" ({min(days)} to {max(days)})" if days else ""))
    rows, detail, samples, usable = [], [], {}, []
    for date, names in days.items():
        try:
            d = one_index(date, names)
            have = [s for s in d["members"] if f"stocks/{s}.json.gz" in names]
            with ThreadPoolExecutor(6) as pool:
                stocks = list(pool.map(lambda s: one_stock(date, s), have))
        except Exception as e:                                  # one broken day must not hide the others
            rows.append(f"| {date} | could not be read: {type(e).__name__}: {str(e)[:100]} |")
            continue
        near = next((x for x in d["expiries"] if x["expiry"] >= date), None)
        ok = d["spot_min"] >= 300 and near is not None and near["minutes"] >= 300
        usable += [date] if ok else []
        samples.update(d["samples"])
        for s in stocks:
            samples.update(s["samples"])
        mb = sum(v for k, v in names.items() if k.startswith(ROOT + "/") or k[7:-8] in d["members"]) / 1e6
        rows.append(f"| {date} | {'yes' if ok else 'NO'} | {d['spot_min']}/{T} | {d['missing']} | {len(d['expiries'])} "
                    f"| {len(d['fut'])} | {len(d['members'])} | {sum(s['nse'] for s in stocks)} | {sum(s['bse'] for s in stocks)} "
                    f"| {sum(s['fut'] > 0 for s in stocks)} | {sum(s['opt'] > 0 for s in stocks)} | {mb:.0f} |")
        detail.append(f"\n### {date}\nIndex futures: {', '.join(d['fut']) or 'none'}\n\n"
                      "| expiry | strikes | range | unread names | minutes | price | volume | OI | buy qty | sell qty |\n"
                      "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
                          f"| {x['expiry']} | {x['strikes']} | {x['range']} | {x['unread']} | {x['minutes']} | {x['price']} "
                          f"| {x['volume']} | {x['oi']} | {x['buy']} | {x['sell']} |" for x in d["expiries"]))
        print(f"{date} done, {time.time() - began:.0f}s", flush=True)
    report(f"Usable days (price and nearest expiry for at least 300 minutes): **{len(usable)}**\n")
    report("| date | usable | spot minutes | missing | expiries | index futures | members | NSE cash | BSE cash "
           "| stock futures | stock options | MB |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    report("\n## Symbol names seen\n" + "\n".join(f"- {k}: `{v}`" for k, v in sorted(samples.items())))
    report("\n## Each day's option files" + "".join(detail))
    report(f"\nRun time: {time.time() - began:.0f} seconds")
