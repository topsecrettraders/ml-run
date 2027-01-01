"""What is recorded for BANKNIFTY and SENSEX, day by day. Read only."""
from . import data
from .data import P

ROOTS = ["NIFTY", "BANKNIFTY", "SENSEX"]


def run(report):
    days = data.days()
    report(f"# What is recorded\n\n{len(days)} days, {min(days)} to {max(days)}.")
    report("\n| day | constituent lists | " + " | ".join(f"{r}: spot min, fut, options (first)" for r in ROOTS) + " | stock files |")
    report("|---|---|---|---|---|---|")
    lists = {}
    for date, files in days.items():
        cons = data.get(f"days/{date}/constituents.json") or {}
        lists[date] = cons
        cells = []
        for root in ROOTS:
            if f"{root}/spot.json.gz" not in files:
                cells.append("no spot")
                continue
            spot = data.parse(data.get(f"days/{date}/{root}/spot.json.gz"))
            a = next((x for s in spot.values() for x in s.values()), None)
            mins = int(data.minutes_with(a, P).sum()) if a is not None else 0
            opts = sorted(n[len(root) + 8:-8] for n in files if n.startswith(f"{root}/option-") and n[len(root) + 8:-8] >= date)
            cells.append(f"{mins}, {'yes' if f'{root}/futures.json.gz' in files else 'no'}, {len(opts)} ({', '.join(o[5:] for o in opts[:3])})")
        stocks = sum(n.startswith("stocks/") for n in files)
        keys = ", ".join(f"{k} {len(v)}" for k, v in cons.items() if isinstance(v, list))
        report(f"| {date} | {keys or 'none'} | " + " | ".join(cells) + f" | {stocks} |")

    date = sorted(days)[-2] if len(days) > 1 else max(days)
    report(f"\n## Closer look at {date}")
    for root in ROOTS:
        for name in [f"{root}/spot.json.gz", f"{root}/futures.json.gz"]:
            if name in days[date]:
                d = data.parse(data.get(f"days/{date}/{name}"))
                report(f"- {name}: " + "; ".join(f"{k} -> {list(v)[:2]}" for k, v in d.items()))
        opts = sorted(n for n in days[date] if n.startswith(f"{root}/option-") and n[len(root) + 8:-8] >= date)[:2]
        for name in opts:
            d = data.parse(data.get(f"days/{date}/{name}"))
            syms = sorted({s for v in d.values() for s in v})
            report(f"- {name}: {len(syms)} symbols, {days[date][name] / 1e6:.2f} MB, e.g. {syms[:2] + syms[-2:]}; buckets {list(d)}")
    have = {n[7:-8] for n in days[date] if n.startswith("stocks/")}
    for key, rows in lists[date].items():
        if not isinstance(rows, list):
            continue
        symbols = [r.get("symbol") for r in rows]
        report(f"\n### {key}: {len(symbols)} stocks, with a file: {sum(s in have for s in symbols)}")
        report(", ".join(f"{r.get('symbol')} {float(r.get('weight_pct') or 0):.1f}" for r in sorted(rows, key=lambda r: -float(r.get("weight_pct") or 0))))
        for s in symbols[:3] + symbols[-2:]:
            if s in have:
                d = data.parse(data.get(f"days/{date}/stocks/{s}.json.gz"))
                report(f"- {s}: " + "; ".join(f"{k[0]} {k[1]}: {len(v)}" for k, v in d.items()))
