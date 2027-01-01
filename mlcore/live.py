"""Is today's recording up to date, and how heavy is it to read the way the site reads it? Read only."""
import datetime as dt
import json
import os
import subprocess

from . import data, features
from .config import TOP_STOCKS
from .search import extra


def run(report):
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = dt.datetime.now(ist)
    date = os.environ.get("DAY") or now.strftime("%Y-%m-%d")
    report(f"# Live check {date}\n\nRun at {now:%H:%M:%S} India time.")
    index = data.get(f"days/{date}/index.json")
    if not index:
        report("There is no index.json for this day: nothing was recorded.")
        return
    report(f"index.json: last_minute={index.get('last_minute')!r}, complete={index.get('complete')!r}, "
           f"missing minutes={len(index.get('missing_minutes') or [])}, keys={sorted(index)}")

    s3, bucket = data._s3(), os.environ["R2_BUCKET"].strip()
    seen, token = {}, None
    while True:
        args = dict(Bucket=bucket, Prefix=f"days/{date}/")
        if token:
            args["ContinuationToken"] = token
        page = s3.list_objects_v2(**args)
        for o in page.get("Contents", []):
            seen[o["Key"][len(f"days/{date}/"):]] = (o["Size"], o["LastModified"].astimezone(ist))
        if not page.get("IsTruncated"):
            break
        token = page["NextContinuationToken"]

    cons = (data.get(f"days/{date}/constituents.json") or {}).get("NIFTY50") or []
    weights = {r["symbol"]: float(r.get("weight_pct") or 0) for r in cons}
    members = sorted(weights)
    options = sorted(n for n in seen if n.startswith("NIFTY/option-") and n[13:-8] >= date)[:2]
    queue = ["NIFTY/spot.json.gz", "NIFTY/futures.json.gz", *options, *[f"stocks/{s}.json.gz" for s in members]]
    report(f"\nFiles the site reads: {len(queue)}; there: {sum(n in seen for n in queue)}; members: {len(members)}.")
    report("\n## Files (size, last written)")
    for name in ["index.json", *queue[:4], *queue[4:8]]:
        if name in seen:
            report(f"- {name}: {seen[name][0] / 1e6:.2f} MB, {seen[name][1]:%H:%M:%S}")
        else:
            report(f"- {name}: not there")
    stocks = [seen[n] for n in queue[4:] if n in seen]
    if stocks:
        report(f"- all stock files: {sum(s for s, _ in stocks) / 1e6:.1f} MB, oldest write {min(w for _, w in stocks):%H:%M:%S}, "
               f"newest {max(w for _, w in stocks):%H:%M:%S}")

    folder = "work/live"
    for name in [*queue, "constituents.json"]:
        blob = data.raw(f"days/{date}/{name}")
        if blob is not None:
            os.makedirs(os.path.dirname(f"{folder}/{name}"), exist_ok=True)
            with open(f"{folder}/{name}", "wb") as f:
                f.write(blob)
    with open(f"{folder}/queue.json", "w") as f:
        json.dump(queue, f)
    kept = extra()
    cfg = {"sums": {k: [a, b] for k, (a, b) in features.F.SUMS.items()}, "members": members,
           "top": sorted(weights, key=lambda s: -weights[s])[:TOP_STOCKS], "weights": weights,
           "agg": kept["agg"], "bars": kept["bars"]}
    with open("work/cfg.json", "w") as f:
        json.dump(cfg, f)
    last = index.get("last_minute") or ""
    rows = min(int(last[:2]) * 60 + int(last[3:5]) - (9 * 60 + 15) + 1, 375) if len(last) >= 5 else 0
    report(f"\nMinutes the site would work out: {rows}")
    done = subprocess.run(["node", "--expose-gc", "live/check.mjs", folder, date, "work/cfg.json", str(max(rows, 31))],
                          capture_output=True, text=True, timeout=600)
    report("\n## Reading it\n```\n" + done.stdout[-6000:] + (done.stderr[-2000:] if done.returncode else "") + "\n```")
    if os.path.exists(f"{folder}/readings.bin"):
        from nacl.public import PublicKey, SealedBox
        with open("reports.pub") as f:
            lock = SealedBox(PublicKey(bytes.fromhex(f.read().strip())))
        with open(f"{folder}/names.json", "rb") as a, open(f"{folder}/readings.bin", "rb") as b:
            head, body = a.read(), b.read()
        with open("reports/readings.locked", "wb") as f:
            f.write(lock.encrypt(len(head).to_bytes(4, "big") + head + body))
