"""How heavy is packing the last 10 minutes of a full day? Read only: nothing is sent to the storage."""
import gzip
import json
import os
import time

from . import data


def run(report):
    date = sorted(data.days())[-2]                       # the newest finished day
    names = [k for k in data.listing(f"days/{date}/") if k.endswith(".json.gz")]
    data.prefetch(names)
    docs = {k: json.loads(gzip.decompress(data._ready.pop(k))) for k in names}
    report(f"# Bench {date}, {os.cpu_count()} cores\n\nFiles: {len(docs)}")

    def take(count):
        out = {}
        for name, doc in docs.items():
            buckets = []
            for b in doc["buckets"]:
                keys = sorted(b["minutes"])[-count:]
                buckets.append({"exchange": b["exchange"], "expiry": b["expiry"], "minutes": {t: b["minutes"][t] for t in keys}})
            out[name] = {"date": date, "root": doc["root"], "buckets": buckets}
        return out

    for label, count in (("1 minute", 1), ("10 minutes", 10), ("whole day", 375)):
        part = take(count)
        runs = []
        for _ in range(3):
            began = time.perf_counter()
            text = json.dumps(part, separators=(",", ":")).encode()
            small = gzip.compress(text, 5)
            runs.append(time.perf_counter() - began)
        report(f"- {label}: {len(text) / 1e6:.1f} MB, {len(small) / 1e6:.2f} MB packed, {min(runs):.2f} s to pack")
