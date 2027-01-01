"""Reading the recorded day files. Read only: nothing here writes to the storage."""
import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FIRST, T = 9 * 60 + 15, 390          # minutes 09:15 .. 15:44 (index F&O close: 15:45)
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
FIELDS = "pvobs"                     # price, volume, open interest, buy quantity, sell quantity
P, V, O, B, S = range(5)
_client = None


def _s3():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config
        acc = os.environ["R2_ACCOUNT_ID"].strip()
        url = acc if acc.startswith("http") else f"https://{acc}.r2.cloudflarestorage.com"
        _client = boto3.client("s3", endpoint_url=url, region_name="auto",
                               aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
                               aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
                               config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, max_pool_connections=16))
    return _client


def _local():
    return os.environ.get("DATA_DIR", "")   # a folder with the same layout, used for testing


def listing(prefix):
    """{key: size} under a prefix."""
    if _local():
        out, base = {}, _local()
        for root, _, files in os.walk(os.path.join(base, prefix)):
            for f in files:
                path = os.path.join(root, f)
                out[os.path.relpath(path, base).replace(os.sep, "/")] = os.path.getsize(path)
        return out
    out, token = {}, None
    while True:
        args = dict(Bucket=os.environ["R2_BUCKET"].strip(), Prefix=prefix)
        if token:
            args["ContinuationToken"] = token
        page = _s3().list_objects_v2(**args)
        for o in page.get("Contents", []):
            out[o["Key"]] = o["Size"]
        if not page.get("IsTruncated"):
            return out
        token = page["NextContinuationToken"]


_ready = {}


def _download(key):
    try:
        return _s3().get_object(Bucket=os.environ["R2_BUCKET"].strip(), Key=key)["Body"].read()
    except _s3().exceptions.NoSuchKey:
        return None


def prefetch(keys):
    """Download several files side by side; get() then takes them from here."""
    _ready.clear()
    if _local():
        return
    _s3()
    with ThreadPoolExecutor(8) as pool:
        _ready.update(zip(keys, pool.map(_download, keys)))


def raw(key):
    """A file's bytes, or None."""
    if _local():
        path = os.path.join(_local(), key)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return f.read()
    return _download(key)


def get(key):
    """A JSON file, unzipped. None if it is not there."""
    if _local():
        path = os.path.join(_local(), key)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            raw = f.read()
    else:
        raw = _ready.pop(key) if key in _ready else _download(key)
        if raw is None:
            return None
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def days():
    """{date: {file name: size}}"""
    out = {}
    for key, size in listing("days/").items():
        m = re.match(r"days/(\d{4}-\d{2}-\d{2})/(.+)$", key)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = size
    return dict(sorted(out.items()))


def parse(doc):
    """{(exchange, expiry): {symbol: array[5 fields, T minutes, 6 readings]}}, NaN where nothing was recorded."""
    out = {}
    for bucket in (doc or {}).get("buckets", []):
        d = out.setdefault((bucket.get("exchange"), bucket.get("expiry") or ""), {})
        for t, syms in bucket["minutes"].items():
            i = int(t[:2]) * 60 + int(t[3:5]) - FIRST
            if not 0 <= i < T:
                continue
            for sym, data in syms.items():
                a = d.get(sym)
                if a is None:
                    a = d[sym] = np.full((5, T, 6), np.nan, dtype=np.float32)
                for f, name in enumerate(FIELDS):
                    v = data.get(name)
                    if isinstance(v, list):
                        a[f, i, :min(6, len(v))] = np.array(v[:6], dtype=np.float32)
                    elif v is not None:
                        a[f, i, 5] = v
    return out


def strike_of(sym, root, expiry):
    """(strike, 'CE'|'PE') from an option symbol, or (None, None)."""
    side, body = sym[-2:], sym[:-2]
    if side not in ("CE", "PE"):
        return None, None
    y, mo, d = expiry[2:4], int(expiry[5:7]), expiry[8:10]
    for head in (root + d + MONTHS[mo - 1] + y, root + y + MONTHS[mo - 1],
                 root + y + (str(mo) if mo < 10 else "OND"[mo - 10]) + d):
        if body.startswith(head):
            try:
                return float(body[len(head):]), side
            except ValueError:
                pass
    tail = re.search(r"[\d.]+$", body)
    return (float(tail.group()), side) if tail else (None, None)


def minutes_with(a, field):
    """[T] of one instrument: is there a value above zero in this minute?"""
    return (np.nan_to_num(a[field]) > 0).any(axis=1)
