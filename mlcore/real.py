"""Is a good SENSEX score about the market, or only the future's own last price jumping back and forth?
The same voters, taught the same way (only with earlier days), are scored on the future and on the index itself."""
import importlib
import os

os.environ["INDEX"] = "SENSEX"
from . import config                                                       # noqa: E402
importlib.reload(config)

import numpy as np                                                         # noqa: E402
from threadpoolctl import threadpool_limits                                # noqa: E402

from . import data, features, search as s                                  # noqa: E402
from .data import P, T                                                     # noqa: E402


def prices(date, kind):
    doc = data.parse(data.get(f"days/{date}/{config.ROOT}/{kind}.json.gz"))
    keys = sorted((k for k in doc if kind == "spot" or k[1][-10:] >= date), key=lambda k: k[1][-10:])
    return features.price_readings(next(iter(doc[keys[0]].values()))[P])


def minute(six):
    """One price a minute: the last reading of the minute."""
    return six[:, 5]


def run(report):
    threadpool_limits(1)
    report(f"# {config.ROOT}: the future against the index\n")
    built, names, X, cfg = s.load(report)
    n = len(built)
    dates = [d["date"] for d in built]
    moves = [d["move"] for d in built]                                     # the future, as the search used
    six = {k: [prices(d, "futures" if k == "future" else "spot") for d in dates] for k in ("future", "index")}
    index = [s.outcomes(a) for a in six["index"]]
    hold = [k for k in range(n) if dates[k] >= s.HOLD_FROM]
    dev = [k for k in range(n) if s.FIRST_DEV <= k and dates[k] < s.HOLD_FROM]

    report("\n## One-minute price changes, held-back days\n| price | next change against the one before (0 = no link) | "
           "typical size | minutes with no change |\n|---|---|---|---|")
    for name in ("future", "index"):
        a, b, size, still, all_ = [], [], [], 0, 0
        for k in hold:
            d = np.diff(minute(six[name][k]))
            use = np.isfinite(d[1:]) & np.isfinite(d[:-1])
            a.append(d[:-1][use])
            b.append(d[1:][use])
            size.append(np.abs(d[np.isfinite(d)]))
            still += int((d[np.isfinite(d)] == 0).sum())
            all_ += int(np.isfinite(d).sum())
        a, b, size = np.concatenate(a), np.concatenate(b), np.concatenate(size)
        report(f"| {name} | {np.corrcoef(a, b)[0, 1]:+.2f} | {np.median(size):.1f} points | {100 * still / all_:.0f}% |")

    def by_day(p, h, days):
        out = np.full((n, T), np.nan)
        out[days] = p[:, :, h]
        return out

    def rows(label, p, h):
        for name, m in (("future", moves), ("index", index)):
            report(f"| {label} | {name} | {s.HORIZONS[h]}m | {s.cell(s.score(p, m, hold, h))} |")

    report("\n## Simple rules, held-back days\n| rule | scored on | ahead | right |\n|---|---|---|---|")
    for label, value in (("against the future's last minute", lambda k: -np.r_[np.nan, np.diff(minute(six["future"][k]))]),
                         ("against the premium's last 5 minutes", lambda k: -_change(
                             minute(six["future"][k]) - minute(six["index"][k]), 5))):
        said = np.full((n, T), np.nan)
        for k in hold:
            v = value(k)
            said[k] = np.where(v > 0, 1.0, np.where(v < 0, 0.0, np.nan))
        for h in (0, 1):
            rows(label, said, h)

    # the search again, exactly as before
    X_ = X
    s.G.update(X=X_, moves=moves, dev=dev, ic=s.agreement(X_, moves),
               sets={k: np.array([i for i, x in enumerate(names) if s.in_set(x, k)]) for k in s.SETS + ["price"]})
    s.G["spaces"] = {(k, w, d): s.make_space(k, w, d) for k in s.SETS + ["price"] for w in (0, 8) for d in dev}
    todo = s.configs(900)
    found = s.search(todo, s.SEARCH_MINUTES)
    chosen = s.choose(found, todo)
    by_id = {c["id"]: c for c in todo}
    report(f"\n## The voters, taught the same way, held-back days\nLearners tried: {len(found)}.\n\n"
           "| rule | scored on | ahead | right |\n|---|---|---|---|")
    for h in (0, 1):
        said = [s.speak(by_id[i], hold, [h])[:, :, h] for i in chosen[h]]
        p = np.nanmean(np.stack(said).astype(np.float64), axis=0)
        full = np.full((n, T), np.nan)
        full[hold] = p
        rows("the vote", full, h)


def _change(a, back):
    out = np.full(T, np.nan)
    out[back:] = a[back:] - a[:-back]
    return out
