"""How full the storage is. Read only."""
import re

from . import data


def run(report):
    sizes = data.listing("")
    days = {}
    for key, n in sizes.items():
        m = re.match(r"days/(\d{4}-\d{2}-\d{2})/", key)
        if m:
            days.setdefault(m.group(1), [0, 0])
            days[m.group(1)][0] += n
            days[m.group(1)][1] += 1
    total = sum(sizes.values())
    report(f"# Storage\n\nAll files: {len(sizes)}, {total / 1e9:.3f} GB. Days: {len(days)}.")
    for d, (n, c) in sorted(days.items())[-8:]:
        report(f"- {d}: {n / 1e6:.1f} MB in {c} files")
    other = total - sum(n for n, _ in days.values())
    report(f"Not inside days/: {other / 1e6:.1f} MB")
