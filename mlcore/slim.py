"""Leaves out of the packed model what no voter reads. The answers stay exactly the same."""
import base64

import numpy as np


def slim(m):
    voters = [v for row in m["voters"] for v in row]
    for i, space in enumerate(m["spaces"]):
        pca = space["pca"]
        if not pca:
            continue
        near = max([v["dims"] for v in voters if v["space"] == i and v["kind"] == "near"], default=0)
        net = max([v["nets"][0][0]["rows"] for v in voters if v["space"] == i and v["kind"] == "net"], default=0)
        if not max(near, net):
            space["pca"] = None
            continue
        width = pca.get("width", len(pca["comps"]))
        pca["comps"] = pca["comps"][:max(near, net)]
        bank = np.frombuffer(base64.b64decode(pca["bank"]["v"]), dtype=np.int8)
        if near:
            bank = bank.reshape(-1, width)[:, :near]
        else:
            bank, pca["moves"] = bank[:0], [""] * len(pca["moves"])
        pca["width"] = near
        pca["bank"]["v"] = base64.b64encode(np.ascontiguousarray(bank).tobytes()).decode()
    return m
