"""Develop a committee from pre-2025 winners. Equal votes within each nominated team."""

from arena import OUT, screen, sha
import numpy as np
import json
from itertools import combinations

TRACKS = ["trend", "learning", "rotation", "rebound", "protection", "mixture"]


def frozen(name, source=OUT):
    folder = source / name
    d = json.loads((folder / "selection.json").read_text())
    assert d["sha256"] == sha(folder / "weights.npz")
    return d, dict(np.load(folder / "weights.npz"))


def candidates(t, source=OUT):
    pool = {}
    for track in TRACKS:
        sel, weights = frozen(track, source)
        rows = sel["frozen"]

        def classify(r):
            return (
                np.log(min(r["multiple"], r["stress_multiple"]))
                + 0.20 * min(r["stress_wins"], r["wins"])
                + 1.5 * min(r["stress_rolling"], r["rolling"])
                - 3 * max(r["dd"], r["stress_dd"])
            )

        for label, key in [
            ("best", lambda x: x["rank"]),
            ("steady", classify),
            ("growth", lambda x: min(x["multiple"], x["stress_multiple"])),
            (
                "rolling",
                lambda x: (
                    min(x["rolling"], x["stress_rolling"])
                    + 0.05 * x["wins"]
                    - 0.25 * x["dd"]
                ),
            ),
        ]:
            table = sorted(rows, key=key, reverse=True)
            pool[track + "_" + label] = np.mean(
                [weights[r["id"]] for r in table[:5]], axis=0
            )
        pool[track + "_single"] = weights[sel["primary"]["id"]]
    for a, b in combinations(pool, 2):
        if a.split("_")[0] == b.split("_")[0]:
            continue
        for left in [0.25, 0.5, 0.75]:
            combined = left * pool[a] + (1 - left) * pool[b]
            for q in [0, 4, 10]:
                if q:
                    w = np.round(combined * q) / q
                    w /= np.maximum(1, w.sum(1, keepdims=True))
                else:
                    w = combined
                yield dict(first=a, second=b, first_share=left, quantize=q), w


if __name__ == "__main__":
    screen("committee", candidates)
