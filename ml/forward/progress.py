"""Descriptive paper metrics, excluded from trading decisions and formal reviews."""

import datetime as dt
import itertools
import math

from .book import COSTS, END
from .vol_target import public


def completed(path, mode):
    # Row 1 settles the partial launch day. The first subsequent month end
    # supplies the basis for the first fully observed calendar month.
    tail = len(path) - 1
    ends = [i for i in range(1, tail + 1) if (END + dt.timedelta(days=i)).day == 1]
    returns = []
    for i, j in itertools.pairwise(ends):
        a, b = path[i][mode], path[j][mode]
        if b[1] > a[1]:
            returns.append((math.log(b[0] / a[0]), math.log(b[1] / a[1])))
    ratio = None
    if returns:
        avg = [
            math.expm1(math.fsum(x) / len(returns)) for x in zip(*returns, strict=True)
        ]
        ratio = avg[0] / avg[1]
    i = wins = blocks = 0
    while True:
        j = i + (91, 91, 91, 92)[blocks % 4]
        if j + 1 > tail:
            break
        a, b = path[i + 1][mode], path[j + 1][mode]
        wins += int(b[0] / a[0] > b[1] / a[1])
        blocks += 1
        i = j
    return {
        "up_capture": ratio,
        "up_months": len(returns),
        "months": max(0, len(ends) - 1),
        "wins": wins,
        "quarters": blocks,
    }


def snapshot(p):
    data = public(p)
    for name, path in p.paths.items():
        for j, mode in enumerate(COSTS):
            data["rows"][name][mode].update(completed(path, j))
    return data


if __name__ == "__main__":
    import numpy as np

    levels = np.ones((367, 2, 2))
    levels[1:18, :, 0] = 2
    levels[18:49, :, 0] = 2.10
    levels[18:49, :, 1] = 1.10
    pre = completed(levels[:48], 0)
    assert pre["months"] == 0 and pre["up_capture"] is None
    first = completed(levels[:49], 1)
    assert math.isclose(first["up_capture"], 0.50) and first["up_months"] == 1
    assert (
        completed(levels, 0)["quarters"] == 4 and completed(levels, 0)["months"] == 11
    )
    assert completed(levels[:366], 0)["quarters"] == 3
    print("Forward calendar, launch stub, capture and quarter counts checked.")
