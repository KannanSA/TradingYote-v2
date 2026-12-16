"""After observing prior results, reduce allocations based on slow trend and the losses of an unscaled comparison account."""

import numpy as np
from itertools import product
from arena import LAST, index, replay
from trend import Trend, state
from regime import bases
from committee import frozen
from scan import scan


def alternatives(t):
    Trend(t)
    data = bases(t)
    for k in ["mean15", "mean20", "core15", "core20", "trend", "mixture", "committee"]:
        yield k, data[k]
    for name in ["trend", "mixture", "committee"]:
        sel, weights = frozen(name)
        rank = sorted(
            sel["frozen"],
            key=lambda d: d["stress_multiple"] - 0.8 * d["dd"],
            reverse=True,
        )
        for r in [0, 3]:
            yield name + str(r), weights[rank[r]["id"]]
        yield name + "Top", np.mean([weights[d["id"]] for d in rank[:6]], axis=0)


def reference(t, w):
    start = index("2019-01-01")
    eq = replay(t, w, start, LAST)[0]
    v = np.ones((LAST, 1))
    v[start + 1 :, 0] = eq[:-1] / 641.25
    return v


def candidates(t):
    m = Trend(t)
    valid = t.valid.all(1, keepdims=True)
    ma = {n: (m.lp - m.ma(n)).mean(1, keepdims=True) for n in [60, 120, 180, 240]}
    mac = {n: m.mom(n).mean(1, keepdims=True) for n in [60, 120, 180, 240]}
    modes = {"always": np.ones_like(valid)}
    for n in [60, 120, 180, 240]:
        modes["weak" + str(n)] = state(ma[n] < 0, ma[n] > 0.07)
        modes["bear" + str(n)] = state(mac[n] < -0.10, mac[n] > 0.1)
        modes["soft" + str(n)] = state(ma[n] < 0.15, ma[n] > 0.20)
    for name, w in alternatives(t):
        ref = reference(t, w)
        dd = 1 - ref / np.maximum.accumulate(ref, axis=0)
        for limit, level in product([0.08, 0.12, 0.16, 0.20], [0.0, 0.35, 0.6]):
            protect = state(dd > limit, dd < limit * 0.55)
            for mode, risk in modes.items():
                for scale in [1.0, 0.9]:
                    value = w * np.where(protect & risk, level, scale)
                    yield (
                        dict(
                            base=name, brake=limit, level=level, mode=mode, scale=scale
                        ),
                        value,
                    )


if __name__ == "__main__":
    scan("brake", candidates)
