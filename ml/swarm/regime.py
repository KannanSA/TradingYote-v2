"""Exploratory response to long market declines. This grid follows the first evaluation."""

from committee import frozen
from trend import Trend, state, setup
import numpy as np


def bases(t):
    m = Trend(t)
    families = [
        ("ratchet", 30),
        ("donchian", 24),
        ("range_stop", 30),
        ("short_exit", 36),
    ]
    data = {}
    for name in ["trend", "mixture", "committee"]:
        d, w = frozen(name)
        data[name] = w[d["primary"]["id"]]
        other = max(d["frozen"], key=lambda x: x["rank"] + 0.7 * x["rolling"])
        data[name + "_rank"] = w[other["id"]]
    for period in [10, 15, 20, 25, 30, 45]:
        raw = [m.allocation(setup(m, k, p), "momentum", period) for k, p in families]
        data["mean" + str(period)] = sum(raw) * 0.25
        data["core" + str(period)] = (raw[0] + raw[1] + raw[3]) / 3
    return data


def gates(t):
    m = Trend(t)
    for days in [40, 60, 90, 120, 150, 180, 210, 240, 300, 365]:
        v = m.lp - m.ma(days)
        pair = v.mean(1, keepdims=True)
        m.lp.mean(1, keepdims=True)
        high = m.level(days, True)
        for k, raw in [
            ("market", pair),
            ("asset", v),
            ("blend", (pair + v) / 2),
            ("slope", m.ma(days // 4) - m.ma(days)),
            ("peak", m.lp - high + 0.22),
        ]:
            yield k, days, state(raw > 0, raw < -0.035).astype("f8")


def candidates(t):
    raw = bases(t)
    for gate, days, above in gates(t):
        for name, weights in raw.items():
            for floor in [0, 0.25, 0.5]:
                for cap in [0.85, 1.0]:
                    w = weights * np.where(above > 0, cap, floor)
                    yield dict(base=name, gate=gate, days=days, floor=floor, cap=cap), w


if __name__ == "__main__":
    from arena import screen

    screen("regime", candidates)
