"""Reconstruct the selected strategy without performing another search."""

import json
import numpy as np
from arena import HERE, OUT, Tape
from rotation import Rebound
from trend import Trend, state, setup
from mixture import systems
from brake import reference

CONFIG = json.loads((HERE / "candidate.json").read_text())
ID = CONFIG["id"]


def core(t, forecasts=None):
    r = Rebound(t)
    a = np.mean([r.targets(v["spec"]) for v in CONFIG["components"]["rebound"]], axis=0)
    m = Trend(t)
    sys = systems(t) if forecasts is None else forecasts
    blends = []
    for v in CONFIG["components"]["mixture"]:
        k = v["spec"]
        assert k["style"] == "channel" and k["vol"] == 0
        signals = [
            m.allocation(setup(m, family, window), k["allocation"], k["n"])
            for family, window in [("donchian", 24), ("short_exit", 36)]
        ]
        w = k["learned_share"]
        blends.append(
            (1 - w) * np.mean(signals, axis=0)
            + w * sys[k["learner"], k["entry"], k["exit"]]
        )
    combined = 0.75 * a + 0.25 * np.mean(blends, axis=0)
    weights = np.round(4 * combined) / 4
    return weights / np.maximum(1, weights.sum(1, keepdims=True))


def allocate(
    t,
    base,
    window=90,
    lookback=180,
    brake=0.20,
    vol=0.025,
    trigger=0.06,
    fraction=1.0,
    ceiling=1.0,
):
    m = Trend(t)
    eq = reference(t, base)
    current = 1 - eq / np.maximum.accumulate(eq, axis=0)
    defend = state(current > brake, current < 0.55 * brake)
    slow = (m.lp - m.ma(lookback)).mean(1, keepdims=True)
    falling = state(slow < 0, slow > 0.07)
    x = m.lp - m.ma(window)
    market = x.mean(1, keepdims=True)
    sigma = m.sigma(30).mean(1, keepdims=True)
    rising = state(market > trigger, market < 0.02)
    quiet = state(sigma < vol, sigma > vol + 0.005)
    extra = (x > 0).astype(float)
    extra /= np.maximum(1, extra.sum(1, keepdims=True))
    cash = np.maximum(0, 1 - base.sum(1, keepdims=True))
    target = (base + fraction * extra * cash * rising * quiet) * ~(defend & falling)
    return target * ceiling


def selected(t):
    base = core(t)
    got = allocate(t, base)
    with np.load(OUT / "participation/retained.npz") as f:
        np.testing.assert_array_equal(got, f[ID])
    return got


if __name__ == "__main__":
    t = Tape()
    w = selected(t)
    np.save(OUT / "targets.npy", w)
    print(ID, w.shape, np.max(w.sum(1)))
