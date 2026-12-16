"""Use idle cash in relatively quiet or rising markets while preserving the loss brake."""

from brake import alternatives, reference
from trend import Trend, state
from scan import scan
import numpy as np


def anchors(t):
    m = Trend(t)
    gates = []
    for tag, n in [("weak", 180), ("bear", 120), ("soft", 60), ("soft", 180)]:
        v = m.mom(n) if tag == "bear" else m.lp - m.ma(n)
        mkt = v.mean(1, keepdims=True)
        bottom, top = {"weak": (0, 0.07), "soft": (0.15, 0.2), "bear": (-0.1, 0.1)}[tag]
        gates.append((tag + str(n), state(mkt < bottom, mkt > top)))
    for name, w in alternatives(t):
        if name not in ("committee", "mixture", "trend", "committeeTop"):
            continue
        ref = reference(t, w)
        dd = 1 - ref / np.maximum.accumulate(ref, axis=0)
        protect = state(dd > 0.20, dd < 0.11)
        for mode, risk in gates:
            allow = ~(protect & risk)
            yield name + "-" + mode, w * allow, allow


def extra(t):
    m = Trend(t)
    lp = m.lp
    sigma = m.sigma(30).mean(1, keepdims=True)
    for n in [20, 45, 90, 150, 200]:
        dif = lp - m.ma(n)
        market = dif.mean(1, keepdims=True)
        for label, x in [
            ("cash", np.ones_like(market, dtype=bool)),
            ("broad", state(market > 0.025, market < -0.025)),
            ("fast", state(market > 0.06, market < 0.02)),
            (
                "rise",
                state(
                    m.ma(12).mean(1, keepdims=True)
                    > m.ma(n).mean(1, keepdims=True) + 0.01,
                    market < -0.035,
                ),
            ),
        ]:
            if label == "cash" and n != 20:
                continue
            for vol in [0.025, 0.033, 0.04, None]:
                if label == "cash" and vol is None:
                    continue
                support = (
                    x if vol is None else (x & state(sigma < vol, sigma > vol + 0.005))
                )
                for split in ["half", "leader", "target"]:
                    if split == "half":
                        weights = np.full_like(lp, 0.5)
                    if split == "leader":
                        weights = m.choice("momentum", 20).astype(float)
                    if split == "target":
                        weights = np.maximum(0, np.sign(dif))
                        weights /= np.maximum(1, weights.sum(1, keepdims=True))
                    yield (
                        dict(market=label, n=n, vol=vol, split=split),
                        np.nan_to_num(weights) * support,
                    )


def candidates(t):
    bases = list(anchors(t))
    for cfg, w in extra(t):
        for name, b, allow in bases:
            idle = (1 - b.sum(1, keepdims=True)).clip(0, 1)
            for amount in [0.33, 0.67, 1.0]:
                yield (
                    dict(base=name, **cfg, amount=amount),
                    b + amount * idle * w * allow,
                )


if __name__ == "__main__":
    scan("participation", candidates)
