"""Combine learned and trend-following exposures. Use the previously frozen 9-forest signal too."""

import numpy as np
from pathlib import Path
import json, os
from arena import ROOT, OUT, DEV, index, screen
from trend import Trend, setup, state


def prior_forests(t):
    spot = Path(os.environ.get("YOTE_SPOT", ROOT / "work/spot"))
    pred = []
    for stage in ["early", "late"]:
        rows = json.loads((spot / f"training-{stage}.json").read_text())
        for row in rows:
            pred.append(
                np.load(spot / "models" / (row["fold"] + ".npy"))[:, :, 1, 2:].mean(2)
            )
    more = np.load(spot / "retrained.npy")
    values = np.full_like(t.close, np.nan)
    values[DEV:] = np.median(np.concatenate([np.concatenate(pred)[None], more]), axis=0)
    values[index("2018-07-01") : DEV] = np.load(spot / "earlier.npy")
    return values


def systems(t):
    Trend(t)
    s = prior_forests(t)
    p = np.load(OUT / "learning/scores.npy")
    learned = {
        "old": s,
        "return": p[:, :, :4].mean(2),
        "risk": p[:, :, 4:].mean(2),
        "weekly": p[:, :, 1:3].mean(2),
    }
    learned["combined"] = 0.5 * s + 0.5 * learned["weekly"]
    # Reverse on score decay, with a neutral band to avoid fee-heavy oscillation.
    result = {}
    for name, x in learned.items():
        for entry, leave in [(0.8, -0.05), (1.25, -0.2), (0.5, -0.6)]:
            active = state(x > entry, x < leave)
            leader = (x >= x[:, ::-1]) & active
            leader[:, 1] &= ~leader[:, 0]
            w = np.where(active.all(1, keepdims=True), leader, active).astype(float)
            result[(name, entry, leave)] = w
    return result


def candidates(t):
    m = Trend(t)
    ml = systems(t)
    bases = {}
    families = [
        ("ratchet", 30),
        ("donchian", 24),
        ("range_stop", 30),
        ("short_exit", 36),
    ]
    for mode, n in [("momentum", 20), ("relative", 21), ("momentum", 10), ("dual", 0)]:
        signals = [m.allocation(setup(m, k, p), mode, n) for k, p in families]
        bases[(mode, n, "quartet")] = sum(signals) * 0.25
        bases[(mode, n, "pair")] = (signals[0] + signals[2]) * 0.5
        bases[(mode, n, "channel")] = (signals[1] + signals[3]) * 0.5
    for (mode, n, style), a in bases.items():
        for (name, on, off), b in ml.items():
            for vol_days, vol in [(30, 0.045), (14, 0.035), (0, 0)]:
                factor = m.size(vol_days, vol)
                for weight in [0.15, 0.3, 0.5]:
                    w = ((1 - weight) * a + weight * b) * factor
                    yield (
                        dict(
                            allocation=mode,
                            n=n,
                            style=style,
                            learner=name,
                            entry=on,
                            exit=off,
                            vol_days=vol_days,
                            vol=vol,
                            learned_share=weight,
                        ),
                        w,
                    )


if __name__ == "__main__":
    screen("mixture", candidates)
