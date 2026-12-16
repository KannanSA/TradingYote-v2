"""Research families. Nothing in this module sends orders."""

import numpy as np
from context import OUT, DEV, HOLD, END, F, read, digest
from itertools import product
from functools import lru_cache

KINDS = ("ridge", "forest", "neural", "ensemble")
# Maximum holding hours, cooldown hours, hard stop, target, trailing stop, signal exit.
RISK = {
    "day": (32, 12, 0.038, 0.075, 0, False),
    "move": (96, 24, 0.055, 0.135, 0, True),
    "week": (168, 24, 0.07, 0.18, 0, False),
    "follow": (336, 36, 0.085, 0.26, 0.115, False),
    "trend": (672, 48, 0.10, 0.35, 0.16, True),
    "hold": (672, 48, 0.09, 0.29, 0, False),
}
GATES = (
    "open",
    "up",
    "rise",
    "recover",
    "pressure",
    "rush",
    "leader",
    "oversold",
    "break",
    "quiet",
)


def risk(key):
    if key == "take3":
        return dict(
            freq=F * 60,
            hold=72 * 60,
            cool=12 * 60,
            stop=0.05,
            take=0.12,
            trail=0.0,
            signal_exit=False,
        )
    h, c, s, t, r, e = RISK[key]
    return dict(
        freq=F * 60, hold=h * 60, cool=c * 60, stop=s, take=t, trail=r, signal_exit=e
    )


def configurations():
    for family, h, gate, level, exit_rule in product(
        KINDS, ["8", "24", "72", "168", "short", "long"], GATES, [0.45, 1.0, 1.65], RISK
    ):
        if h == "8" and exit_rule == "hold":
            continue
        yield dict(family=family, h=h, gate=gate, level=level, risk=exit_rule)
    for model, h, gate, level, exit_rule in product(
        KINDS,
        ["24", "72", "168", "336", "short", "long"],
        GATES + ("bounce", "turn", "calm", "retest"),
        [0.4, 0.95, 1.5],
        ["day", "week", "follow", "hold", "take3"],
    ):
        yield dict(
            family="payoff-" + model, h=h, gate=gate, level=level, risk=exit_rule
        )
    for family in (
        "dip",
        "strength",
        "pressure",
        "acceleration",
        "rotation",
        "squeeze",
    ):
        for h, gate, level, exit_rule in product(
            ["12", "24", "72", "168", "336"],
            ["open", "up", "rise", "recover", "leader"],
            [0.6, 1.25, 1.9],
            ["day", "week", "follow", "hold"],
        ):
            if (family == "rotation" and gate == "leader") or (
                family == "strength" and gate == "recover"
            ):
                continue
            yield dict(family=family, h=h, gate=gate, level=level, risk=exit_rule)


class Inputs:
    def __init__(self, start, end):
        assert DEV <= start < end <= END
        self.start = start
        self.end = end
        i = slice(start // (60 * F), end // (60 * F))
        with np.load(OUT / "panel.npz") as f:
            data = f["X"][i]
            self.valid = f["valid"][i]
        self.x = x = dict(zip(read("features.json")["names"], np.moveaxis(data, 2, 0)))
        self.models = {}
        for prefix in ["", "payoff-"]:
            pred = []
            for stage in ["early", "late"] if end > HOLD else ["early"]:
                for fold in read(prefix + "training-" + stage + ".json"):
                    path = OUT / (prefix + "models") / (fold["fold"] + ".npy")
                    assert digest(path) == fold["predictions_sha256"]
                    pred.append(np.load(path))
            scores = np.concatenate(pred)[
                (start - DEV) // (60 * F) : (end - DEV) // (60 * F)
            ]
            assert np.array_equal(np.isfinite(scores).all(axis=(2, 3)), self.valid)
            self.models[prefix] = scores
        self.gates = {
            "open": self.valid,
            "bounce": (x["draw168"] < -0.65) & (x["move4"] > 0.45),
            "turn": (x["gap720"] < 0) & (x["move72"] > 0.7) & (x["flow24"] > 0),
            "calm": (x["vol72"] < 0) & (x["flow24"] > 0.12),
            "retest": (x["gap720"] > 0) & (x["move24"] < -0.5),
            "up": (x["gap720"] > 0) & (x["gap1440"] > 0),
            "rise": (x["move168"] > 0.35) & (x["gap168"] > 0),
            "recover": (x["move168"] < -0.55) & (x["move12"] > 0),
            "pressure": (x["flow24"] > 0.22) & (x["flow72"] > 0),
            "rush": (x["activity12"] > 0.38) & (x["move12"] > 0.45),
            "leader": (x["rel168"] > 0.25) & (x["move168"] > 0),
            "oversold": (x["move24"] < -0.9) & (x["move4"] > -0.6),
            "break": (x["location168"] > 0.82) & (x["flow12"] > 0),
            "quiet": (x["vol24"] < -0.2) & (x["move720"] > 0),
        }

    @lru_cache(maxsize=100)
    def score(self, family, h):
        if family.removeprefix("payoff-") in KINDS:
            prefix = "payoff-" if family.startswith("payoff-") else ""
            horizons = [24, 72, 168, 336] if prefix else [8, 24, 72, 168]
            k = self.models[prefix][:, :, KINDS.index(family.removeprefix("payoff-"))]
            if h == "short":
                return k[:, :, :2].mean(axis=2)
            if h == "long":
                return k[:, :, 2:].mean(axis=2)
            return k[:, :, horizons.index(int(h))]
        x = self.x
        move = x["move" + h]
        if family == "dip":
            return -move
        if family == "strength":
            return move
        if family == "pressure":
            return 2 * x["flow" + h] + 0.5 * move
        if family == "acceleration":
            return x["move12"] - 0.65 * move
        if family == "rotation":
            return x["rel" + h] + 0.4 * move
        if family == "squeeze":
            return move - 0.8 * x["vol" + h] + 0.4 * x["activity12"]
        raise ValueError(family)

    def signals(self, c):
        raw = self.score(c["family"], c["h"])
        fire = self.valid & self.gates[c["gate"]] & (raw > c["level"])
        off = (raw < -0.35) & risk(c["risk"])["signal_exit"]
        return np.ascontiguousarray(
            np.where(fire, raw + 1, np.where(off, -1.0, 0.0)), dtype="f4"
        )
