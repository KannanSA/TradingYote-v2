"""All arrays are indexed by decision boundary. Last observable bar ends at that boundary."""

import numpy as np
import json
from common import WORK, DEV, HOLD, END, ASSETS, minute
from functools import lru_cache
from itertools import product


def shift(a, n):
    result = np.full_like(a, np.nan)
    result[n:] = a[:-n]
    return result


def roll(a, n):
    result = np.full_like(a, np.nan)
    sums = np.vstack([np.zeros(2), np.nancumsum(a, axis=0)])
    obs = np.vstack([np.zeros(2), np.cumsum(np.isfinite(a), axis=0)])
    counts = obs[n:] - obs[:-n]
    result[n - 1 :] = np.where(
        counts >= n * 0.98, (sums[n:] - sums[:-n]) / np.maximum(counts, 1), np.nan
    )
    return result


def extrema(a, n, largest):
    result = np.full_like(a, np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(a, n, axis=0)
    result[n - 1 :] = (np.fmax if largest else np.fmin).reduce(windows, axis=-1)
    return result


class Market:
    def __init__(self, start, end):
        assert (start, end) in ((DEV, HOLD), (HOLD, END))
        self.start, self.end = start, end
        self.cut = slice(start // 60, end // 60)
        self.candles = {}
        for i, asset in enumerate(ASSETS):
            with np.load(WORK / f"{asset}.summary.npz") as src:
                for key in src.files:
                    self.candles.setdefault(key, []).append(src[key][: end // 60])
        # Index 10:00 UTC holds the completed 09:00..09:59 hour, never the 10:00 hour.
        good = shift(np.column_stack(self.candles["ok"]).astype(float), 1) == 1
        self.ok = good[self.cut]
        for k in ("o", "c", "h", "l", "vol", "buy"):
            setattr(
                self,
                k,
                np.where(good, shift(np.column_stack(self.candles[k]), 1), np.nan),
            )
        self.price = self.c[self.cut]
        self.ret = np.log(self.c / shift(self.c, 1))
        self.hr = np.arange(start // 60, end // 60)[:, None]
        self.imbalance = (2 * self.buy - self.vol) / np.maximum(self.vol, 1e-10)

    @lru_cache(None)
    def avg(self, n):
        return roll(self.c, n)[self.cut]

    @lru_cache(None)
    def mom(self, n):
        return (self.c / shift(self.c, n) - 1)[self.cut]

    @lru_cache(None)
    def volat(self, n):
        return np.sqrt(roll(self.ret**2, n)[self.cut] * n)

    @lru_cache(None)
    def channel(self, n, high):
        return shift(extrema(self.h if high else self.l, n, high), 1)[self.cut]

    @lru_cache(None)
    def flow(self, n):
        return roll(self.imbalance, n)[self.cut]

    @lru_cache(None)
    def regime(self, key):
        if key == "all":
            return self.ok
        if key == "up":
            return self.price > self.avg(24 * 30)
        if key == "long":
            return self.price > self.avg(24 * 120)
        if key == "down":
            return self.price < self.avg(24 * 30)
        if key == "dip":
            return (self.price > self.avg(24 * 60)) & (self.mom(24) < -0.02)
        if key == "risk":
            return (self.price > self.avg(24 * 90)) & (self.volat(24) < 0.035)
        if key == "trend":
            return (self.avg(24 * 10) > self.avg(24 * 60)) & (
                self.price > self.avg(24 * 10)
            )
        if key == "recover":
            return (self.mom(24 * 10) < -0.09) & (self.mom(6) > 0.015)
        raise ValueError(key)

    @lru_cache(None)
    def neural(self, setup):
        parts = []
        for year in range(2020, 2025) if self.start == DEV else [2025]:
            folder = WORK / f"{setup}-{year}"
            values = np.load(folder / "scores.npy")
            meta = json.loads((folder / "fit.json").read_text())
            assert meta["cutoff"] <= minute(f"{year}-01-01") - 1440
            ranks = np.full_like(values, np.nan)
            for col in range(3):
                pred = values[:, :, col]
                ranks[:, :, col] = np.where(
                    np.isfinite(pred),
                    np.searchsorted(meta["quantiles"][col], pred),
                    np.nan,
                )
            parts.append(ranks)
        return np.concatenate(parts)

    def signals(self, cfg):
        family = cfg["family"]
        n = cfg["n"]
        p = self.price
        good = self.ok & self.regime(cfg["regime"])
        strength = self.mom(24)
        if family in ("minute", "hour", "swing"):
            ranks = self.neural(family)[:, :, cfg["model"]]
            if family == "minute":
                good = good.repeat(4, axis=0)
            enter = ranks >= n
            exit_ = ranks < 40
            strength = ranks / 100
        elif family in ("pressure", "confirmation", "votes"):
            # Follow-up hypotheses. Require persistent order flow, an independent
            # trend signal, or agreement between multiple sources of evidence.
            flow = self.flow(n)
            trend = self.mom(168)
            neural = self.neural("swing")[:, :, 2] / 100.0
            high = flow >= cfg["level"]
            impulse = trend > 0.02
            bullish = neural >= 0.75
            if family == "pressure":
                enter = high
                strength = flow
            elif family == "confirmation":
                enter = high & bullish
                strength = flow + neural
            else:
                enter = (
                    high.astype(int) + impulse.astype(int) + bullish.astype(int)
                ) >= 2
                strength = flow + np.clip(trend, -0.4, 0.4) + np.nan_to_num(neural)
            exit_ = (flow < 0) & (trend < 0)
        elif family == "momentum":
            strength = self.mom(n)
            enter = strength > cfg["level"]
            exit_ = strength < 0
        elif family == "breakout":
            prior = self.channel(n, True)
            enter = (p >= prior) & np.isfinite(self.avg(n))
            strength = p / prior - 1
            exit_ = p < self.channel(n // 2, False)
        elif family == "cross":
            strength = self.avg(n) / self.avg(cfg["slow"]) - 1
            enter = strength > cfg["level"]
            exit_ = strength < 0
        elif family in ("reversal", "surge"):
            z = self.mom(n) / np.maximum(self.volat(n), 1e-6)
            strength = z if family == "surge" else -z
            enter = strength >= cfg["level"]
            exit_ = strength < 0
        elif family == "flow":
            strength = self.flow(n) * cfg["side"]
            enter = strength > cfg["level"]
            exit_ = strength < 0
        elif family == "pullback":
            strength = 1 - p / self.channel(n, True)
            enter = (strength > cfg["level"]) & (self.mom(3) > 0)
            exit_ = p > self.avg(24)
        elif family == "blend":
            strength = (
                self.neural("hour")[:, :, 2] + self.neural("swing")[:, :, 2]
            ) / 200
            enter = strength >= n / 100
            exit_ = strength < 0.4
        else:
            raise ValueError(family)
        strength = np.nan_to_num(strength, nan=0)
        active = enter & good
        if cfg.get("step", 1) > 1:
            active = active & (self.hr % cfg["step"] == 0)
        return np.ascontiguousarray(
            np.where(
                active,
                2 + np.clip(strength, -1, 3),
                np.where(exit_ & cfg["exit"], -1.0, 0.0),
            ),
            dtype="f4",
        )


def universe():
    # Risk settings are research hypotheses. They never change the live supervisor.
    rules = {
        "micro": (5, 10, 0.003, 0.006, 0, False),
        "short": (360, 360, 0.02, 0.04, 0, False),
        "day": (1440, 720, 0.035, 0.07, 0, False),
        "three": (4320, 1440, 0.05, 0.12, 0, False),
        "trail": (10080, 720, 0.05, 0, 0.07, True),
        "week": (10080, 1440, 0.07, 0.18, 0, False),
        "slow": (43200, 1440, 0.10, 0, 0.13, True),
        "hold": (43200, 1440, 0.12, 0.30, 0, False),
    }
    out = []

    def add(family, n, regime, risk, **extras):
        hold, cool, stop, take, trail, exit_ = rules[risk]
        out.append(
            dict(
                family=family,
                n=n,
                regime=regime,
                risk=risk,
                hold=hold,
                cool=cool,
                stop=stop,
                take=take,
                trail=trail,
                exit=exit_,
                freq=15 if family == "minute" else 60,
                **extras,
            )
        )

    for net, q, reg in product(range(3), [80, 95, 99], ["all", "up"]):
        add("minute", q, reg, "micro", model=net)
    for name, net, q, reg in product(
        ["hour", "swing"],
        range(3),
        [75, 90, 97, 99],
        ["all", "up", "long", "down", "dip", "trend"],
    ):
        for risk in (
            ["short", "day", "three"] if name == "hour" else ["day", "three", "week"]
        ):
            add(name, q, reg, risk, model=net)
    for q, reg, risk in product(
        [65, 80, 90], ["all", "long", "up", "risk", "dip"], ["day", "three", "week"]
    ):
        add("blend", q, reg, risk)
    for n, reg, risk in product(
        [24, 72, 168, 480, 1320],
        ["all", "long", "trend"],
        ["three", "week", "trail", "slow", "hold"],
    ):
        add("breakout", n, reg, risk)
    for (fast, slow), hurdle, reg, risk in product(
        [
            (12, 72),
            (24, 240),
            (72, 480),
            (168, 720),
            (360, 1440),
            (480, 2400),
            (1200, 4800),
        ],
        [0, 0.02],
        ["all", "long"],
        ["trail", "slow", "hold"],
    ):
        add("cross", fast, reg, risk, slow=slow, level=hurdle)
    for n, level, reg, risk in product(
        [24, 72, 168, 480, 1440],
        [0.02, 0.08],
        ["all", "long", "risk"],
        ["three", "week", "trail", "slow"],
    ):
        add("momentum", n, reg, risk, level=level)
    for side, n, level, reg, risk in product(
        ["reversal", "surge"],
        [6, 24, 72],
        [1.5, 2.25],
        ["all", "long", "up", "down"],
        ["day", "three", "week"],
    ):
        add(side, n, reg, risk, level=level)
    for n, side, reg, risk in product(
        [6, 24, 72], [-1, 1], ["all", "long", "trend"], ["day", "three", "week"]
    ):
        add("flow", n, reg, risk, level=0.04, side=side)
    for n, level, reg, risk in product(
        [72, 168, 480],
        [0.03, 0.08, 0.14],
        ["all", "up", "long"],
        ["day", "three", "week"],
    ):
        add("pullback", n, reg, risk, level=level)
    for family, n, level, reg, risk in product(
        ["pressure", "confirmation", "votes"],
        [12, 24, 48],
        [0.025, 0.04, 0.055],
        ["all", "trend", "risk", "long"],
        ["three", "week", "trail"],
    ):
        if (
            family == "pressure"
            and n == 24
            and reg in ("all", "long", "trend")
            and level == 0.04
            and risk in ("three", "week")
        ):
            continue
        add(family, n, reg, risk, level=level)
    return out
