"""Long-only BTC and ETH trend strategies. Indicator arrays end before each order."""

import numpy as np
from functools import lru_cache
from itertools import product, combinations

BARS = 6


def shift(x, n):
    a = np.full_like(x, np.nan)
    a[n:] = x[:-n]
    return a


def rolling(x, n):
    values = np.where(np.isfinite(x), x, 0)
    total = np.vstack((np.zeros((1, 2)), np.cumsum(values, axis=0)))
    valid = np.vstack((np.zeros((1, 2)), np.isfinite(x).cumsum(axis=0)))
    size = valid[n:] - valid[:-n]
    y = np.full_like(x, np.nan)
    np.divide(total[n:] - total[:-n], size, out=y[n - 1 :], where=size >= 0.98 * n)
    return y


def channel(x, n, high=True):
    """Blockwise prefix and suffix reductions implement rolling maxima and minima."""
    op = np.fmax if high else np.fmin
    padded = np.pad(x, ((0, (-len(x)) % n), (0, 0)), constant_values=np.nan).reshape(
        -1, n, 2
    )
    prefix = op.accumulate(padded, axis=1).reshape(-1, 2)
    suffix = op.accumulate(padded[:, ::-1], axis=1)[:, ::-1].reshape(-1, 2)
    y = np.full_like(x, np.nan)
    y[n - 1 :] = op(prefix[n - 1 : len(x)], suffix[: len(x) - n + 1])
    return y


def state(entry, exit):
    # A close confirmation can affect the following order only. Exit overrides entry.
    t = np.arange(1, len(entry) + 1)[:, None]
    return np.maximum.accumulate(t * entry, axis=0) > np.maximum.accumulate(
        t * exit, axis=0
    )


class Trend:
    def __init__(self, t):
        p = np.where(t.close > 0, t.close, np.nan)
        self.p = p
        self.lp = np.log(p)
        self.r = self.lp - shift(self.lp, 1)
        self.v = t.valid
        self.t = t.time

    @lru_cache(maxsize=40)
    def level(self, n, high):
        return channel(self.lp, n * BARS, high)

    @lru_cache(maxsize=25)
    def ma(self, n):
        return rolling(self.lp, n * BARS)

    @lru_cache(maxsize=25)
    def mom(self, n):
        return self.lp - shift(self.lp, n * BARS)

    @lru_cache(maxsize=20)
    def sigma(self, n):
        # Historical daily volatility on a 4h clock. Floors avoid leverage and division by zero.
        return np.sqrt(BARS * rolling(self.r**2, n * BARS)).clip(0.005)

    @lru_cache(maxsize=100)
    def trend(self, family, slow, fast):
        if family == "breakout":
            return state(
                self.lp > shift(self.level(slow, True), 1),
                self.lp < shift(self.level(fast, False), 1),
            )
        if family == "channel":
            top, low = self.level(slow, True), self.level(slow, False)
            level = (self.lp - low) / (top - low).clip(1e-6)
            return state(level > 0.9, level < 0.65)
        if family == "cross":
            short = self.ma(fast)
            baseline = self.ma(slow)
            return state(short > baseline + 0.01, short < baseline - 0.01)
        if family == "atr":
            e = self.lp > shift(self.level(slow, True), 1)
            floor = self.level(slow, True) - np.clip(2.5 * self.sigma(fast), 0.05, 0.15)
            return state(e, self.lp < floor)
        if family == "stack":
            baseline = self.ma(slow)
            signal = self.ma(fast)
            return state(
                (self.lp > signal) & (signal > baseline) & (self.lp > baseline + 0.025),
                self.lp < signal - 0.025,
            )
        raise ValueError(family)

    @lru_cache(maxsize=45)
    def choice(self, mode, period):
        # BTC and ETH compete for the same cash. Selection is causal and hysteretic.
        if mode == "momentum":
            value = self.mom(period)
        elif mode == "risk":
            value = self.mom(period) / self.sigma(14)
        elif mode == "relative":
            value = self.lp - self.ma(period)
        else:
            raise ValueError(mode)
        edge = value - value[:, ::-1]
        threshold = 0.75 if mode == "risk" else 0.03
        return state(edge > threshold, edge < -threshold)

    def allocation(self, active, mode, period):
        if mode == "half":
            return active * 0.5
        if mode == "dual":
            return active / np.maximum(active.sum(axis=1, keepdims=True), 1)
        leader = self.choice(mode, period)
        return (active & (leader | ~active[:, ::-1])).astype("f8")

    @lru_cache(maxsize=20)
    def size(self, n, target):
        if target == 0:
            return np.ones_like(self.lp)
        sigma = self.sigma(n)
        out = np.minimum(1, target / sigma)
        return np.round(np.nan_to_num(out) * 5) / 5


def setup(m, family, n):
    """Price-channel rules with hysteresis and optional range-scaled stops."""
    if family == "donchian":
        return m.trend("breakout", n, n // 2)
    if family == "short_exit":
        return m.trend("breakout", n, n // 4)
    if family == "channel":
        return m.trend("channel", n, 0)
    if family == "range_stop":
        return m.trend("atr", n, max(3, n // 5))
    if family == "rising":
        return m.trend("stack", n, n // 5)
    if family == "ratchet":
        top = m.level(n, True)
        edge = m.lp - top
        return state(edge > -0.012, edge < -0.08)
    if family == "bands":
        z = (m.lp - m.ma(n)) / (m.sigma(n) * np.sqrt(n))
        return state(z > 0.85, z < 0.1)
    if family == "cascade":
        short = m.trend("breakout", n // 2, n // 4)
        medium = m.trend("breakout", n, n // 2)
        long = m.trend("breakout", 2 * n, n)
        return (medium & short) | (medium & long) | (long & short)
    raise ValueError(family)


def candidates(t):
    model = Trend(t)
    for family, n in product(
        [
            "donchian",
            "short_exit",
            "channel",
            "range_stop",
            "rising",
            "ratchet",
            "bands",
            "cascade",
        ],
        [12, 16, 20, 24, 30, 36, 45, 60],
    ):
        active = setup(model, family, n)
        for mode, period in [
            ("dual", 0),
            ("momentum", 10),
            ("momentum", 20),
            ("momentum", 45),
            ("relative", 21),
            ("relative", 30),
            ("relative", 60),
            ("risk", 30),
        ]:
            base = model.allocation(active, mode, period)
            for days, target in [
                (0, 0),
                (7, 0.03),
                (7, 0.04),
                (14, 0.035),
                (14, 0.045),
                (30, 0.035),
                (30, 0.045),
            ]:
                w = base * model.size(days, target)
                meta = dict(
                    rule=family,
                    window=n,
                    allocation=mode,
                    lookback=period,
                    vol_days=days,
                    vol_target=target,
                )
                yield meta, w

    # The second development round diversifies the exit logic across four
    # channel families. Each sleeve targets a fixed share of the same cash.
    rules = [("ratchet", 30), ("donchian", 24), ("range_stop", 30), ("short_exit", 36)]
    for mode, period in [
        ("dual", 0),
        ("momentum", 10),
        ("momentum", 20),
        ("relative", 21),
    ]:
        raw = [model.allocation(setup(model, *r), mode, period) for r in rules]
        for days, target in [(7, 0.04), (14, 0.04), (30, 0.045), (0, 0)]:
            factors = model.size(days, target)
            for i, j in combinations(range(len(rules)), 2):
                for share in [0.2, 0.4, 0.6, 0.8]:
                    w = (share * raw[i] + (1 - share) * raw[j]) * factors
                    yield (
                        dict(
                            rule="blend",
                            first=rules[i],
                            second=rules[j],
                            first_share=share,
                            allocation=mode,
                            lookback=period,
                            vol_days=days,
                            vol_target=target,
                        ),
                        w,
                    )
            w = sum(raw) * 0.25 * factors
            for macro in [0, 120]:
                guard = (
                    np.ones_like(w)
                    if not macro
                    else np.where(model.lp > model.ma(macro), 1.0, 0.4)
                )
                yield (
                    dict(
                        rule="quartet",
                        allocation=mode,
                        lookback=period,
                        macro_days=macro,
                        vol_days=days,
                        vol_target=target,
                    ),
                    w * guard,
                )


if __name__ == "__main__":
    from arena import screen

    screen("trend", candidates)
