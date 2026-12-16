"""Price and taker-pressure rotation with a market participation filter.

All indicators end at the latest observed four-hour close. Target changes
only apply at a subsequent order, never within the signal bar.
"""

from itertools import product
from functools import lru_cache
import numpy as np

BARS = 6
LOOKBACKS = (7, 14, 30, 60)
LEADERS = ("ratio", "pressure", "flow", "reversal")
REGIMES = ("breadth", "impulse", "confirmation", "persistence", "rebound")
DAYS = (7, 14, 21, 42, 84)
BRAKES = ("none", "shock", "heat", "retreat", "moderate")
TILTS = (1.0, 0.75)


def lag(x, n):
    result = np.full_like(x, np.nan)
    result[n:] = x[:-n]
    return result


def avg(x, n):
    ok = np.isfinite(x)
    shape = (1,) + x.shape[1:]
    cum = np.concatenate([np.zeros(shape), np.where(ok, x, 0.0).cumsum(axis=0)])
    cnt = np.concatenate([np.zeros(shape), ok.cumsum(axis=0)])
    valid = cnt[n:] - cnt[:-n]
    y = np.full_like(x, np.nan)
    np.divide(cum[n:] - cum[:-n], valid, out=y[n - 1 :], where=valid >= n * 0.92)
    return y


def latch(begin, end):
    # The last completed event defines the state. On a tie, stay defensive.
    i = np.arange(1, len(begin) + 1)
    return np.maximum.accumulate(begin * i) > np.maximum.accumulate(end * i)


class Rotation:
    def __init__(self, t):
        self.lp = np.log(np.where(t.close > 0, t.close, np.nan))
        self.r = self.lp - lag(self.lp, 1)
        self.spread = self.lp[:, 1] - self.lp[:, 0]
        self.chg = self.spread - lag(self.spread, 1)
        self.flow = np.where(t.valid, t.flow, np.nan)
        self.market = np.mean(self.lp, axis=1)
        self.market_ret = self.market - lag(self.market, 1)
        self.sd = np.sqrt(avg(self.r**2, 14 * BARS) * BARS).clip(0.008)
        self.diff_sd = np.sqrt(avg(self.chg**2, 21 * BARS) * BARS).clip(0.005)
        self.valid = t.valid.all(axis=1)
        self.valid[: 180 * BARS] = False
        self.prev = np.maximum.accumulate(
            np.where(self.valid, np.arange(len(self.valid)), 0)
        )

    @lru_cache(maxsize=12)
    def impulse(self, d):
        # Difference of two causal means measures momentum without depending
        # on a single starting price. Normalise using historical volatility.
        n = d * BARS
        return (avg(self.lp, max(n // 6, 1)) - avg(self.lp, n)) / (
            self.sd * np.sqrt(d / 3)
        )

    @lru_cache(maxsize=12)
    def order_flow(self, d):
        # Asset-specific taker-flow changes relative to a slow baseline.
        recent = avg(self.flow, d * BARS)
        past = avg(self.flow, 90 * BARS)
        return ((recent - past) / 0.02).clip(-3.0, 3.0)

    @lru_cache(maxsize=16)
    def leader(self, model, d):
        ratio = (avg(self.spread, d) - avg(self.spread, d * BARS)) / (
            self.diff_sd * np.sqrt(d / 3)
        )
        flow = self.order_flow(max(1, d // 3))
        p = self.impulse(d)
        if model == "ratio":
            edge = ratio
        elif model == "pressure":
            edge = ratio + 0.35 * (flow[:, 1] - flow[:, 0])
        elif model == "flow":
            edge = 0.3 * (p[:, 1] - p[:, 0]) + 0.8 * (flow[:, 1] - flow[:, 0])
        elif model == "reversal":
            # Favour a temporary laggard within a slower relative trend.
            base = (avg(self.spread, d * BARS) - avg(self.spread, d * BARS * 3)) / (
                self.diff_sd * np.sqrt(d)
            )
            edge = 0.6 * base - ratio
        else:
            raise ValueError(model)
        return latch(edge > 0.7, edge < -0.7)

    @lru_cache(maxsize=25)
    def regime(self, model, d):
        strength = self.impulse(d)
        market = strength.mean(axis=1)
        flow = self.order_flow(max(1, d // 4)).mean(axis=1)
        fast = self.impulse(max(2, d // 4)).mean(axis=1)
        broad = self.impulse(max(60, d)).mean(axis=1)
        if model == "breadth":
            return latch(strength.min(axis=1) > 0.28, strength.max(axis=1) < -0.12)
        if model == "impulse":
            return latch(market > 0.6, market < -0.15)
        if model == "confirmation":
            return latch((market > 0.3) & (flow > 0), (market < -0.1) | (flow < -0.9))
        if model == "persistence":
            return latch(
                (market > 0.35) & (broad > -0.25),
                (market < -0.6) | ((fast < -0.9) & (market < 0.2)),
            )
        if model == "rebound":
            # A recovery in a longer uptrend, or a simultaneous trend burst.
            return latch(
                ((broad > 0.5) & (fast > 0)) | ((market > 0.6) & (fast > 0.6)),
                (fast < -0.65) | (market < -0.6),
            )
        raise ValueError(model)

    @lru_cache(maxsize=5)
    def brake(self, key):
        m = self.market
        if key == "none":
            return np.ones_like(m)
        if key == "moderate":
            return np.full(len(m), 0.7)
        if key == "shock":
            r = m - lag(m, BARS)
            negative = r < -0.06
            return 1.0 - 0.8 * latch(
                negative, (r > 0.025) & (self.impulse(3).mean(axis=1) > 0)
            )
        if key == "heat":
            # Lower exposure when both assets move into a high volatility regime.
            vol = self.sd.mean(axis=1)
            return 1.0 - 0.5 * latch(vol > 0.055, vol < 0.04)
        if key == "retreat":
            peak = np.full_like(m, np.nan)
            peak[7 * BARS - 1 :] = np.max(
                np.lib.stride_tricks.sliding_window_view(m, 7 * BARS), axis=1
            )
            return 1.0 - latch(m < peak - 0.095, m > peak - 0.025)
        raise ValueError(key)

    def targets(self, c):
        leader = self.leader(c["leader"], c["lookback"])
        stance = self.regime(c["regime"], c["days"])
        amount = stance * self.brake(c["brake"])
        amount[: 180 * BARS] = 0
        eth = np.where(leader, c["tilt"], 1 - c["tilt"])
        # Keep the last target on a missing decision bar. No inferred fills.
        return np.column_stack([amount * (1 - eth), amount * eth])[self.prev]


def candidates(t):
    engine = Rotation(t)
    for leader, days, regime, d, brake, tilt in product(
        LEADERS, LOOKBACKS, REGIMES, DAYS, BRAKES, TILTS
    ):
        cfg = dict(
            leader=leader, lookback=days, regime=regime, days=d, brake=brake, tilt=tilt
        )
        yield cfg, engine.targets(cfg)


# Follow-up chosen after inspecting the initial 2020-24 results. This experiment
# varies the recovery signal separately from the broad market regime and uses
# independent exposure brakes when liquidity, relative leadership or trend fade.
RATIOS = (
    "ratio14",
    "ratio30",
    "pressure7",
    "pressure30",
    "flow60",
    "reversal60",
    "consensus",
    "slope",
    "active",
    "lagging",
)
WINDOWS = ((2, 10), (3, 12), (3, 14), (4, 14), (5, 21))
BACKDROPS = (30, 45, 60, 90, 120)
CONFIRMATIONS = ("explicit", "narrow", "strong", "follow")
SIZING = ("all", "weak", "mature", "thin")


class Rebound(Rotation):
    @lru_cache(maxsize=10)
    def eth_weight(self, method):
        a = self.leader("ratio", 14)
        b = self.leader("ratio", 30)
        c = self.leader("pressure", 7)
        d = self.leader("pressure", 30)
        e = self.leader("flow", 60)
        f = self.leader("reversal", 60)
        if method == "consensus":
            return (a.astype(int) + b.astype(int) + d.astype(int) >= 2).astype("f8")
        if method == "active":
            # Rotate toward the higher-beta coin only when its market trend
            # and relative trend are positive. Default to bitcoin otherwise.
            trend = self.impulse(30)[:, 1]
            return latch(b & (trend > 0.35), (~b) & (trend < 0)).astype("f8")
        if method == "slope":
            # Scale the relative price change by historical spread volatility.
            edge = (avg(self.spread, 12) - avg(self.spread, 42 * BARS)) / (
                self.diff_sd * np.sqrt(14)
            )
            return latch(edge > 0.4, edge < -0.4).astype("f8")
        if method == "lagging":
            return np.where(f, 0.75, 0.25)
        return (a, b, c, d, e, f)[RATIOS.index(method)].astype("f8")

    @lru_cache(maxsize=100)
    def recovery(self, short, medium, macro, trigger):
        speed = self.impulse(short).mean(1)
        trend = self.impulse(medium).mean(1)
        broad = self.impulse(macro).mean(1)
        if trigger == "explicit":
            return latch(
                ((broad > 0.5) & (speed > 0)) | ((trend > 0.6) & (speed > 0.6)),
                (speed < -0.65) | (trend < -0.6),
            )
        if trigger == "narrow":
            return latch(
                ((broad > 0.5) & (speed > 0.15)) | ((trend > 0.6) & (speed > 0.6)),
                (speed < -0.45) | (trend < -0.45),
            )
        if trigger == "strong":
            return latch(
                ((broad > 0.8) & (speed > 0.1)) | ((trend > 0.85) & (speed > 0.6)),
                (speed < -0.65) | (trend < -0.6),
            )
        if trigger == "follow":
            # When the longer trend is clear, tolerate pullbacks without
            # losing the hard exit on a medium-term reversal.
            return latch(
                ((broad > 0.35) & (speed > 0)) | ((trend > 0.5) & (speed > 0.6)),
                (speed < np.where(trend > 0.75, -1.1, -0.6)) | (trend < -0.5),
            )
        raise ValueError(trigger)

    @lru_cache(maxsize=20)
    def amount(self, key, macro):
        strength = self.impulse(macro).mean(1)
        if key == "all":
            return np.ones(len(strength))
        if key == "weak":
            return np.where(latch(strength > 0, strength < -0.4), 1.0, 0.4)
        if key == "mature":
            return np.where(latch(strength > 0.55, strength < 0.1), 1.0, 0.65)
        if key == "thin":
            divergence = self.order_flow(3).mean(1)
            return np.where(
                latch((divergence < -0.7) & (strength < 0.25), divergence > 0.1),
                0.5,
                1.0,
            )
        raise ValueError(key)

    def targets(self, c):
        eth = self.eth_weight(c["ratio"])
        stance = self.recovery(c["short"], c["medium"], c["macro"], c["trigger"])
        amount = stance * self.amount(c["sizing"], c["macro"])
        amount[: 180 * BARS] = 0.0
        return np.column_stack((amount * (1 - eth), amount * eth))[self.prev]


def rebound_candidates(t):
    engine = Rebound(t)
    for ratio, (short, medium), macro, trigger, sizing in product(
        RATIOS, WINDOWS, BACKDROPS, CONFIRMATIONS, SIZING
    ):
        # The explicit 3/14/60 unscaled case was already represented by
        # some of the old leaders. Do not recount these paths.
        if (
            short == 3
            and medium == 14
            and macro == 60
            and trigger == "explicit"
            and sizing == "all"
            and ratio not in ("active", "consensus", "slope")
        ):
            continue
        cfg = dict(
            ratio=ratio,
            short=short,
            medium=medium,
            macro=macro,
            trigger=trigger,
            sizing=sizing,
        )
        yield cfg, engine.targets(cfg)


if __name__ == "__main__":
    from arena import screen
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "--rebound",
        action="store_true",
        help="Run the follow-up recovery strategy grid",
    )
    if parser.parse_args().rebound:
        screen("rebound", rebound_candidates)
    else:
        screen("rotation", candidates)
