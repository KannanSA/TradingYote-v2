"""Fixed four-hour spot rules. No optimizer, leverage, shorting or exchange orders."""

from __future__ import annotations

import numpy as np

from . import fast_ml, fast_rotation, fast_trend
from .book import CASH, COSTS, DAY, EPOCH, START, Account
from .reentry import EntryAccount

BAR = 240
ORIGIN = (START - EPOCH).days * 6 + 1  # listing was at 04:00 UTC
NAMES = ("trend", "rotation", "ridge", "consensus")
CASES = ("guarded", "full")
TICKET = 5.44


def forecasts(close):
    close = np.asarray(close, float)
    if (
        close.ndim != 2
        or close.shape[1] != 2
        or not np.isfinite(close).all()
        or np.any(close <= 0)
    ):
        raise ValueError("Missing close")
    mat = np.stack(
        [m.targets(close, ORIGIN) for m in (fast_trend, fast_rotation, fast_ml)], axis=1
    )
    # At least two votes must be active. Weight by each active vote.
    total = mat.sum(1)
    count = total.sum(1, keepdims=True)
    consensus = np.where(count >= 2, total / np.maximum(count, 1), 0.0)
    full = np.concatenate((mat, consensus[:, None, :]), axis=1)
    length = 200 * 6
    trend = np.zeros_like(close, dtype=bool)
    prefix = np.vstack((np.zeros(2), np.cumsum(close, axis=0)))
    trend[length - 1 :] = (
        close[length - 1 :] > (prefix[length:] - prefix[:-length]) / length
    )
    strong = full * trend[:, None, :]
    # Every qualifying book invests its whole budget across eligible coins.
    allowed = strong / np.maximum(strong.sum(-1, keepdims=True), 1e-12)
    return {"guarded": allowed, "full": full}


class Sleeve(EntryAccount):
    def __init__(self, guarded):
        super().__init__()
        self.guarded = guarded
        self.trigger = None
        self.ref = np.zeros(2)
        self.rest_until = 0
        self.stops = 0
        self.missed = 0
        self.total_traded = 0.0
        self.first_breach = None

    def aim(self, signal):
        if not self.guarded:
            return np.array(signal, float)
        if self.dd >= 0.25:
            return np.zeros(2)
        # A 16% adverse move on invested assets consumes the distance to
        # 76% of peak. This permits 100% exposure with 8pp of drawdown room
        # already used, while leaving a buffer to the formal failure point.
        room = max(0.0, 1 - 0.76 * self.peak / self.end)
        w = np.array(signal, float) * min(1.0, room / 0.16)
        if (
            np.sum(signal) > 0
            and w.sum() * self.end < TICKET
            and self.cash - TICKET * 1.003 > 0.75 * self.peak
        ):
            w = np.eye(2)[np.argmax(signal)] * TICKET / self.end
        return w

    def inspect(self, bars, valid, minute, fee, slip, delay):
        if not len(bars):
            return
        if self.guarded and self.trigger is None and np.any(self.ref):
            hits = np.flatnonzero(valid & (bars[:, 3] <= 0.92 * self.ref).any(axis=1))
            if len(hits):
                self.trigger = minute + int(hits[0]) + 2 + delay
                self.stops += 1
        if self.trigger is not None:
            i = max(self.trigger - minute, 0)
            hit = np.flatnonzero(valid[i:])
            if len(hit):
                j = i + int(hit[0])
                before = self.qty.copy()
                self.step(bars, np.zeros(2), j, fee, slip, True)
                self.total_traded += float(((before - self.qty) * bars[j, 0]).sum())
                self.rest_until = minute + j + DAY
                self.trigger = None
                self.ref[:] = 0
                return
        self.mark(bars, (1 - fee) * (1 - slip))

    def process(self, bars, valid, start, entry, w, mode):
        fee, slip, delay = COSTS[mode]
        t = entry + delay if entry is not None else None
        if t is None or t < start or t >= start + len(bars):
            self.inspect(bars, valid, start, fee, slip, delay)
            return
        i = t - start
        self.inspect(bars[:i], valid[:i], start, fee, slip, delay)
        if not valid[i]:
            self.missed += 1
        elif self.trigger is None and t >= self.rest_until:
            px = bars[i, 0]
            position = self.qty * px
            value = self.cash + float(position.sum())
            opening = self.cash + float(position.sum()) * (1 - fee) * (1 - slip)
            self.peak = max(self.peak, opening)
            self.dd = max(self.dd, 1 - opening / self.peak)
            target = np.array(w, dtype=float, copy=True)
            if self.guarded:
                if self.dd >= 0.25:
                    target[:] = 0
                elif target.sum() > 0:
                    cap = max(0.0, 1 - 0.76 * self.peak / opening) / 0.16
                    target *= min(1.0, cap / target.sum())
                    if target.sum() * value < TICKET and position.sum() < 5:
                        # A residual order must be entirely affordable even if lost.
                        target[:] = 0
                        if (
                            self.cash - TICKET * (1 + fee) * (1 + slip)
                            > 0.75 * self.peak
                        ):
                            target[np.argmax(w)] = TICKET / value
                    if target.max() * value < 5 <= target.sum() * value:
                        target = np.eye(2)[target.argmax()] * target.sum()
            if (
                np.any(target < 0)
                or target.sum() > 1 + 1e-10
                or not np.isfinite(target).all()
            ):
                raise ValueError("Invalid target")
            prev = self.qty.copy()
            self.rebalance(
                px, target, (1 + fee) * (1 + slip), (1 - fee) * (1 - slip), False
            )
            self.total_traded += float((np.abs(self.qty - prev) * px).sum())
            if self.guarded:
                self.ref = np.where(
                    self.qty * px >= 5, np.where(self.ref > 0, self.ref, px), 0.0
                )
        self.inspect(bars[i:], valid[i:], t, fee, slip, delay)

    def boundary(self, close):
        # Trailing high uses completed four-hour closes only, never a future high.
        if self.guarded:
            self.ref = np.where(self.ref > 0, np.maximum(self.ref, close), 0.0)

    def report(self):
        return {
            **self.info(),
            "stops": self.stops,
            "missed": self.missed,
            "initial_capital_turnover": self.total_traded / CASH,
            "breach": self.first_breach,
            "rest_until": self.rest_until,
        }


def portfolios(cases):
    return {
        case: {
            name: {mode: Sleeve(case == "guarded") for mode in COSTS} for name in NAMES
        }
        for case in cases
    }


def targets(books, votes):
    return {
        case: {
            k: {m: a.aim(votes[case][j]).tolist() for m, a in arms.items()}
            for j, (k, arms) in enumerate(items.items())
        }
        for case, items in books.items()
    }


def step(books, hold, bars, valid, start, entry, initial, weights):
    for mode, (fee, slip, delay) in COSTS.items():
        buy = (
            initial and entry is not None and start <= entry + delay < start + len(bars)
        )
        if buy and not valid[entry + delay - start]:
            raise ValueError("Unavailable benchmark entry")
        hold[mode].step(
            bars,
            np.full(2, 0.5) if buy else None,
            entry + delay - start if buy else 0,
            fee,
            slip,
            buy,
        )
    for case, items in books.items():
        for k, arms in items.items():
            for m, a in arms.items():
                a.process(bars, valid, start, entry, weights[case][k][m], m)
                if a.dd >= 0.25 and a.first_breach is None:
                    a.first_breach = start // BAR * BAR
                if (start + len(bars)) % BAR == 0:
                    a.boundary(bars[-1, 3])


def benchmark():
    return {m: Account() for m in COSTS}
