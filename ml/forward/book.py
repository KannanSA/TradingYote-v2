"""Shared long-only execution for historical diagnostics and committed forecasts."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from . import forest, rotation, trend

START = dt.date(2017, 8, 17)
END = dt.date(2026, 12, 15)
EPOCH = dt.date(1970, 1, 1)
CASH = 641.25
COSTS = {"base": (0.001, 0.0002, 0), "stress": (0.0015, 0.0005, 4)}
PAIRS = ("BTCUSDT", "ETHUSDT")
DAY = 1440


def iso(minute):
    return dt.datetime.fromtimestamp(int(minute) * 60, dt.UTC).isoformat(
        timespec="minutes"
    )


@dataclass
class Account:
    cash: float = CASH
    qty: np.ndarray = field(default_factory=lambda: np.zeros(2))
    peak: float = CASH
    dd: float = 0.0
    end: float = CASH
    cost: float = 0.0
    fills: int = 0

    def mark(self, bars, sell):
        if not len(bars):
            return
        # Include liquidation friction. Assume high before low, even if the two
        # assets' extrema did not coincide. This is a conservative OHLC bound.
        hi = self.cash + sell * (
            bars[:, 1, 0] * self.qty[0] + bars[:, 1, 1] * self.qty[1]
        )
        lo = self.cash + sell * (
            bars[:, 2, 0] * self.qty[0] + bars[:, 2, 1] * self.qty[1]
        )
        peak = np.maximum.accumulate(np.maximum(hi, self.peak))
        self.peak = float(peak[-1])
        self.dd = max(self.dd, float(np.max(1.0 - lo / peak)))
        self.end = float(self.cash + sell * (np.sum(bars[-1, 3] * self.qty)))

    def rebalance(self, prices, target, buy, sell, initial):
        position = self.qty * prices
        value = position.sum() + self.cash
        delta = target * value - position
        # Avoid small changes, except when completely dropping an asset.
        if (
            not initial
            and np.max(np.abs(delta)) < 0.02 * value
            and not np.any((target == 0) & (position > 0))
        ):
            return
        sales = np.where(delta <= -5, -delta, 0.0)
        self.cash += float(sales.sum()) * sell
        sought = np.maximum(delta, 0.0)
        purchases = sought * min(1.0, self.cash / max(1e-12, buy * sought.sum()))
        purchases[purchases < 5] = 0
        self.cash -= float(purchases.sum()) * buy
        self.cost += float(purchases.sum() * (buy - 1) + sales.sum() * (1 - sell))
        self.fills += int(np.count_nonzero(sales + purchases))
        self.qty = (position - sales + purchases) / prices
        if self.cash < -1e-8 or np.any(self.qty < -1e-10):
            raise ArithmeticError("Negative spot inventory or cash")
        self.cash = max(0.0, float(self.cash))

    def step(self, bars, target, minute, fee, slip, initial):
        sell, buy = (1 - slip) * (1 - fee), (1 + slip) * (1 + fee)
        if target is None or minute >= len(bars):
            self.mark(bars, sell)
            return
        if minute < 0:
            raise ValueError("Entry before window")
        px = bars[minute, 0]
        self.mark(bars[:minute], sell)
        # Capture opening gap on the old inventory immediately before trading.
        opening = float(self.cash + sell * (np.sum(px * self.qty)))
        self.peak = max(self.peak, opening)
        self.dd = max(self.dd, 1.0 - opening / self.peak)
        self.rebalance(px, target, buy, sell, initial)
        self.mark(bars[minute:], sell)

    def info(self):
        return {
            "net": self.end / CASH - 1,
            "dd": self.dd,
            "end": self.end,
            "cost": self.cost,
            "fills": self.fills,
            "units": self.qty.tolist(),
            "cash": self.cash,
        }


def accounts():
    return {k: {s: Account() for s in ("strategy", "hold")} for k in COSTS}


def info(books):
    return {k: {a: b.info() for a, b in arm.items()} for k, arm in books.items()}


def matrix(books, attr):
    return np.array(
        [[getattr(b, attr) for b in arm.values()] for arm in books.values()]
    )


def predict(close, day, books):
    if (day - (START - EPOCH).days) != len(close):
        raise ValueError("Daily input must end exactly at forecast cutoff")
    votes = {
        m.__name__.split(".")[-1]: m.forecast(close, day).tolist()
        for m in (trend, rotation, forest)
    }
    target = np.mean(list(votes.values()), axis=0)
    if target.sum() > 0:
        moves = np.sum(np.diff(np.log(close[-64:]), axis=0) * target, axis=1)
        vol = max(np.std(moves[-21:], ddof=1), np.std(moves, ddof=1)) * np.sqrt(365)
        # Four times the cushion over 76% of the running high. No guarantee
        # against jumps between daily decisions. Use the tighter account cap.
        cap = min(
            4 * max(0, 1 - 0.76 * a.peak / a.end)
            for a in (b["strategy"] for b in books.values())
        )
        target *= min(1.0, 0.28 / max(vol, 1e-10), cap / target.sum())
    if not np.isfinite(target).all() or target.min() < 0 or target.sum() > 1 + 1e-10:
        raise ArithmeticError("Invalid allocation")
    return {
        "asof": str(EPOCH + dt.timedelta(days=int(day))),
        "votes": votes,
        "weights": target.tolist(),
        "refit": str(EPOCH + dt.timedelta(days=int(day - day % 28))),
    }


def step(books, bars, weights, minute, initial):
    for name, (fee, slip, extra) in COSTS.items():
        for label, b in books[name].items():
            target = (
                weights if label == "strategy" else ([0.5, 0.5] if initial else None)
            )
            b.step(
                bars,
                None if target is None else np.asarray(target),
                minute + extra,
                fee,
                slip,
                initial,
            )
