"""BTC/ETH spot experiments. The original, sealed accounts are controls only."""

from __future__ import annotations

import numpy as np

from . import breakout, bull_ml, forest, rotation, trend
from .book import COSTS, EPOCH, START, Account

MIN_ORDER = 5.0
LIMIT = 0.25
BASE = ("ensemble", "trend", "rotation", "forest")
BULL = ("breakout", "logistic", "participation")
CANDIDATE = "participation"
NAMES = BASE + BULL


class EntryAccount(Account):
    """A trade floor applies to entries. The drift filter is for resizing."""

    def rebalance(self, prices, target, buy, sell, initial):
        inventory = self.qty * prices
        total = self.cash + inventory.sum()
        entering = np.any(
            (inventory < MIN_ORDER) & (target * total - inventory >= MIN_ORDER)
        )
        super().rebalance(prices, target, buy, sell, initial or entering)


def signals(close, day):
    if day - (START - EPOCH).days != len(close) or len(close) < 450:
        raise ValueError("Expected mature prices up to the prior UTC close")
    votes = {
        name: module.forecast(close, day)
        for name, module in (
            ("trend", trend),
            ("rotation", rotation),
            ("forest", forest),
            ("breakout", breakout),
            ("logistic", bull_ml),
        )
    }
    votes["ensemble"] = np.mean([votes[k] for k in BASE[1:]], axis=0)
    votes[CANDIDATE] = np.mean(
        [votes[k] for k in ("ensemble", "breakout", "logistic")], axis=0
    )
    strong = bool(np.all(close[-1] > close[-200:].mean(axis=0)))
    return votes, strong


def sized(raw, close, account, expand):
    """Independent sizing per path. No resets of the lifetime high water mark."""
    w = np.array(raw, dtype=float, copy=True)
    if (
        w.shape != (2,)
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.sum() > 1.00000001
    ):
        raise ValueError("Invalid long-only vote")
    if account.dd >= LIMIT:
        return np.zeros(2), "breach"
    if not w.sum():
        return w, "cash_signal"
    if expand:
        # When both assets are above their 200-day averages, risk can be
        # concentrated in the assets the models agree to hold.
        w /= w.sum()
    risk = 1 - (1 - LIMIT) * account.peak / account.end
    # A 25% decline on the invested sleeve would consume the remaining
    # lifetime budget. Prices and execution can gap beyond that assumption.
    gross = max(0.0, min(1.0, 4 * risk))
    r = (np.diff(np.log(close[-64:]), axis=0) * w).sum(axis=1)
    vol = max(r[-21:].std(ddof=1), r.std(ddof=1)) * np.sqrt(365)
    w *= min(1.0, (0.56 if expand else 0.28) / max(1e-10, vol), gross / w.sum())
    if w.sum() * account.end < MIN_ORDER:
        return np.zeros(2), "risk_minimum"
    if w.max() * account.end < MIN_ORDER:
        # Never round up the budget. Prefer BTC on an exact tie.
        single = np.zeros(2)
        single[w.argmax()] = w.sum()
        w = single
    return w, "eligible"


class Managed(EntryAccount):
    """A standing exit applies between decisions, including across midnight."""

    def __init__(self):
        super().__init__()
        self.reference = None
        self.due = None
        self.stops = 0
        self.entries = 0
        self.blocked = 0
        self.minimum_days = 0
        self.cash_signals = 0
        self.eligible = 0
        self.last_entry = None

    def observe(self, bars, valid, start, fee, slip, delay):
        if not len(bars):
            return
        held = self.qty > 0
        if self.reference is not None and self.due is None and held.any():
            triggers = np.flatnonzero(
                valid & ((bars[:, 3] <= self.reference * 0.92) & held).any(axis=1)
            )
            if len(triggers):
                # At close of t, wait 1/5 full minutes, then the next open.
                self.due = int(start + triggers[0] + 2 + delay)
                self.stops += 1
        if self.due is not None:
            first = max(0, self.due - start)
            hits = np.flatnonzero(valid[first:])
            if len(hits):
                fill = first + int(hits[0])
                self.step(bars, np.zeros(2), fill, fee, slip, False)
                self.reference = None
                self.due = None
                return
        self.mark(bars, (1 - fee) * (1 - slip))

    def trade(self, bars, valid, start, entry, weights, reason, mode):
        fee, slip, delay = COSTS[mode]
        when = None if entry is None else entry + delay
        if when is None or not (start <= when < start + len(bars)):
            self.observe(bars, valid, start, fee, slip, delay)
            return
        i = when - start
        self.observe(bars[:i], valid[:i], start, fee, slip, delay)
        if not valid[i]:
            raise ValueError("Unavailable scheduled execution")
        # A pending stop takes priority even if a rebalance would be due.
        if self.due is not None:
            self.observe(bars[i:], valid[i:], when, fee, slip, delay)
            return
        px = bars[i, 0]
        opening = self.cash + float((px * self.qty).sum()) * (1 - fee) * (1 - slip)
        self.peak = max(self.peak, opening)
        self.dd = max(self.dd, 1 - opening / self.peak)
        if self.dd >= LIMIT:
            weights = np.zeros(2)
            reason = "breach"
        if reason == "risk_minimum":
            self.minimum_days += 1
        if reason == "cash_signal":
            self.cash_signals += 1
        flat = (self.qty * px).sum() < MIN_ORDER
        value = self.cash + (self.qty * px).sum()
        # Protect against an adverse overnight move since the decision.
        cap = max(0.0, 4 * (1 - 0.75 * self.peak / opening))
        w = np.asarray(weights, dtype=float)
        if w.sum() > cap:
            w = w * (cap / w.sum())
        if flat and w.sum() * value >= MIN_ORDER and w.max() * value < MIN_ORDER:
            w = np.eye(2)[w.argmax()] * w.sum()
        expected = flat and (w * value - self.qty * px).max() >= MIN_ORDER
        self.eligible += int(expected)
        self.rebalance(px, w, (1 + fee) * (1 + slip), (1 - fee) * (1 - slip), False)
        if flat and (self.qty * px).sum() >= MIN_ORDER:
            self.entries += 1
            self.last_entry = when
        elif expected:
            self.blocked += 1
        self.reference = px.copy()
        self.observe(bars[i:], valid[i:], when, fee, slip, delay)

    def report(self):
        return {
            **self.info(),
            "entries": self.entries,
            "stops": self.stops,
            "eligible": self.eligible,
            "blocked": self.blocked,
            "minimum_days": self.minimum_days,
            "cash_signals": self.cash_signals,
            "last_entry": self.last_entry,
            "failed": bool(self.dd >= LIMIT),
        }
