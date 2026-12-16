"""Research only. Retain the prior 76% sizing floor and a one-order reserve.

This family cannot replace or edit the prospective portfolios. Its extra order
must be affordable even if it lost all its value. No resetting past drawdown.
"""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import json
from pathlib import Path

import numpy as np

from . import lab
from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, EPOCH, START, Account
from .recovery_lab import summary
from .reentry import BULL, LIMIT, MIN_ORDER, NAMES, Managed, signals

OUT = STATE / "recovery/reserve"
# Round up to a cent so an 8% decline still leaves a nominally sellable
# order. Price gaps can still turn a position into a sub-minimum residual.
TICKET = float(np.ceil(MIN_ORDER / 0.92 * 100) / 100)


class Reserved(Managed):
    def __init__(self):
        super().__init__()
        self.reserve_entries = 0
        self.insufficient = 0
        self.days_with_signal = 0
        self.only_dust = 0

    def rebalance(self, prices, target, buy, sell, initial):
        # Recheck headroom at the execution open using only the currently
        # available quote. Never add hypothetical capital or round past risk.
        inventory = self.qty * prices
        flat = inventory.sum() < MIN_ORDER
        exposure = inventory.sum() + self.cash
        requested = target * exposure
        original = self.fills
        if flat and target.sum() > 0 and requested.max() < TICKET:
            if requested.sum() >= TICKET:
                target = np.eye(2)[target.argmax()] * target.sum()
            else:
                # The full new ticket plus buy costs can be lost while
                # keeping cash alone above the 75% lifetime threshold.
                if self.cash - TICKET * buy <= 0.75 * self.peak:
                    self.insufficient += 1
                    return
                chosen = target.argmax()
                target = np.eye(2)[chosen] * (inventory[chosen] + TICKET) / exposure
                super().rebalance(prices, target, buy, sell, True)
                self.reserve_entries += int(self.fills > original)
                return
        super().rebalance(prices, target, buy, sell, initial)

    def report(self):
        return {
            **super().report(),
            "reserve_entries": self.reserve_entries,
            "insufficient": self.insufficient,
            "signal_days": self.days_with_signal,
            "dust_days": self.only_dust,
        }


def budget(a, raw, close, expand):
    if a.dd >= LIMIT:
        return np.zeros(2), "breach"
    w = np.array(raw, dtype=float, copy=True)
    if not w.sum():
        return w, "cash_signal"
    a.days_with_signal += 1
    if expand:
        w /= w.sum()
    change = (np.diff(np.log(close[-64:]), axis=0) * w).sum(axis=1)
    sigma = max(change.std(ddof=1), change[-21:].std(ddof=1)) * np.sqrt(365)
    cap = max(0.0, 4 * (1 - 0.76 * a.peak / a.end))
    # When normal sizing has almost exhausted the 76% cushion, the smaller
    # of two budgets applies. A single fully funded re-entry, or none.
    if cap * a.end < TICKET:
        if a.end - TICKET * 1.003 <= 0.75 * a.peak:
            a.insufficient += 1
            return np.zeros(2), "risk_minimum"
        # Request a single small ticket. Make the final affordability check at
        # the open rather than using the estimated entry price to spend more.
        return np.eye(2)[w.argmax()] * (MIN_ORDER / a.end), "reserve"
    w *= min(1.0, (0.56 if expand else 0.28) / max(sigma, 1e-10), cap / w.sum())
    return w, "eligible"


def run_window(close, tape, valid, starts, first, end, writer):
    dates = [first + dt.timedelta(days=k) for k in range((end - first).days)]
    names = (*NAMES, "hold")
    accounts = {
        k: {m: Reserved() if k != "hold" else Account() for m in COSTS} for k in names
    }
    paths = {k: {m: [] for m in COSTS} for k in names}
    invested = {k: {m: [] for m in COSTS} for k in names}
    activity = {k: {m: [] for m in COSTS} for k in names}
    for date in dates:
        n = (date - START).days
        start = (date - EPOCH).days * DAY
        bars = tape[n * DAY : (n + 1) * DAY]
        ok = valid[n * DAY : (n + 1) * DAY]
        if not (ok[5] and ok[9]):
            raise ValueError("Missing execution minute")
        votes, strong = starts[n]
        for mode, (fee, slip, delay) in COSTS.items():
            h = accounts["hold"][mode]
            h.step(
                bars,
                np.array([0.5, 0.5]) if date == first else None,
                5 + delay,
                fee,
                slip,
                date == first,
            )
            for name in names:
                a = accounts[name][mode]
                prev = a.fills
                if name != "hold":
                    w, reason = budget(
                        a, votes[name], close[:n], strong and name in BULL
                    )
                    a.trade(bars, ok, start, start + 5, w, reason, mode)
                    a.only_dust += int(0 < a.end - a.cash < MIN_ORDER)
                    if a.cash < 0 or a.qty.min() < 0:
                        raise ValueError("Negative inventory")
                    if writer is not None:
                        writer.writerow(
                            [
                                date,
                                name,
                                mode,
                                int(strong),
                                reason,
                                *w,
                                a.end,
                                h.end,
                                a.dd,
                                a.cash,
                                *a.qty,
                                1 - a.cash / a.end,
                                a.fills,
                                a.entries,
                                a.reserve_entries,
                                a.insufficient,
                                a.blocked,
                            ]
                        )
                if a.fills > prev:
                    activity[name][mode].append(date)
                paths[name][mode].append(a.end)
                invested[name][mode].append(1 - a.cash / a.end)
    results = {}
    for name in names:
        results[name] = {}
        for mode, a in accounts[name].items():
            stats = a.info() if name == "hold" else a.report()
            if name != "hold":
                traded = activity[name][mode]
                stats.update(
                    last_fill=str(traded[-1]) if traded else None,
                    active_years=len({t.year for t in traded}),
                    trade_days=len(traded),
                )
            if writer is not None:
                stats = summary(
                    dates,
                    paths[name][mode],
                    paths["hold"][mode],
                    stats,
                    invested[name][mode],
                )
            results[name][mode] = stats
    return results


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "job.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tape, valid, seed = load_minutes()
        if seed != json.loads((STATE / "seed.json").read_text()):
            raise ValueError("Training inputs changed")
        ref = json.loads((OUT.parent / "latest.json").read_text())
        end = dt.date.fromisoformat(ref["through"])
        tape, valid = lab.extend(tape, valid, end)
        close = tape[DAY - 1 :: DAY, 3]
        decisions = {
            n: signals(close[:n], (START - EPOCH).days + n)
            for n in range((lab.FIRST - START).days, len(close))
        }
        tmp = OUT / "daily.tmp"
        with tmp.open("w") as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "utc",
                    "model",
                    "case",
                    "strong",
                    "rule",
                    "btc_target",
                    "eth_target",
                    "equity",
                    "hold",
                    "dd",
                    "cash",
                    "btc_units",
                    "eth_units",
                    "exposure",
                    "fills",
                    "entries",
                    "reserve_entries",
                    "insufficient",
                    "blocked",
                ]
            )
            full = run_window(close, tape, valid, decisions, lab.FIRST, end, wr)
        for mode in COSTS:
            if abs(full["hold"][mode]["end"] - ref["rows"]["hold"][mode]["end"]) > 1e-8:
                raise ValueError("Benchmark mismatch")
        for name, row in full.items():
            print(
                name,
                *[
                    f"{m} {s['net']:+.2%} DD {s['dd']:.2%} up {s['up_capture']:.1%} last trade {s.get('last_fill')} reserve {s.get('reserve_entries')}, insufficient {s.get('insufficient')}, blocked {s.get('blocked')}"
                    for m, s in row.items()
                ],
                flush=True,
            )
        trailing = run_window(
            close, tape, valid, decisions, end - dt.timedelta(days=365), end, None
        )
        tmp.replace(OUT / "daily.csv")
        data = {
            "start": str(lab.FIRST),
            "through": str(end),
            "rows": full,
            "trailing": trailing,
            "hash": digest(OUT / "daily.csv"),
            "code": digest(Path(__file__)),
            "source": ref["id"],
        }
        snapshot = OUT / f"{end}.json"
        if snapshot.exists():
            if json.loads(snapshot.read_text()) != data:
                raise ValueError("Re-entry diagnostic differs from same-day snapshot")
        else:
            write(snapshot, data, once=True)
        write(OUT / "latest.json", data)


if __name__ == "__main__":
    run()
