"""A single independently sealed prospective re-entry candidate.

Consume only the primary recorder's closed candles. No orders, portfolio
inputs or settings are sent back to the original trial.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np

from .archive import HERE, STATE, digest, write
from .book import COSTS, DAY, END, Account, iso, matrix
from .reentry import CANDIDATE, Managed, signals, sized
from .review import _lower_bounds, review
from .trial import FIRST, Trial, clock, encode, fingerprint, stamp

PARTS = ("reentry.py", "breakout.py", "bull_ml.py", "recovery.json", "shadow.py")


def key(data):
    return hashlib.sha256(encode(data)).hexdigest()


def identity(state):
    return {
        "baseline": fingerprint(state),
        "extra": {n: digest(HERE / n) for n in PARTS},
    }


def freeze(t, now_fn=clock):
    path = t.state / "recovery/lock.json"
    if path.exists():
        raise FileExistsError("Do not replace a prospective record")
    rules = json.loads((HERE / "recovery.json").read_text())
    fp = identity(t.state)
    now = now_fn()
    start = int(now // 60) + 1
    if start // DAY != FIRST or start % DAY >= DAY - 10 or start < t.minute:
        raise ValueError("Ineligible launch timestamp")
    record = {
        "source": t.id,
        "seal": t.head,
        "seq": t.seq,
        "start": start,
        "locked": stamp(now),
        "fingerprint": fp,
        "rules": rules,
    }
    write(path, {**record, "id": key(record)}, once=True)
    print("Recovery study locked", key(record), record["locked"])


def assess(equity, drawdowns, missed):
    result = review(equity, drawdowns, missed)
    if result is None:
        return None
    result["alpha"] /= 2
    order = int(np.floor((result["draws"] + 1) * result["alpha"]))
    result["lower_order"] = order
    result["resolved"] = order >= 1
    lower = None
    if order:
        changes = np.diff(np.log(equity[1:]), axis=0)
        lower = _lower_bounds(changes[:, :, 0] - changes[:, :, 1], order)
    for i, mode in enumerate(COSTS):
        v = float(lower[i]) if lower is not None else None
        result[mode]["mean_log_excess_lower"] = v
        result[mode]["passed"] = result[mode]["passed"] and v is not None and v > 0
    result["passed"] = result["coverage_ok"] and all(result[m]["passed"] for m in COSTS)
    return result


class Shadow:
    def __init__(self, t):
        self.state = t.state
        self.out = t.state / "recovery"
        doc = json.loads((self.out / "lock.json").read_text())
        self.id = doc.pop("id")
        self.fp = identity(t.state)
        anchor = t.db.execute(
            "SELECT seal FROM journal WHERE seq=?", (doc["seq"],)
        ).fetchone()
        if (
            key(doc) != self.id
            or t.id != doc["source"]
            or self.fp != doc["fingerprint"]
            or not anchor
            or anchor[0] != doc["seal"]
        ):
            raise ValueError("Recovery lock, dependencies or candle source changed")
        self.launch = doc["locked"]
        self.head = self.id
        self.cursor = doc["seq"]
        self.start = self.minute = doc["start"]
        self.close = np.asarray(
            json.loads((self.state / "seed.json").read_text())["close"]
        )
        self.day = FIRST
        self.books = {k: {"strategy": Managed(), "hold": Account()} for k in COSTS}
        self.path = [matrix(self.books, "end")]
        self.missed = 0
        self.plan = None
        self.result = None

    def decide(self, now_fn, readonly):
        file = self.out / "plans" / f"{self.day}.json"
        votes, strong = signals(self.close, self.day)
        weights = {}
        reasons = {}
        for mode, arm in self.books.items():
            w, why = sized(votes[CANDIDATE], self.close, arm["strategy"], strong)
            weights[mode] = w.tolist()
            reasons[mode] = why
        record = {
            "previous": self.head,
            "day": self.day,
            "strong": strong,
            "weights": weights,
            "reasons": reasons,
            "votes": {k: v.tolist() for k, v in votes.items()},
            "prior_days": hashlib.sha256(self.close.tobytes()).hexdigest(),
        }
        if file.exists():
            stored = json.loads(file.read_text())
            now = stored["time"]
        else:
            if readonly:
                raise ValueError("Missing committed recovery plan")
            stored = None
            now = now_fn()
        start = self.day * DAY
        minute = int(now // 60)
        if minute < start or (self.day == FIRST and minute < self.start - 1):
            raise ValueError("Clock before decision")
        entry = max(start + 5, minute + 2)
        if entry + 4 >= start + DAY:
            if self.day == FIRST:
                raise ValueError("Launch missed")
            entry = None
            self.missed += 1
        record.update(time=now, committed=stamp(now), entry=entry)
        if stored is None:
            write(file, record, once=True)
        elif stored != record:
            raise ValueError("A committed recovery decision differs")
        self.head = key(record)
        self.plan = record

    def apply(self, bars):
        start = self.minute
        if (
            self.plan is None
            or not len(bars)
            or start + len(bars) > (self.day + 1) * DAY
        ):
            raise ValueError("Unexpected source minutes")
        ok = np.ones(len(bars), dtype=bool)
        entry = self.plan["entry"]
        for mode, (fee, slip, extra) in COSTS.items():
            a = self.books[mode]
            a["strategy"].trade(
                bars,
                ok,
                start,
                entry,
                self.plan["weights"][mode],
                self.plan["reasons"][mode],
                mode,
            )
            buy = self.day == FIRST and start <= entry + extra < start + len(bars)
            a["hold"].step(
                bars,
                np.array([0.5, 0.5]) if buy else None,
                entry + extra - start if buy else 0,
                fee,
                slip,
                buy,
            )
        self.minute += len(bars)
        if self.minute == (self.day + 1) * DAY:
            self.path.append(matrix(self.books, "end"))
            self.close = np.vstack((self.close, bars[-1, 3]))
            self.day += 1
            self.plan = None
            if (len(self.path) - 2) % 365 == 0 and len(self.path) > 2:
                self.result = assess(
                    np.asarray(self.path), matrix(self.books, "dd"), self.missed
                )

    def sync(self, t, now_fn=clock, readonly=False):
        if identity(self.state) != self.fp or self.cursor > t.seq:
            raise ValueError("Recovery inputs or source changed")
        if self.plan is None:
            self.decide(now_fn, readonly)
        query = "SELECT seq,minute,payload FROM journal WHERE seq>? AND seq<=? AND kind='candles' ORDER BY seq"
        for _, begin, data in t.db.execute(query, (self.cursor, t.seq)):
            bars = np.frombuffer(data, dtype="<f8").reshape(-1, 4, 2)
            if begin + len(bars) <= self.start:
                continue
            if max(begin, self.start) != self.minute:
                raise ValueError("Recovery candle gap")
            self.apply(bars[self.minute - begin :])
            if self.plan is None:
                self.decide(now_fn, readonly)
        if self.minute != max(t.minute, self.start):
            raise ValueError("Recovery cursor mismatch")
        self.cursor = t.seq
        return self.summary()

    def summary(self):
        days = max(0, len(self.path) - 2)
        return {
            "id": self.id,
            "seal": self.head,
            "launched": self.launch,
            "through": iso(self.minute),
            "minutes": self.minute - self.start,
            "days": days,
            "missed": self.missed,
            "plan": self.plan,
            "review": self.result,
            "next_review": str(END + dt.timedelta(days=1 + (days // 365 + 1) * 365)),
            "books": {
                m: {"strategy": b["strategy"].report(), "hold": b["hold"].info()}
                for m, b in self.books.items()
            },
        }


if __name__ == "__main__":
    import sys

    t = Trial(STATE)
    if sys.argv[1:] == ["freeze"]:
        freeze(t)
        d = Shadow(t).sync(t)
        write(STATE / "recovery/forward.json", d)
        print(d["plan"])
    else:
        d = Shadow(t).sync(t, readonly=True)
        print(
            "Reproduced recovery decisions and account values through",
            d["through"],
            d["seal"],
        )
