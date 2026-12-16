"""Append-only four-hour signal records paired to the existing local recorder."""

from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np

from .archive import HERE, STATE, digest, load_minutes, write
from .book import CASH, COSTS, DAY, END, iso
from .fast_engine import (
    BAR,
    NAMES,
    ORIGIN,
    benchmark,
    forecasts,
    portfolios,
    step,
    targets,
)
from .review import _lower_bounds, review
from .trial import FIRST, Trial, candles, clock, encode, fingerprint, stamp

PARTS = (
    "fast.json",
    "fast_engine.py",
    "fast_paper.py",
    "fast_trend.py",
    "fast_rotation.py",
    "fast_ml.py",
    "reentry.py",
)
OUT = STATE / "fast"


def seal(data):
    return hashlib.sha256(encode(data)).hexdigest()


def identity(state):
    return {
        "control": fingerprint(state),
        "extra": {p: digest(HERE / p) for p in PARTS},
        "seed": digest(state / "fast/seed4h.npy"),
    }


def build():
    if (OUT / "lock.json").exists():
        raise FileExistsError("Existing run")
    tape, _valid, seed = load_minutes()
    if seed != json.loads((STATE / "seed.json").read_text()):
        raise ValueError("Daily and four-hour sources differ")
    mid = FIRST * DAY
    cutoff = int(clock() // 60) // BAR * BAR
    end = mid
    close = tape[BAR * 2 - 1 :: BAR, 3].copy()
    while end < cutoff:
        stop = min(end + 4 * BAR, cutoff)
        batch = candles(end, stop)
        close = np.vstack((close, batch[BAR - 1 :: BAR, 3]))
        end = stop
    if len(close) + ORIGIN != cutoff // BAR or not np.isfinite(close).all():
        raise ValueError("Missing training row")
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "seed4h.npy", close, allow_pickle=False)
    print(len(close), "past closes through", iso(cutoff), "exclusive")


def freeze(t, now_fn=clock):
    folder = t.state / "fast"
    file = folder / "lock.json"
    if file.exists():
        raise FileExistsError("This trial cannot be replaced")
    seed = np.load(folder / "seed4h.npy", allow_pickle=False)
    now = now_fn()
    start = int(now // 60) + 1
    if (
        start // BAR != ORIGIN + len(seed)
        or start < t.minute
        or start % BAR >= BAR - 5
        or start // DAY != FIRST
    ):
        raise ValueError("Training cutoff/launch mismatch")
    doc = {
        "source": t.id,
        "seq": t.seq,
        "anchor": t.head,
        "locked": stamp(now),
        "start": start,
        "fp": identity(t.state),
        "rules": json.loads((HERE / "fast.json").read_text()),
    }
    write(file, {**doc, "id": seal(doc)}, once=True)
    print("Four-hour lock", doc["locked"], seal(doc))


def assess(path, dd, missed):
    days = len(path) - 2
    if days <= 0 or days % 365:
        return None
    path = np.asarray(path)
    report = review(path, dd, 0)
    report.update(
        missed_blocks=missed,
        coverage=1 - missed / (days * 6),
        coverage_ok=20 * missed <= days * 6,
    )
    del report["missed"]
    # Six tests so far, two cost cases per test, scheduled reviews only.
    report["alpha"] /= len(NAMES) + 2
    order = int(np.floor((report["draws"] + 1) * report["alpha"]))
    report["lower_order"] = order
    report["resolved"] = order > 0
    changes = np.diff(np.log(path[1:]), axis=0)
    lower = _lower_bounds(changes[:, :, 0] - changes[:, :, 1], order) if order else None
    for i, m in enumerate(COSTS):
        v = float(lower[i]) if order else None
        report[m]["mean_log_excess_lower"] = v
        report[m]["passed"] = report[m]["passed"] and v is not None and v > 0
    report["passed"] = report["coverage_ok"] and all(report[m]["passed"] for m in COSTS)
    return report


class Paper:
    def __init__(self, t):
        self.state = t.state
        self.folder = t.state / "fast"
        doc = json.loads((self.folder / "lock.json").read_text())
        self.id = doc.pop("id")
        self.fp = identity(self.state)
        anchor = t.db.execute(
            "SELECT seal FROM journal WHERE seq=?", (doc["seq"],)
        ).fetchone()
        if (
            seal(doc) != self.id
            or doc["source"] != t.id
            or self.fp != doc["fp"]
            or not anchor
            or anchor[0] != doc["anchor"]
        ):
            raise ValueError("Four-hour seal or environment changed")
        self.head = self.id
        self.launched = doc["locked"]
        self.minute = self.start = doc["start"]
        self.cursor = doc["seq"]
        self.close = np.load(self.folder / "seed4h.npy", allow_pickle=False)
        self.hold = benchmark()
        self.books = portfolios(["guarded"])
        self.plan = None
        self.count = 0
        self.missed = 0
        self.days = 0
        self.paths = {name: [np.full((2, 2), CASH)] for name in NAMES}
        self.checks = {}
        self.chart = [[iso(self.start), CASH, *[CASH] * len(NAMES)]]
        self.cache = None

    def decide(self, now_fn, readonly):
        block = self.minute // BAR
        if block != ORIGIN + len(self.close):
            raise ValueError("Forecast cutoff shifted")
        path = self.folder / "plans" / f"{block}.json"
        if self.cache is not None:
            raw, filtered = self.cache[block]
        else:
            signals = forecasts(self.close)
            raw, filtered = signals["full"][-1], signals["guarded"][-1]
        aim = targets(self.books, {"guarded": filtered})
        plan = {
            "prev": self.head,
            "boundary": block * BAR,
            "prices": hashlib.sha256(self.close.tobytes()).hexdigest(),
            "desired": raw.tolist(),
            "filters": filtered.tolist(),
            "weights": aim,
        }
        saved = None
        if path.exists():
            saved = json.loads(path.read_text())
            now = saved["time"]
        else:
            if readonly:
                raise ValueError("Missing committed decision")
            now = now_fn()
        m = int(now // 60)
        if m < self.minute - (1 if self.count == 0 else 0):
            raise ValueError("Clock behind observed closes")
        entry = max(block * BAR + 5, m + 2)
        if entry + 4 >= (block + 1) * BAR:
            if not self.count:
                raise ValueError("Missed first entry")
            entry = None
            if block // 6 > FIRST:
                self.missed += 1
        plan.update(time=now, committed=stamp(now), entry=entry)
        if saved is None:
            write(path, plan, once=True)
        elif plan != saved:
            raise ValueError("Replayed decision does not match original")
        self.plan = plan
        self.head = seal(plan)
        self.count += 1

    def settle(self):
        self.days = max(0, self.minute // DAY - FIRST - 1)
        for name, arms in self.books["guarded"].items():
            path = self.paths[name]
            path.append([[a.end, self.hold[k].end] for k, a in arms.items()])
            if self.days and self.days % 365 == 0:
                dd = np.array([[a.dd, self.hold[k].dd] for k, a in arms.items()])
                self.checks[name] = assess(path, dd, self.missed)

    def point(self):
        return [
            iso(self.minute),
            self.hold["base"].end,
            *[v["base"].end for v in self.books["guarded"].values()],
        ]

    def consume(self, bars, now_fn, readonly):
        while len(bars):
            n = min(len(bars), BAR - self.minute % BAR)
            seg = bars[:n]
            step(
                self.books,
                self.hold,
                seg,
                np.ones(n, bool),
                self.minute,
                self.plan["entry"],
                self.count == 1,
                self.plan["weights"],
            )
            self.minute += n
            bars = bars[n:]
            if self.minute % BAR == 0:
                self.close = np.vstack((self.close, seg[-1, 3]))
                if self.minute % DAY == 0:
                    self.settle()
                self.chart.append(self.point())
                self.decide(now_fn, readonly)

    def sync(self, t, now_fn=clock, readonly=False):
        if identity(self.state) != self.fp or self.cursor > t.seq:
            raise ValueError("Changed code, data or journal")
        if self.plan is None:
            self.decide(now_fn, readonly)
        sql = "SELECT minute,payload FROM journal WHERE seq>? AND seq<=? AND kind='candles' ORDER BY seq"
        # Reconstruct all missed periods in chronological order. The memoized
        # signal arrays are causal by construction and checked against prefixes.
        rows = t.db.execute(sql, (self.cursor, t.seq)).fetchall()
        if t.minute - self.minute > BAR:
            ends = [
                np.frombuffer(blob, dtype="<f8").reshape(-1, 4, 2)[
                    (max(begin, self.start) // BAR + 1) * BAR - 1 - begin :: BAR, 3
                ]
                for begin, blob in rows
                if begin + len(blob) // 64 > self.start
            ]
            tail = np.vstack(ends)
            prices = np.vstack((self.close, tail))
            sig = forecasts(prices)
            self.cache = {
                ORIGIN + i + 1: (sig["full"][i], sig["guarded"][i])
                for i in range(len(self.close), len(prices))
            }
        for begin, blob in rows:
            bars = np.frombuffer(blob, dtype="<f8").reshape(-1, 4, 2)
            if begin + len(bars) <= self.start:
                continue
            if max(self.start, begin) != self.minute:
                raise ValueError("Gap in source minutes")
            self.consume(bars[self.minute - begin :], now_fn, readonly)
        self.cache = None
        if self.minute != max(t.minute, self.start):
            raise ValueError("Source and portfolios out of sync")
        self.cursor = t.seq
        return self.summary()

    def summary(self):
        points = list(self.chart)
        if points[-1][0] != iso(self.minute):
            points.append(self.point())
        stride = max(1, len(points) // 600)
        return {
            "id": self.id,
            "seal": self.head,
            "launch": self.launched,
            "through": iso(self.minute),
            "minutes": self.minute - self.start,
            "days": self.days,
            "missed": self.missed,
            "count": self.count,
            "plan": self.plan,
            "reviews": self.checks,
            "review_date": str(
                END + dt.timedelta(days=1 + (1 + self.days // 365) * 365)
            ),
            "series": points[:-1:stride] + [points[-1]],
            "rows": {
                n: {m: a.report() for m, a in arms.items()}
                for n, arms in self.books["guarded"].items()
            },
            "hold": {m: a.info() for m, a in self.hold.items()},
        }


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["seed"]:
        build()
    elif sys.argv[1:] == ["freeze"]:
        t = Trial(STATE)
        freeze(t)
        data = Paper(t).sync(t)
        write(OUT / "paper.json", data)
        print(data["plan"])
    else:
        t = Trial(STATE)
        result = Paper(t).sync(t, readonly=True)
        print(result["through"], result["seal"])
