"""Prospective journal. The forecast precedes its first eligible minute."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import sqlite3
import time
import urllib.parse
import urllib.request

import numpy as np
import scipy
import sklearn

from .archive import HERE, STATE, digest, write
from .book import (
    CASH,
    COSTS,
    DAY,
    END,
    EPOCH,
    PAIRS,
    accounts,
    info,
    iso,
    matrix,
    predict,
)
from .review import review

API = "https://api.binance.com/api/v3/"
FILES = [
    "protocol.json",
    "book.py",
    "forest.py",
    "trend.py",
    "rotation.py",
    "review.py",
    "trial.py",
    "archive.py",
]
FIRST = (END - EPOCH).days


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def fingerprint(state=STATE):
    return {
        "files": {n: digest(HERE / n) for n in FILES},
        "seed": digest(state / "seed.json"),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
    }


def stamp(t):
    return dt.datetime.fromtimestamp(t, dt.UTC).isoformat(timespec="milliseconds")


def api(path):
    with urllib.request.urlopen(API + path, timeout=12) as resp:
        return json.load(resp)


def clock():
    t = api("time")["serverTime"] / 1000
    if abs(t - time.time()) > 10:
        raise RuntimeError("Local and market clocks disagree")
    return t


def candles(start, stop):
    if not 0 < stop - start <= 1000:
        raise ValueError("Minute range")
    out = np.empty((stop - start, 4, 2), dtype="<f8")
    for j, pair in enumerate(PAIRS):
        q = urllib.parse.urlencode(
            {
                "symbol": pair,
                "interval": "1m",
                "startTime": start * 60000,
                "endTime": stop * 60000 - 1,
                "limit": 1000,
            }
        )
        rows = api("klines?" + q)
        if len(rows) != len(out):
            raise ValueError(
                "Waiting for contiguous closed minutes on "
                + pair
                + " from "
                + iso(start)
            )
        for i, r in enumerate(rows):
            t = (start + i) * 60000
            op, hi, lo, cl = map(float, r[1:5])
            if (
                r[0] != t
                or r[6] != t + 59999
                or int(r[8]) < 1
                or float(r[5]) <= 0
                or not (0 < lo <= op <= hi and lo <= cl <= hi)
            ):
                raise ValueError("Invalid market minute " + pair + " " + iso(start + i))
            out[i, :, j] = op, hi, lo, cl
    if not np.isfinite(out).all():
        raise ValueError("Non-finite market data")
    return out


def initialize(state=STATE):
    lock = state / "lock.json"
    if lock.exists() or (state / "journal.sqlite").exists():
        raise FileExistsError("An existing run cannot be replaced")
    fp = fingerprint(state)
    now = clock()
    if int(now // 86400) != FIRST or int(now // 60) % DAY >= DAY - 10:
        raise ValueError("This seed is for the Dec 15 trial. Resume the saved trial.")
    doc = dict(
        locked=stamp(now),
        start=int(now // 60) + 1,
        protocol=json.loads((HERE / "protocol.json").read_text()),
        **fp,
    )
    doc["id"] = hashlib.sha256(encode(doc)).hexdigest()
    write(lock, doc, once=True)
    with sqlite3.connect(state / "journal.sqlite") as db:
        db.executescript("""
        CREATE TABLE journal (seq INTEGER PRIMARY KEY, kind TEXT, minute INTEGER, payload BLOB, seal TEXT);
        CREATE TRIGGER immutable BEFORE UPDATE ON journal BEGIN SELECT RAISE(ABORT, 'append only'); END;
        CREATE TRIGGER keep BEFORE DELETE ON journal BEGIN SELECT RAISE(ABORT, 'append only'); END;
        """)
    print("Locked", doc["locked"], doc["id"], flush=True)


def seal(previous, seq, kind, minute, data):
    return hashlib.sha256(encode([previous, seq, kind, minute]) + data).hexdigest()


class Trial:
    def __init__(self, state=STATE):
        self.state = state
        doc = json.loads((state / "lock.json").read_text())
        self.id = doc.pop("id")
        if hashlib.sha256(encode(doc)).hexdigest() != self.id:
            raise ValueError("Protocol seal mismatch")
        self.fp = fingerprint(state)
        if any(doc[k] != v for k, v in self.fp.items()):
            raise ValueError(
                "Code, environment or training seed changed. Trial suspended."
            )
        self.minute = self.start = doc["start"]
        self.launched = doc["locked"]
        self.day = FIRST
        self.close = np.asarray(json.loads((state / "seed.json").read_text())["close"])
        self.books = accounts()
        self.equity = [matrix(self.books, "end")]
        self.missed = 0
        self.series = [[iso(self.start), CASH, CASH]]
        self.intraday = []
        self.result = None
        self.last = None
        self.current = None
        self.seq = 0
        self.head = self.id
        self.db = sqlite3.connect(
            (state / "journal.sqlite").as_uri() + "?mode=rw", uri=True
        )
        self.db.execute("PRAGMA synchronous=FULL")
        anchor = state / "checkpoint.json"
        if anchor.exists():
            last = json.loads(anchor.read_text())
            pinned = self.db.execute(
                "SELECT seal FROM journal WHERE seq=?", (last["events"],)
            ).fetchone()
            if not pinned or pinned[0] != last["seal"]:
                raise ValueError(
                    "Journal shorter than or inconsistent with last checkpoint"
                )
        for record in self.db.execute("SELECT * FROM journal ORDER BY seq"):
            self.apply(*record, replay=True)

    @property
    def passed(self):
        return bool(self.result and self.result["passed"])

    def put(self, kind, data):
        seq = self.seq + 1
        code = seal(self.head, seq, kind, self.minute, data)
        record = (seq, kind, self.minute, data, code)
        with self.db:
            self.db.execute("INSERT INTO journal VALUES(?,?,?,?,?)", record)
        self.apply(*record, replay=False)

    def apply(self, seq, kind, minute, data, code, replay):
        if (
            self.passed
            or minute != self.minute
            or seq != self.seq + 1
            or seal(self.head, seq, kind, minute, data) != code
        ):
            raise ValueError("Broken journal sequence or hash")
        if kind == "signal":
            record = json.loads(data)
            if self.current is not None or record["day"] != self.day:
                raise ValueError("Duplicate decision")
            if record["entry_min"] is not None:
                boundary = self.day * DAY
                if not (
                    boundary <= record["time"] // 60 < record["entry_min"] - 1
                    and boundary + 5 <= record["entry_min"] < boundary + DAY - 4
                ):
                    raise ValueError("Uncommitted or late entry")
                if replay:
                    expected = predict(self.close, self.day, self.books)
                    if any(record[k] != v for k, v in expected.items()):
                        raise ValueError("Forecast replay differs")
                self.last = record
            else:
                if self.day == FIRST:
                    raise ValueError("Missing initial decision")
                self.missed += 1
            self.current = record
        elif kind == "candles":
            if self.current is None:
                raise ValueError("No committed action")
            bars = np.frombuffer(data, dtype="<f8").reshape(-1, 4, 2)
            if not len(bars) or self.minute + len(bars) > (self.day + 1) * DAY:
                raise ValueError("Invalid minute chunk")
            for name, (fee, slip, delay) in COSTS.items():
                t = self.current["entry_min"]
                active = t is not None and minute <= t + delay < minute + len(bars)
                for label, acct in self.books[name].items():
                    weights = (
                        self.current.get("weights")
                        if label == "strategy"
                        else ([0.5, 0.5] if self.day == FIRST else None)
                    )
                    acct.step(
                        bars,
                        np.asarray(weights) if active and weights is not None else None,
                        t + delay - minute if active else 0,
                        fee,
                        slip,
                        self.day == FIRST,
                    )
            self.minute += len(bars)
            if self.minute == (self.day + 1) * DAY:
                self.close = np.vstack((self.close, bars[-1, 3]))
                self.equity.append(matrix(self.books, "end"))
                self.series.append([iso(self.minute), *self.equity[-1][0].tolist()])
                self.intraday.clear()
                self.day += 1
                self.current = None
                check = review(
                    np.asarray(self.equity), matrix(self.books, "dd"), self.missed
                )
                if check is not None:
                    self.result = check
            elif self.day == FIRST:
                self.intraday.append(
                    [iso(self.minute), *matrix(self.books, "end")[0].tolist()]
                )
        else:
            raise ValueError("Unknown journal event")
        self.seq = seq
        self.head = code

    def commit(self, now_fn=clock):
        signal = predict(self.close, self.day, self.books)
        now = now_fn()
        minute = int(now // 60)
        start = self.day * DAY
        if minute < start:
            raise ValueError("Market clock behind journal")
        entry = max(start + 5, minute + 2)
        common = {"day": self.day, "time": now, "committed": stamp(now)}
        if entry + 4 >= (self.day + 1) * DAY:
            if self.day == FIRST:
                raise ValueError("Missed launch")
            self.put("signal", encode(dict(entry_min=None, **common)))
        else:
            self.put(
                "signal",
                encode(dict(entry=iso(entry), entry_min=entry, **signal, **common)),
            )

    def tick(self, now_fn=clock, fetch=candles):
        if fingerprint(self.state) != self.fp:
            raise ValueError("Trial files changed. Trial suspended.")
        now = now_fn()
        while not self.passed:
            if self.current is None:
                self.commit(now_fn)
            stop = min(int(now // 60), self.minute + 1000, (self.day + 1) * DAY)
            if stop <= self.minute:
                break
            bars = fetch(self.minute, stop)
            if bars.shape != (stop - self.minute, 4, 2):
                raise ValueError("Incomplete candles")
            self.put("candles", bars.astype("<f8", copy=False).tobytes())

    def summary(self):
        days = max(0, self.day - FIRST - 1)
        due = END + dt.timedelta(days=1 + (days // 365 + 1) * 365)
        points = self.series + self.intraday
        if self.day > FIRST and self.minute % DAY:
            points.append([iso(self.minute), *matrix(self.books, "end")[0].tolist()])
        return {
            "id": self.id,
            "launched": self.launched,
            "through": iso(self.minute),
            "days": days,
            "minutes": self.minute - self.start,
            "next_review": str(due),
            "missed": self.missed,
            "signal": self.last,
            "accounts": info(self.books),
            "series": points,
            "review": self.result,
            "seal": self.head,
            "events": self.seq,
        }
