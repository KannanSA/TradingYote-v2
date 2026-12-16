"""Fixed-size watchlist. These post-replay hypotheses cannot win a formal trial."""

import json
import math

import numpy as np

from .archive import HERE, STATE, digest, write
from .book import CASH, COSTS, iso
from .fast_engine import BAR, NAMES, ORIGIN, Sleeve
from .fast_paper import FIRST, OUT, Trial, clock, seal, stamp
from .progress import snapshot
from .vol_target import VolPaper


class Fixed(Sleeve):
    def __init__(self, budget):
        super().__init__(False)
        self.budget = budget

    def aim(self, signal):
        return np.zeros(2) if self.dd >= 0.25 else signal * self.budget

    def rebalance(self, prices, target, buy, sell, initial):
        super().rebalance(
            prices, np.zeros(2) if self.dd >= 0.25 else target, buy, sell, initial
        )


def code():
    return {
        name: digest(HERE / name)
        for name in ["annual_vol.py", "annual_risk.py", "frozen_watch.py"]
    }


def freeze_watch(t, now_fn=clock):
    folder = t.state / "fast/fixed"
    parent = VolPaper(t)
    record = t.state / "fast/annual_vol/2026-12-15.json"
    study = json.loads(record.read_text())
    if (
        study["code"] != code()["annual_vol.py"]
        or study["sizing"] != code()["annual_risk.py"]
        or study["volatility"] != parent.code
    ):
        raise ValueError("Study source changed")
    now = now_fn()
    start = int(now // 60) + 1
    if (
        start < t.minute
        or start // 1440 != FIRST
        or start % BAR >= BAR - 6
        or start // BAR != t.minute // BAR
    ):
        raise ValueError("Launch requires an observed four-hour close")
    doc = {
        "parent": parent.id,
        "code": code(),
        "record": digest(record),
        "budgets": study["fractions"]["2026"],
        "locked": stamp(now),
        "start": start,
        "seq": t.seq,
        "anchor": t.head,
        "scope": "Descriptive paper only. All four models keep the multipliers known on launch, without January recalibration. Re-evaluate the 30-day volatility term at each new four-hour close. No drawdown floor or leverage. Stop targeting exposure on a 25% breach. No selection, formal pass, reset or promotion.",
    }
    write(folder / "lock.json", {**doc, "id": seal(doc)}, once=True)


class Watch(VolPaper):
    def __init__(self, t):
        super().__init__(t)
        self.folder = self.state / "fast/fixed"
        doc = json.loads((self.folder / "lock.json").read_text())
        key = doc.pop("id")
        source = t.state / "fast/annual_vol/2026-12-15.json"
        anchor = t.db.execute(
            "SELECT seal FROM journal WHERE seq=?", (doc["seq"],)
        ).fetchone()
        self.watch_code = code()
        if (
            not anchor
            or anchor[0] != doc["anchor"]
            or seal(doc) != key
            or doc["parent"] != self.id
            or doc["code"] != self.watch_code
            or doc["record"] != digest(source)
            or doc["budgets"] != json.loads(source.read_text())["fractions"]["2026"]
        ):
            raise ValueError("Watchlist seal changed")
        self.start = self.minute = doc["start"]
        self.launched = doc["locked"]
        self.cursor = doc["seq"]
        self.head = self.id = key
        self.budgets = doc["budgets"]
        if not all(math.isfinite(v) and 0 < v <= 1 for v in self.budgets.values()):
            raise ValueError("Invalid allocation")
        # Restore only the additional completed closes present at enrollment.
        for block in range(ORIGIN + len(self.close) + 1, self.start // BAR + 1):
            minute = block * BAR - 1
            row = t.db.execute(
                "SELECT minute,payload FROM journal WHERE kind='candles' AND seq<=? AND minute<=? ORDER BY seq DESC LIMIT 1",
                (self.cursor, minute),
            ).fetchone()
            if row is None:
                raise ValueError("Training close unavailable")
            bars = np.frombuffer(row[1], dtype="<f8").reshape(-1, 4, 2)
            self.close = np.vstack((self.close, bars[minute - row[0], 3]))
        self.chart = [[iso(self.start), CASH, *[CASH] * len(NAMES)]]
        self.books = {
            "guarded": {
                name: {m: Fixed(self.budgets[name]) for m in COSTS} for name in NAMES
            }
        }

    def settle(self):
        self.days = max(0, self.minute // 1440 - FIRST - 1)
        for name, arms in self.books["guarded"].items():
            self.paths[name].append(
                [[a.end, self.hold[m].end] for m, a in arms.items()]
            )

    def sync(self, t, now_fn=clock, readonly=False):
        if code() != self.watch_code:
            raise ValueError("Watchlist changed")
        return super().sync(t, now_fn, readonly)

    def summary(self):
        d = super().summary()
        d.update(descriptive=True, review_date=None, budgets=self.budgets)
        return d


if __name__ == "__main__":
    t = Trial(STATE)
    freeze_watch(t)
    w = Watch(t)
    w.sync(t)
    data = snapshot(w)
    write(OUT / "fixed/paper.json", data)
    t.db.close()
    print("Secondary study", w.id, w.launched, w.budgets)
