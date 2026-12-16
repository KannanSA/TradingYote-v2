"""Fixed comparison using rolling market risk rather than trend strength for sizing."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta

import numpy as np

from .archive import HERE, STATE, digest, write
from .book import CASH, COSTS, END, iso
from .fast_engine import BAR, NAMES, ORIGIN, TICKET, Sleeve, forecasts, targets
from .fast_paper import FIRST, OUT, Paper, Trial, clock, seal, stamp
from .review import _lower_bounds, review

RULES = {
    "inputs": "Same four raw signals and paired benchmark. Never select or swap signals.",
    "sizing": "25% annual volatility budget. Divide by the trailing 30 days of realized 4-hour log volatility of the current basket. Never leverage. Limit to 4x the distance above 76% of lifetime peak. Allow at most a fully funded residual order when below the minimum. No 200-day veto, trailing stop or mandatory cooldown. Breach at 25% fails permanently.",
    "review": "Same checkpoints and coverage as wave one. Report stricter joint bounds across ten predeclared portfolios including both earlier daily trials. Stop no earlier than a scheduled annual checkpoint. Existing lock remains unchanged.",
    "status": "Secondary research conceived after seeing the historical risks of wave one. Evaluate with fresh future price records only.",
}


def size(raw, closes):
    if len(closes) < 181:
        raise ValueError("Need thirty full days of prices")
    r = np.diff(np.log(closes[-181:]), axis=0)
    out = []
    for w in np.asarray(raw):
        vol = float((r * w).sum(1).std(ddof=1) * np.sqrt(365 * 6))
        out.append(w * min(1.0, 0.25 / max(vol, 1e-12)))
    return np.asarray(out)


class Risk(Sleeve):
    def __init__(self):
        super().__init__(False)

    def aim(self, signal):
        if self.dd >= 0.25 or np.sum(signal) == 0:
            return np.zeros(2)
        cap = 4 * max(0.0, 1 - 0.76 * self.peak / self.end)
        target = signal * min(1.0, cap / np.sum(signal))
        if target.sum() * self.end < TICKET:
            target = np.zeros(2)
            if self.cash - TICKET * 1.003 > 0.75 * self.peak:
                target[np.argmax(signal)] = TICKET / self.end
        elif target.max() * self.end < 5:
            target = np.eye(2)[target.argmax()] * target.sum()
        return target

    def rebalance(self, prices, target, buy, sell, initial):
        inventory = self.qty * prices
        equity = self.cash + float(inventory.sum()) * sell
        amount = target.sum()
        if amount > 0:
            cap = 4 * max(0.0, 1 - 0.76 * self.peak / equity)
            if self.dd >= 0.25:
                target = np.zeros(2)
            elif cap * equity >= TICKET:
                target = target * min(1.0, cap / amount)
            elif inventory.sum() < 5 and self.cash - TICKET * buy > 0.75 * self.peak:
                target = np.eye(2)[target.argmax()] * (
                    TICKET / (self.cash + float(inventory.sum()))
                )
            else:
                target = np.zeros(2)
        super().rebalance(prices, target, buy, sell, initial)


def risk_books():
    return {name: {m: Risk() for m in COSTS} for name in NAMES}


def enroll(t, now_fn=clock):
    folder = t.state / "fast/vol"
    parent = Paper(t)
    now = now_fn()
    start = int(now // 60) + 1
    if (
        start // BAR != len(parent.close) + ORIGIN
        or start % BAR >= BAR - 5
        or start < t.minute
    ):
        raise ValueError("Need an aligned seed")
    doc = {
        "control": parent.id,
        "start": start,
        "locked": stamp(now),
        "seq": t.seq,
        "anchor": t.head,
        "rules": RULES,
        "code": digest(HERE / "vol_target.py"),
    }
    write(folder / "lock.json", {**doc, "id": seal(doc)}, once=True)


class VolPaper(Paper):
    def __init__(self, t):
        super().__init__(t)
        self.folder = self.folder / "vol"
        doc = json.loads((self.folder / "lock.json").read_text())
        key = doc.pop("id")
        anchor = t.db.execute(
            "SELECT seal FROM journal WHERE seq=?", (doc["seq"],)
        ).fetchone()
        self.code = digest(HERE / "vol_target.py")
        if (
            doc["control"] != self.id
            or seal(doc) != key
            or doc["code"] != self.code
            or not anchor
            or anchor[0] != doc["anchor"]
        ):
            raise ValueError("Volatility sizing seal changed")
        self.start = self.minute = doc["start"]
        self.launched = doc["locked"]
        self.cursor = doc["seq"]
        self.head = self.id = key
        self.chart = [[iso(self.start), CASH, *[CASH] * len(NAMES)]]
        self.books = {"guarded": risk_books()}

    def decide(self, now_fn, readonly):
        block = self.minute // BAR
        if (
            ORIGIN + len(self.close) != block
            or digest(HERE / "vol_target.py") != self.code
        ):
            raise ValueError("Model or input cutoff mismatch")
        file = self.folder / "plans" / f"{block}.json"
        raw = (
            self.cache[block][0]
            if self.cache is not None
            else forecasts(self.close)["full"][-1]
        )
        scaled = size(raw, self.close)
        aim = targets(self.books, {"guarded": scaled})
        doc = {
            "prev": self.head,
            "boundary": block * BAR,
            "prices": hashlib.sha256(self.close.tobytes()).hexdigest(),
            "desired": raw.tolist(),
            "filters": scaled.tolist(),
            "weights": aim,
        }
        saved = None
        if file.exists():
            saved = json.loads(file.read_text())
            now = saved["time"]
        elif readonly:
            raise ValueError("Missing decision")
        else:
            now = now_fn()
        m = int(now // 60)
        if m < self.minute - (1 if self.count == 0 else 0):
            raise ValueError("Future prices")
        entry = max(block * BAR + 5, m + 2)
        if entry + 4 >= (block + 1) * BAR:
            if not self.count:
                raise ValueError("Missed first entry")
            entry = None
            if block // 6 > FIRST:
                self.missed += 1
        doc.update(time=now, committed=stamp(now), entry=entry)
        if saved is None:
            write(file, doc, once=True)
        elif saved != doc:
            raise ValueError("Modified plan")
        self.plan = doc
        self.head = seal(doc)
        self.count += 1

    def sync(self, t, now_fn=clock, readonly=False):
        if self.code != digest(HERE / "vol_target.py"):
            raise ValueError("Sizing rule changed")
        return super().sync(t, now_fn, readonly)


def joint_review(levels, drawdowns, missed):
    base = review(levels, drawdowns, 0)
    if base is None:
        return None
    base["alpha"] /= 10
    n = base["full_days"] * 6
    base.update(
        coverage=1 - missed / n, coverage_ok=20 * missed <= n, missed_blocks=missed
    )
    del base["missed"]
    order = int((base["draws"] + 1) * base["alpha"])
    changes = np.diff(np.log(levels[1:]), axis=0)
    lower = _lower_bounds(changes[:, :, 0] - changes[:, :, 1], order) if order else None
    base.update(lower_order=order, resolved=bool(order))
    for j, m in enumerate(COSTS):
        v = float(lower[j]) if order else None
        base[m]["mean_log_excess_lower"] = v
        base[m]["passed"] = base[m]["passed"] and v is not None and v > 0
    base["passed"] = base["coverage_ok"] and all(base[k]["passed"] for k in COSTS)
    return base


def public(p):
    d = p.summary()
    # Do not display a less stringent provisional pass from either wave.
    if d["reviews"]:
        corrected = {}
        for k, old in d["reviews"].items():
            days = old["full_days"]
            dd = [[old[m]["max_dd"], old[m]["hold_max_dd"]] for m in COSTS]
            corrected[k] = joint_review(
                np.asarray(p.paths[k][: days + 2]), np.asarray(dd), old["missed_blocks"]
            )
        d["reviews"] = corrected
    d["year_end"] = {}
    for i, path in enumerate(zip(*(p.paths[k] for k in NAMES), strict=True)):
        if not i:
            continue
        date = END + timedelta(days=i - 1)
        if date.month == 12 and date.day == 31:
            d["year_end"][str(date.year)] = {
                name: np.asarray(levels).tolist()
                for name, levels in zip(NAMES, path, strict=True)
            }
    return d


if __name__ == "__main__":
    t = Trial(STATE)
    enroll(t)
    p = VolPaper(t)
    p.sync(t)
    write(OUT / "vol/paper.json", public(p))
    print("Volatility comparison", p.launched, p.id)
