"""Audit the forward journal without fetching prices or submitting orders."""

import csv
import json
from pathlib import Path

import numpy as np

from .archive import STATE, digest
from .book import CASH, COSTS
from .trial import Trial


def verify(state=STATE):
    t = Trial(state)
    assert t.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    status = json.loads((state / "status.json").read_text())
    assert status["id"] == t.id
    if status["events"] == t.seq:
        assert all(status[k] == v for k, v in t.summary().items())
    else:
        assert status["events"] <= t.seq
        assert (
            t.db.execute(
                "SELECT seal FROM journal WHERE seq=?", (status["events"],)
            ).fetchone()[0]
            == status["seal"]
        )
    first = t.db.execute("SELECT payload FROM journal WHERE seq=1").fetchone()
    planned = json.loads(first[0])
    assert planned["time"] < planned["entry_min"] * 60
    # Independently reconstruct static holdings and the exact liquidation mark.
    px = {}
    for minute, data in t.db.execute(
        "SELECT minute,payload FROM journal WHERE kind='candles' AND minute<? ORDER BY seq",
        (planned["entry_min"] + 5,),
    ):
        for i, candle in enumerate(np.frombuffer(data, dtype="<f8").reshape(-1, 4, 2)):
            px[minute + i] = candle[0]
    if t.minute > t.start:
        (_, data) = t.db.execute(
            "SELECT minute,payload FROM journal WHERE kind='candles' AND minute<? ORDER BY seq DESC LIMIT 1",
            (t.minute,),
        ).fetchone()
        final = np.frombuffer(data, dtype="<f8").reshape(-1, 4, 2)[-1, 3]
        for key, (fee, slip, delay) in COSTS.items():
            account = t.books[key]["hold"]
            fill = planned["entry_min"] + delay
            if t.minute <= fill:
                assert account.end == CASH and account.fills == 0
                continue
            entered = px[fill]
            expected_qty = CASH * 0.5 / ((1 + fee) * (1 + slip) * entered)
            expected_end = float(np.sum(expected_qty * final) * (1 - fee) * (1 - slip))
            assert account.fills == 2
            np.testing.assert_allclose(account.qty, expected_qty, rtol=1e-12)
            np.testing.assert_allclose(account.end, expected_end, rtol=1e-12)
            print(
                key,
                "entry",
                entered.tolist(),
                "matched net buy-and-hold value",
                round(expected_end, 6),
            )
    print(
        "Replayed all",
        t.seq,
        "events and checked trial",
        t.id,
        "through",
        t.summary()["through"],
    )
    lab = state / "lab/latest.json"
    if lab.exists():
        result = json.loads(lab.read_text())
        assert digest(lab.parent / "daily.csv") == result["daily"]
        assert digest(Path(__file__).with_name("lab.py")) == result["code"]
        with (lab.parent / "daily.csv").open() as f:
            end = {}
            for r in csv.DictReader(f):
                end[r["model"]] = r
        for r in result["rows"]:
            for arm, col in [("base", "dd"), ("stress", "stress_dd")]:
                m = r["accounts"][arm]["strategy"]
                assert float(end[r["name"]][arm]) == m["end"]
                assert float(end[r["name"]][col]) == m["dd"]
    t.db.close()


if __name__ == "__main__":
    verify()
