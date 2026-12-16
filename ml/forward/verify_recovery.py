"""Independently reconstruct both benchmark purchases, all study seals and diagnostics."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from .archive import STATE, digest
from .book import CASH, COSTS
from .reentry import NAMES
from .shadow import Shadow
from .trial import Trial


def check(state=STATE):
    out = state / "recovery"
    if not (out / "lock.json").is_file():
        return
    t = Trial(state)
    s = Shadow(t)
    d = s.sync(t, readonly=True)
    saved = json.loads((out / "forward.json").read_text())
    if d["through"] == saved["through"]:
        assert saved == d
    else:
        assert d["through"] > saved["through"]
    plan = json.loads(
        (
            out
            / f"plans/{min(int(v.stem) for v in (out / 'plans').glob('*.json'))}.json"
        ).read_text()
    )
    for mode, (fee, slip, delay) in COSTS.items():
        start = plan["entry"] + delay
        assert start * 60 > plan["time"]
        h = d["books"][mode]["hold"]
        if t.minute <= start:
            assert h["fills"] == 0
            continue
        sql = "SELECT minute,payload FROM journal WHERE kind='candles' AND minute<=? ORDER BY seq DESC LIMIT 1"
        minute, blob = t.db.execute(sql, (start,)).fetchone()
        px = np.frombuffer(blob, dtype="<f8").reshape(-1, 4, 2)[start - minute, 0]
        expected = CASH / 2 / px / ((1 + fee) * (1 + slip))
        np.testing.assert_allclose(h["units"], expected, rtol=1e-12)
        minute, blob = t.db.execute(sql, (t.minute - 1,)).fetchone()
        close = np.frombuffer(blob, dtype="<f8").reshape(-1, 4, 2)[
            t.minute - 1 - minute, 3
        ]
        value = float(np.sum(expected * close) * (1 - fee) * (1 - slip))
        np.testing.assert_allclose(value, h["end"], rtol=1e-12)
        print(
            mode,
            "verified shadow benchmark",
            px.round(4).tolist(),
            "liquidation",
            round(value, 5),
        )
    t.db.close()
    print("Committed shadow replay", d["through"], s.id)
    for name, module in (
        ("", "recovery_lab"),
        ("reserve", "reserve"),
        ("breadth", "breadth"),
    ):
        folder = out / name
        record = json.loads((folder / "latest.json").read_text())
        assert record.get("id", record.get("source")) == s.id
        assert record == json.loads(
            (folder / (record["through"] + ".json")).read_text()
        )
        assert digest(folder / "daily.csv") == record["hash"]
        assert digest(Path(__file__).with_name(module + ".py")) == record["code"]
        n = (
            dt.date.fromisoformat(record["through"])
            - dt.date.fromisoformat(record["start"])
        ).days
        prev = {}
        with (folder / "daily.csv").open() as f:
            for index, r in enumerate(csv.DictReader(f)):
                k = (r["model"], r["case"])
                assert k[0] in NAMES and k[1] in COSTS
                old = prev.get(k)
                if old:
                    assert (
                        dt.date.fromisoformat(r["utc"])
                        - dt.date.fromisoformat(old["utc"])
                    ).days == 1
                    assert float(r["dd" if name else "max_dd"]) >= float(
                        old["dd" if name else "max_dd"]
                    )
                assert (
                    float(r["cash"]) >= 0
                    and float(r["btc_units"]) >= 0
                    and float(r["eth_units"]) >= 0
                )
                prev[k] = r
        assert index + 1 == n * len(NAMES) * 2
        for (k, mode), r in prev.items():
            a = record["rows"][k][mode]
            assert a["end"] == float(r["equity"])
            assert a["dd"] == float(r["dd" if name else "max_dd"])
            assert record["rows"]["hold"][mode]["end"] == float(r["hold"])
            assert a["fills"] == int(r["fills"])
            assert a["net"] == a["end"] / CASH - 1
        print(name or "re-entry", index + 1, "matched historical account-days")


if __name__ == "__main__":
    check()
