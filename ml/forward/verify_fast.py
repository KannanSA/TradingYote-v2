"""Rebuild both 4h portfolios, verify marks and independently check daily reports."""

import csv
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from .archive import STATE, digest
from .book import CASH, COSTS
from .fast_engine import NAMES
from .fast_paper import Paper, Trial
from .frozen_watch import Watch
from .progress import snapshot
from .vol_target import VolPaper


def price(t, at, field):
    sql = "SELECT minute,payload FROM journal WHERE kind='candles' AND minute<=? ORDER BY seq DESC LIMIT 1"
    minute, data = t.db.execute(sql, (at,)).fetchone()
    return np.frombuffer(data, dtype="<f8").reshape(-1, 4, 2)[at - minute, field]


def verify_paper(t, cls):
    p = cls(t)
    p.sync(t, readonly=True)
    report = snapshot(p)
    saved = json.loads((p.folder / "paper.json").read_text())
    if saved["through"] == report["through"]:
        assert saved == report
    else:
        assert saved["id"] == p.id and saved["through"] < report["through"]
    plans = sorted((p.folder / "plans").glob("*.json"), key=lambda f: int(f.stem))
    assert len(plans) >= p.count
    entry = json.loads(plans[0].read_text())["entry"]
    for path in plans[: p.count]:
        plan = json.loads(path.read_text())
        if plan["entry"] is not None:
            assert plan["entry"] * 60 > plan["time"]
        for arms in plan["weights"]["guarded"].values():
            for w in arms.values():
                assert min(w) >= 0 and sum(w) <= 1.0000000001
    for mode, (fee, slip, delay) in COSTS.items():
        at = entry + delay
        h = report["hold"][mode]
        if t.minute <= at:
            assert not h["fills"]
            continue
        first = price(t, at, 0)
        qty = CASH * 0.5 / first / ((1 + fee) * (1 + slip))
        np.testing.assert_allclose(qty, h["units"], rtol=1e-12)
        end = np.dot(qty, price(t, t.minute - 1, 3)) * (1 - fee) * (1 - slip)
        assert h["fills"] == 2 and math.isclose(end, h["end"], rel_tol=1e-12)
        print(cls.__name__, mode, "hold verified", first.tolist(), round(end, 5))
    print(
        "Reconstructed",
        cls.__name__,
        p.count,
        "committed plans through",
        report["through"],
        p.id[:12],
    )
    return p.id


def historical(folder, module, lock, reference):
    result = json.loads((folder / "latest.json").read_text())
    assert result["id"] == lock and result == json.loads(
        (folder / (result["through"] + ".json")).read_text()
    )
    assert result["code"] == digest(Path(__file__).with_name(module + ".py"))
    assert result["hash"] == digest(folder / "daily.csv")
    start = dt.date.fromisoformat(result["start"])
    end = dt.date.fromisoformat(result["through"])
    days = (end - start).days
    multiple = module == "fast_history"
    if multiple:
        cells = {
            (k, n, m): result["rows"][k][n][m]
            for k in ("guarded", "full")
            for n in NAMES
            for m in COSTS
        }
        cells.update({("shared", "hold", m): result["hold"][m] for m in COSTS})
    else:
        cells = {("", n, m): result["rows"][n][m] for n in NAMES for m in COSTS}
    paths = {k: [] for k in cells}
    fills = dict.fromkeys(cells, 0)
    cost = dict.fromkeys(cells, 0.0)
    peak = {k: CASH for k in cells}
    dd = {k: 0.0 for k in cells}
    with (folder / "daily.csv").open() as f:
        for r in csv.DictReader(f):
            k = (r.get("rules", ""), r["strategy"], r["costs"])
            day = start + dt.timedelta(days=len(paths[k]))
            assert day.isoformat() == r["date_utc"]
            eq = float(r["net_value"])
            ref = float(r["buy_hold"])
            assert (
                eq > 0
                and ref > 0
                and 0 <= float(r["fraction_invested"]) <= 1.0000000001
            )
            idx = (day, k[2])
            if multiple:
                reference.setdefault(idx, ref)
            assert reference[idx] == ref
            assert k[1] != "hold" or eq == ref
            peak[k] = max(peak[k], eq)
            loss = float(r["max_drawdown"])
            assert dd[k] <= loss < 1 and loss + 1e-10 >= 1 - eq / peak[k]
            dd[k] = loss
            paid, trades = float(r["paid_cost"]), int(r["fills"])
            assert fills[k] <= trades and cost[k] <= paid
            fills[k], cost[k] = trades, paid
            paths[k].append(eq)
    ends = [i for i in range(days) if (start + dt.timedelta(days=i + 1)).day == 1]
    for k, series in paths.items():
        s = cells[k]
        assert len(series) == days and s["dd"] == dd[k] and series[-1] == s["end"]
        assert math.isclose(series[-1] / CASH - 1, s["net"], abs_tol=1e-12)
        assert fills[k] == s["fills"] and math.isclose(
            cost[k], s["cost"], abs_tol=1e-10
        )
        levels = [CASH] + [series[i] for i in ends]
        compare = [CASH] + [reference[start + dt.timedelta(days=i), k[2]] for i in ends]
        pos = [i for i in range(1, len(compare)) if compare[i] > compare[i - 1]]

        def avg(values, up=pos):
            return math.expm1(
                math.fsum(math.log(values[i] / values[i - 1]) for i in up) / len(up)
            )

        assert len(pos) == s["up_months"] and math.isclose(
            avg(levels) / avg(compare), s["up_capture"], abs_tol=1e-12
        )
        wins = sum(
            levels[i] / levels[i - 3] > compare[i] / compare[i - 3]
            for i in range(3, len(levels), 3)
        )
        assert s["wins"] == wins
    print(
        module,
        days * len(cells),
        "daily rows checked, including drawdown, quarterly wins, upside and fees",
    )


def check(state=STATE):
    folder = state / "fast"
    if not (folder / "lock.json").exists():
        return
    t = Trial(state)
    try:
        first = verify_paper(t, Paper)
        vol = verify_paper(t, VolPaper)
        if (folder / "fixed/lock.json").exists():
            verify_paper(t, Watch)
    finally:
        t.db.close()
    import itertools

    from .fund_index import fx

    benchmark = json.loads((folder / "industry.json").read_text())
    assert math.isclose(
        math.prod(1 + r for r in benchmark["years"].values()) - 1, benchmark["total"]
    )
    for y in range(2021, 2026):
        assert fx(y, folder / f"fx{y}.json") == benchmark["fx"][str(y)]
    for path in [
        folder,
        folder / "vol",
        folder / "annual",
        folder / "uncapped",
        folder / "annual_vol",
    ]:
        result = json.loads((path / "latest.json").read_text())
        groups = result["rows"].values() if path == folder else [result["rows"]]
        for arms in itertools.chain.from_iterable(g.values() for g in groups):
            for arm in arms.values():
                values = {v["end"][:4]: v["net"] for v in arm["annual"]}
                yearly = [
                    (1 + values[str(k)])
                    * benchmark["fx"][str(k)]["close"]
                    / benchmark["fx"][str(k - 1)]["close"]
                    for k in range(2022, 2026)
                ]
                assert math.isclose(
                    math.prod(yearly) - 1, arm["fund_total_usd"], abs_tol=1e-10
                )
        if "sizing" in result:
            for key, file in [
                ("sizing", "annual_risk.py"),
                ("volatility", "vol_target.py"),
            ]:
                assert digest(Path(__file__).with_name(file)) == result[key]
    print("Matched FX marks and compounded USD results")
    reference = {}
    historical(folder, "fast_history", first, reference)
    historical(folder / "uncapped", "vol_control", vol, reference)
    historical(folder / "vol", "vol_history", vol, reference)
    historical(folder / "annual_vol", "annual_vol", first, reference)
    historical(folder / "annual", "annual_risk", first, reference)


if __name__ == "__main__":
    check()
