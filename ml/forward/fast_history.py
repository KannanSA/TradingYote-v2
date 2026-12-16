"""Chronological 4h replay. All variants share identical price and cost paths."""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np

from . import lab
from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, EPOCH, START
from .fast_engine import (
    BAR,
    CASES,
    NAMES,
    ORIGIN,
    benchmark,
    forecasts,
    portfolios,
    step,
    targets,
)
from .fast_paper import OUT, identity, seal
from .fund_index import dollars
from .recovery_lab import summary


def simulate(tape, valid, end):
    origin = (START - EPOCH).days * DAY
    first = (lab.FIRST - START).days * DAY
    last = (end - START).days * DAY
    if len(tape) != last or last % DAY != 0:
        raise ValueError("Unexpected history length")
    close = tape[2 * BAR - 1 :: BAR, 3].copy()
    seed = np.load(OUT / "seed4h.npy", allow_pickle=False)
    shared = min(len(seed), len(close))
    np.testing.assert_array_equal(close[:shared], seed[:shared])
    signals = forecasts(close)
    # Actual-price causality check at fixed cutoffs, including first and last signal.
    for i in [first // BAR - 1, (first + last) // 2 // BAR - 1, len(close) - 1]:
        for k, v in forecasts(close[:i]).items():
            np.testing.assert_array_equal(v, signals[k][:i])
    books = portfolios(CASES)
    hold = benchmark()
    signals_seen = {k: {m: 0 for m in NAMES} for k in CASES}
    keys = [(c, n, m) for c in CASES for n in NAMES for m in COSTS] + [
        ("shared", "hold", m) for m in COSTS
    ]
    paths = {k: [] for k in keys}
    invested = {k: [] for k in keys}
    dates = []
    tmp = OUT / "daily.tmp"
    with tmp.open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "date_utc",
                "rules",
                "strategy",
                "costs",
                "net_value",
                "buy_hold",
                "max_drawdown",
                "fraction_invested",
                "fills",
                "paid_cost",
                "stops",
            ]
        )
        for i in range(first, last, BAR):
            # The close observed at i-1 belongs to the bar *before* this trade.
            j = (origin + i) // BAR - ORIGIN - 1
            assert (j + 2) * BAR == i
            votes = {c: s[j] for c, s in signals.items()}
            weights = targets(books, votes)
            for c in CASES:
                for k, name in enumerate(NAMES):
                    signals_seen[c][name] += int(bool(votes[c][k].sum()))
            step(
                books,
                hold,
                tape[i : i + BAR],
                valid[i : i + BAR],
                origin + i,
                origin + i + 5,
                i == first,
                weights,
            )
            if (i + BAR) % DAY:
                continue
            date = START + dt.timedelta(days=i // DAY)
            dates.append(date)
            for key in keys:
                c, n, m = key
                a = hold[m] if n == "hold" else books[c][n][m]
                if a.cash < 0 or a.qty.min() < 0 or not np.isfinite(a.end):
                    raise ValueError("Invalid account")
                paths[key].append(a.end)
                invested[key].append(1 - a.cash / a.end)
                wr.writerow(
                    [
                        date,
                        c,
                        n,
                        m,
                        a.end,
                        hold[m].end,
                        a.dd,
                        1 - a.cash / a.end,
                        a.fills,
                        a.cost,
                        getattr(a, "stops", 0),
                    ]
                )
    industry = json.loads((OUT / "industry.json").read_text())
    previous = json.loads((STATE / "recovery/breadth/latest.json").read_text())
    rows = {c: {n: {} for n in NAMES} for c in CASES}
    ref = {}
    for key in keys:
        c, n, m = key
        a = hold[m] if n == "hold" else books[c][n][m]
        stats = a.info() if n == "hold" else a.report()
        s = summary(dates, paths[key], paths["shared", "hold", m], stats, invested[key])
        levels = {
            str(d.year): v
            for d, v in zip(dates, paths[key], strict=True)
            if d.day == 31 and d.month == 12
        }
        yearly = dollars(levels, industry["fx"])
        s["fund_years_usd"] = yearly
        s["fund_total_usd"] = math.prod(v + 1 for v in yearly.values()) - 1
        s["fund_wins"] = sum(
            int(v > industry["years"][year]) for year, v in yearly.items()
        )
        s["recent"] = a.end / paths[key][-366] - 1
        if n == "hold":
            if str(end) == previous["through"]:
                old = previous["rows"]["hold"][m]
                np.testing.assert_allclose(
                    [s["end"], s["dd"]], [old["end"], old["dd"]], atol=1e-9, rtol=1e-12
                )
            ref[m] = s
        else:
            s["signal_bars"] = signals_seen[c][n]
            rows[c][n][m] = s
    tmp.replace(OUT / "daily.csv")
    print("Matched BTC/ETH benchmark and chronological prefix forecasts")
    for c, group in rows.items():
        for n, p in group.items():
            print(
                c,
                n,
                *[
                    f"{m} {r['net']:+.2%} DD {r['dd']:.2%} capture {r['up_capture']:.1%} avg {r['avg_exposure']:.1%} quarters {r['wins']} USD22-25 {r['fund_total_usd']:+.2%}"
                    for m, r in p.items()
                ],
                flush=True,
            )
    return {
        "start": str(lab.FIRST),
        "through": str(end),
        "days": len(dates),
        "bars": len(dates) * 6,
        "missing": int((~valid[first:]).sum()),
        "hold": ref,
        "rows": rows,
        "code": digest(Path(__file__)),
        "hash": digest(OUT / "daily.csv"),
    }


def run():
    with (OUT / "replay.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.nice(5)
        pin = json.loads((OUT / "lock.json").read_text())
        code = pin.pop("id")
        if seal(pin) != code or identity(STATE) != pin["fp"]:
            raise ValueError("Changed precommitted definitions")
        end = dt.date.fromisoformat(
            json.loads((lab.OUT / "latest.json").read_text())["through"]
        )
        tape, valid, seed = load_minutes()
        if seed != json.loads((STATE / "seed.json").read_text()):
            raise ValueError("Changed daily seed")
        result = simulate(*lab.extend(tape, valid, end), end)
        result["id"] = code
        file = OUT / f"{end}.json"
        if file.exists():
            if json.loads(file.read_text()) != result:
                raise ValueError("Same-day replay changed")
        else:
            write(file, result, once=True)
        write(OUT / "latest.json", result)


if __name__ == "__main__":
    run()
