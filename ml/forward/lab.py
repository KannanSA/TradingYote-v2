"""Daily, exploratory replay of one price-stop rule on four fixed signals.

This process has no code path into the sealed trial. No parameter search,
ranking, promotion or access to the private paper trading engine.
"""

import csv
import datetime as dt
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, END, EPOCH, START, accounts, info, matrix, predict
from .trial import candles, clock

NAMES = ("ensemble", "trend", "rotation", "forest")
OUT = STATE / "lab"
FIRST = dt.date(2020, 1, 1)


def extend(tape, valid, end):
    extra = []
    for n in range((end - END).days):
        start = ((END - EPOCH).days + n) * DAY
        path = OUT / f"{END + dt.timedelta(days=n)}.npy"
        if not path.exists():
            bars = np.vstack(
                [candles(start, start + 1000), candles(start + 1000, start + DAY)]
            )
            tmp = path.with_suffix(".new.npy")
            np.save(tmp, bars, allow_pickle=False)
            tmp.replace(path)
        item = np.load(path, allow_pickle=False)
        if (
            item.shape != (DAY, 4, 2)
            or not np.isfinite(item).all()
            or np.min(item) <= 0
        ):
            raise ValueError("Invalid new trading day")
        extra.append(item)
    if extra:
        tape = np.concatenate([tape, *extra])
        valid = np.r_[valid, np.ones(len(extra) * DAY, dtype=bool)]
    return tape, valid


def scale(weights, prices, books):
    target = np.asarray(weights, dtype=float).copy()
    if target.sum() == 0:
        return target
    moves = (np.diff(np.log(prices[-64:]), axis=0) * target).sum(axis=1)
    vol = max(moves[-21:].std(ddof=1), moves.std(ddof=1)) * np.sqrt(365)
    cap = min(
        4 * max(0.0, 1 - 0.76 * a["strategy"].peak / a["strategy"].end)
        for a in books.values()
    )
    return target * min(1.0, 0.28 / max(vol, 1e-10), cap / target.sum())


def stopped_day(a, bars, ok, target, fee, slip, delay, initial, pending):
    # Delays are measured after a trigger candle has fully closed. A pending
    # sale has priority until the next regular rebalance supersedes it.
    t = 5 + delay
    if pending is not None:
        hits = np.flatnonzero(ok[pending:t])
        if len(hits):
            a.step(bars[:t], np.zeros(2), pending + hits[0], fee, slip, False)
        else:
            a.step(bars[:t], None, 0, fee, slip, False)
    else:
        a.step(bars[:t], None, 0, fee, slip, False)
    a.step(bars[t : t + 1], target, 0, fee, slip, initial)
    held = a.qty > 0
    triggers = np.flatnonzero(
        ok[t:] & np.any((bars[t:, 3] <= bars[t, 0] * 0.92) & held, axis=1)
    )
    if not len(triggers):
        a.step(bars[t + 1 :], None, 0, fee, slip, False)
        return None, 0
    earliest = int(t + triggers[0] + 2 + delay)
    hits = np.flatnonzero(ok[earliest:])
    if not len(hits):
        a.step(bars[t + 1 :], None, 0, fee, slip, False)
        return max(0, earliest - len(bars)), 1
    a.step(
        bars[t + 1 :], np.zeros(2), earliest + int(hits[0]) - t - 1, fee, slip, False
    )
    return None, 1


def simulate(tape, valid, end):
    close = tape[DAY - 1 :: DAY, 3]
    if (
        len(close) != (end - START).days
        or not valid[(FIRST - START).days * DAY :].reshape(-1, DAY)[:, [5, 9]].all()
    ):
        raise ValueError("Unavailable scheduled price")
    book = {k: accounts() for k in NAMES}
    count = {k: dict.fromkeys(COSTS, 0) for k in NAMES}
    pending = {k: dict.fromkeys(COSTS, None) for k in NAMES}
    periods = {k: [] for k in NAMES}
    fits = set()
    tmp = OUT / "daily.tmp"
    with tmp.open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "utc",
                "model",
                "btc",
                "eth",
                "base",
                "hold",
                "stress",
                "hold_stress",
                "dd",
                "hold_dd",
                "stress_dd",
                "hold_stress_dd",
                "stops_base",
                "stops_stress",
            ]
        )
        for n in range((FIRST - START).days, len(close)):
            date = START + dt.timedelta(days=n)
            if date.month == date.day == 1:
                prev = {k: matrix(v, "end") for k, v in book.items()}
            sig = predict(close[:n], (date - EPOCH).days, book["ensemble"])
            fits.add(sig["refit"])
            bars = tape[n * DAY : (n + 1) * DAY]
            ok = valid[n * DAY : (n + 1) * DAY]
            for name, books in book.items():
                target = (
                    np.array(sig["weights"])
                    if name == "ensemble"
                    else scale(sig["votes"][name], close[:n], books)
                )
                for mode, (fee, slip, delay) in COSTS.items():
                    arm = books[mode]
                    arm["hold"].step(
                        bars,
                        np.array([0.5, 0.5]) if date == FIRST else None,
                        5 + delay,
                        fee,
                        slip,
                        date == FIRST,
                    )
                    pending[name][mode], signal = stopped_day(
                        arm["strategy"],
                        bars,
                        ok,
                        target,
                        fee,
                        slip,
                        delay,
                        date == FIRST,
                        pending[name][mode],
                    )
                    count[name][mode] += signal
                eq = matrix(books, "end")
                writer.writerow(
                    [
                        date,
                        name,
                        *target,
                        *eq.ravel(),
                        *matrix(books, "dd").ravel(),
                        *count[name].values(),
                    ]
                )
                if (date.month == 12 and date.day == 31) or n == len(close) - 1:
                    annual = eq / prev[name] - 1
                    periods[name].append(
                        {
                            "end": str(date),
                            "net": annual[0, 0],
                            "hold": annual[0, 1],
                            "stress": annual[1, 0],
                            "hold_stress": annual[1, 1],
                        }
                    )
    tmp.replace(OUT / "daily.csv")
    rows = []
    for name, books in book.items():
        annual = periods[name]
        stats = info(books)
        wins = sum(
            a["net"] > a["hold"] and a["stress"] > a["hold_stress"] for a in annual
        )
        row = {
            "name": name,
            "accounts": stats,
            "annual": annual,
            "wins": int(wins),
            "periods": len(annual),
            "stops": count[name],
        }
        rows.append(row)
        print(name, "Wins", wins, "/", len(annual), count[name], flush=True)
        for mode in COSTS:
            a = stats[mode]["strategy"]
            h = stats[mode]["hold"]
            print(
                mode,
                f"{a['net']:+.2%} vs {h['net']:+.2%}, DD {a['dd']:.2%}",
                flush=True,
            )
    return {
        "start": str(FIRST),
        "through": str(end),
        "fits": len(fits),
        "rows": rows,
        "code": digest(Path(__file__)),
        "daily": digest(OUT / "daily.csv"),
    }


def run():
    OUT.mkdir(exist_ok=True)
    with (OUT / "lab.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.nice(8)
        end = dt.datetime.fromtimestamp(clock(), dt.UTC).date()
        tape, valid, seed = load_minutes()
        if seed != json.loads((STATE / "seed.json").read_text()):
            raise ValueError("Training seed mismatch")
        result = simulate(*extend(tape, valid, end), end)
        dest = OUT / f"{end}.json"
        if dest.exists():
            if json.loads(dest.read_text()) != result:
                raise ValueError("Daily replication disagrees with stored observation")
        else:
            write(dest, result, once=True)
        write(OUT / "latest.json", result)


if __name__ == "__main__":
    run()
