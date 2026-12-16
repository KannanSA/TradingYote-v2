"""One common, fixed bull filter. Identical execution to the reserve experiment.
Each asset must have closed above its own 200-day average for a new allocation.
No reallocating a vetoed asset's capital to the other unless the original rule
does so. No historical-led selection or communication with the live forecast.
"""

import csv
import datetime as dt
import fcntl
import json
from pathlib import Path

from . import lab, reserve
from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, EPOCH, START
from .reentry import signals

OUT = STATE / "recovery/breadth"


def filter_votes(close, day):
    votes, strong = signals(close, day)
    allow = close[-1] > close[-200:].mean(axis=0)
    return {k: w * allow for k, w in votes.items()}, strong


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "job.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tape, valid, seed = load_minutes()
        if seed != json.loads((STATE / "seed.json").read_text()):
            raise ValueError("Changed seed")
        ref = json.loads((reserve.OUT / "latest.json").read_text())
        end = dt.date.fromisoformat(ref["through"])
        tape, valid = lab.extend(tape, valid, end)
        close = tape[DAY - 1 :: DAY, 3]
        decisions = {
            n: filter_votes(close[:n], (START - EPOCH).days + n)
            for n in range((lab.FIRST - START).days, len(close))
        }
        tmp = OUT / "daily.tmp"
        with tmp.open("w") as f, (reserve.OUT / "daily.csv").open() as header:
            wr = csv.writer(f)
            wr.writerow(next(csv.reader(header)))
            full = reserve.run_window(close, tape, valid, decisions, lab.FIRST, end, wr)
        for mode in COSTS:
            if full["hold"][mode] != ref["rows"]["hold"][mode]:
                raise ValueError("Benchmark differs")
        trailing = reserve.run_window(
            close, tape, valid, decisions, end - dt.timedelta(days=365), end, None
        )
        tmp.replace(OUT / "daily.csv")
        result = {
            "through": str(end),
            "start": str(lab.FIRST),
            "rows": full,
            "trailing": trailing,
            "code": digest(Path(__file__)),
            "reserve": ref["code"],
            "hash": digest(OUT / "daily.csv"),
            "source": ref["source"],
        }
        dest = OUT / f"{end}.json"
        if dest.exists():
            if json.loads(dest.read_text()) != result:
                raise ValueError("Same-day replication mismatch")
        else:
            write(dest, result, once=True)
        write(OUT / "latest.json", result)
        for name, row in full.items():
            print(
                name,
                *[
                    f"{m} {a['net']:+.2%} DD {a['dd']:.2%} up {a['up_capture']:.1%} quarters {a['wins']} trades through {a.get('last_fill')}, cash gaps {a['cash_streak']}, risk holds {a.get('insufficient')}"
                    for m, a in row.items()
                ],
                flush=True,
            )


if __name__ == "__main__":
    run()
