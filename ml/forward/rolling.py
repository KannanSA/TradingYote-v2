"""A daily, overlapping one-year diagnostic. No role in accepting the trial."""

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from . import lab
from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, EPOCH, START, accounts, info, predict


def run():
    lab.run()
    base = json.loads((lab.OUT / "latest.json").read_text())
    end = dt.date.fromisoformat(base["through"])
    first = end - dt.timedelta(days=365)
    out = STATE / "rolling"
    out.mkdir(exist_ok=True)
    tape, valid, _seed = load_minutes()
    tape, valid = lab.extend(tape, valid, end)
    closes = tape[DAY - 1 :: DAY, 3]
    books = {k: accounts() for k in lab.NAMES}
    pending = {k: dict.fromkeys(COSTS, None) for k in lab.NAMES}
    fits = set()
    for n in range(len(closes) - 365, len(closes)):
        date = START + dt.timedelta(days=n)
        sig = predict(closes[:n], (date - EPOCH).days, books["ensemble"])
        fits.add(sig["refit"])
        bars = tape[n * DAY : (n + 1) * DAY]
        ok = valid[n * DAY : (n + 1) * DAY]
        if not (ok[5] and ok[9]):
            raise ValueError("Incomplete scheduled price")
        for key, b in books.items():
            weights = (
                np.array(sig["weights"])
                if key == "ensemble"
                else lab.scale(sig["votes"][key], closes[:n], b)
            )
            for mode, (fee, slip, delay) in COSTS.items():
                a = b[mode]
                a["hold"].step(
                    bars,
                    np.array([0.5, 0.5]) if date == first else None,
                    5 + delay,
                    fee,
                    slip,
                    date == first,
                )
                pending[key][mode], _ = lab.stopped_day(
                    a["strategy"],
                    bars,
                    ok,
                    weights,
                    fee,
                    slip,
                    delay,
                    date == first,
                    pending[key][mode],
                )
    last = {}
    previous = {}
    with (lab.OUT / "daily.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["model"]
            if previous.get(key) != row["base"]:
                last[key] = row["utc"]
                previous[key] = row["base"]
    result = {
        "through": str(end),
        "start": str(first),
        "fits": len(fits),
        "code": digest(Path(__file__)),
        "lab": base["code"],
        "continuous_last_change": last,
        "accounts": {name: info(b) for name, b in books.items()},
    }
    for name, b in result["accounts"].items():
        print(
            first,
            end,
            name,
            *(
                f"{a['strategy']['net']:+.2%} / hold {a['hold']['net']:+.2%} / DD {a['strategy']['dd']:.2%}"
                for a in b.values()
            ),
        )
    dest = out / f"{end}.json"
    if dest.exists():
        if result != json.loads(dest.read_text()):
            raise ValueError("Changed rolling replay")
    else:
        write(dest, result, once=True)
    write(out / "latest.json", result)


if __name__ == "__main__":
    run()
