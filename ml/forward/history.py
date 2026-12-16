"""Offline diagnostic only. Never supplies observations to the forward journal."""

import csv
import datetime as dt
import json
import os

import numpy as np

from .archive import STATE, load_minutes, write
from .book import DAY, END, EPOCH, START, accounts, info, matrix, predict, step
from .trial import fingerprint


def run():
    lock = json.loads((STATE / "lock.json").read_text())
    if any(lock[k] != v for k, v in fingerprint().items()):
        raise ValueError("Frozen inputs changed")
    tape, valid, seed = load_minutes()
    if seed != json.loads((STATE / "seed.json").read_text()):
        raise ValueError("Parquets do not reproduce the seed")
    prices = np.array(seed["close"])
    first = dt.date(2020, 1, 1)
    # Data integrity precondition only. Never alter a trade using a later candle.
    eligible = valid[(first - START).days * DAY :].reshape(-1, DAY)
    if not eligible[:, [5, 9]].all():
        raise ValueError("A scheduled historical execution is unavailable")
    books = accounts()
    skipped = 0
    refits = set()
    yearly = []
    equity = matrix(books, "end")
    target = STATE / "history.csv"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "utc",
                "btc_target",
                "eth_target",
                "refit_cutoff",
                "tradable",
                "base",
                "hold",
                "stress",
                "hold_stress",
                "dd_base",
                "dd_hold",
                "dd_stress",
                "dd_hold_stress",
                "btc_units",
                "eth_units",
                "cash",
            ]
        )
        for n in range((first - START).days, len(prices)):
            date = START + dt.timedelta(days=n)
            sig = predict(prices[:n], (date - EPOCH).days, books)
            refits.add(sig["refit"])
            if date.month == date.day == 1:
                prev = equity
            t = n * DAY
            step(
                books,
                tape[t : t + DAY],
                sig["weights"],
                5,
                date == first,
            )
            equity = matrix(books, "end")
            a = books["base"]["strategy"]
            w.writerow(
                [
                    date,
                    *sig["weights"],
                    sig["refit"],
                    1,
                    *equity.ravel(),
                    *matrix(books, "dd").ravel(),
                    *a.qty,
                    a.cash,
                ]
            )
            if (date.month == 12 and date.day == 31) or n == len(prices) - 1:
                annual = equity / prev - 1
                yearly.append(
                    {
                        "end": str(date),
                        "net": annual[0, 0],
                        "hold": annual[0, 1],
                        "stress": annual[1, 0],
                        "hold_stress": annual[1, 1],
                    }
                )
                print(date, " ".join(f"{x:+.2%}" for x in annual.ravel()), flush=True)
    tmp.replace(target)
    result = {
        "id": lock["id"],
        "start": str(first),
        "end": str(END - dt.timedelta(days=1)),
        "days": (END - first).days,
        "unpaired_minutes": int((~valid[(first - START).days * DAY :]).sum()),
        "skipped": skipped,
        "refits": len(refits),
        "accounts": info(books),
        "annual": yearly,
    }
    write(STATE / "history.json", result)
    for arm, pair in result["accounts"].items():
        for name, a in pair.items():
            print(
                arm,
                name,
                f"total {a['net']:+.2%}  max DD {a['dd']:.2%}  net USDT {a['end']:.2f}  fills {a['fills']}",
            )
    print(
        result["days"],
        "known days |",
        len(refits),
        "forest fits |",
        skipped,
        "skips |",
        result["unpaired_minutes"],
        "missing pair minutes",
    )


if __name__ == "__main__":
    run()
