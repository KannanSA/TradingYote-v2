"""Offline tests with synthetic prices only."""

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import trial
from .archive import write
from .book import CASH, DAY, EPOCH, START, Account, accounts, info, step


def fake(start, stop):
    x = (np.arange(start, stop) % DAY)[:, None] * np.array([0.001, 0.0001]) + np.array(
        [100.0, 25.0]
    )
    return np.stack([x, x * 1.001, x * 0.999, x], axis=1)


def fails(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError("Expected failure")


def test_execution():
    b = Account()
    flat = np.ones((10, 4, 2)) * 100
    b.step(flat, np.array([0.5, 0.5]), 1, 0.001, 0.0002, True)
    assert (
        abs(b.end - CASH * (1 - 0.001) * (1 - 0.0002) / ((1 + 0.001) * (1 + 0.0002)))
        < 1e-8
    )
    assert b.fills == 2 and abs(b.cash) < 1e-9
    flat[2, 1] = 145
    flat[2, 2] = 85
    b.step(flat, None, 0, 0.001, 0.0002, False)
    assert abs(b.dd - (1 - 85 / 145)) < 1e-10
    b.step(flat, np.zeros(2), 0, 0.001, 0.0002, False)
    assert b.fills == 4 and b.qty.sum() == 0 and b.cash == b.end


def test_journal(state):
    days = trial.FIRST - (START - EPOCH).days
    prices = np.column_stack((np.linspace(20, 100, days), np.linspace(1, 25, days)))
    write(state / "seed.json", {"close": prices.tolist()})
    launch = trial.FIRST * DAY + 500
    with patch.object(trial, "clock", return_value=launch * 60 + 3):
        trial.initialize(state)
        fails(FileExistsError, lambda: trial.initialize(state))
    t = trial.Trial(state)
    t.tick(lambda: launch * 60 + 5, fake)
    assert t.minute == launch + 1 and t.last["entry_min"] == launch + 2
    t.tick(lambda: (launch + 2) * 60, fake)
    assert t.books["base"]["hold"].fills == 0
    t.tick(lambda: (launch + 3) * 60, fake)
    assert t.books["base"]["hold"].fills == 2 and t.books["stress"]["hold"].fills == 0
    t.tick(lambda: (launch + 7) * 60, fake)
    assert t.books["stress"]["hold"].fills == 2
    ref = accounts()
    step(ref, fake(launch + 1, launch + 7), t.last["weights"], 1, True)
    assert info(ref) == info(t.books)
    t.tick(lambda: (trial.FIRST + 1) * 86400 + 3, fake)
    assert (
        t.summary()["days"] == 0 and t.last["entry_min"] == (trial.FIRST + 1) * DAY + 5
    )
    assert len(t.close) == days + 1
    # Mimic sleeping through the next three entire UTC days.
    t.tick(lambda: (trial.FIRST + 5) * 86400 + 3000, fake)
    assert t.missed == 3 and t.summary()["days"] == 4
    assert t.last["entry_min"] == (trial.FIRST + 5) * DAY + 52
    write(state / "checkpoint.json", t.summary())
    t2 = trial.Trial(state)
    assert t2.summary() == t.summary()
    fails(sqlite3.IntegrityError, lambda: t.db.execute("DELETE FROM journal"))
    t.db.rollback()
    fails(sqlite3.IntegrityError, lambda: t.db.execute("UPDATE journal SET minute=1"))
    t.db.rollback()
    # A missing batch may not advance the minute pointer or rewrite a signal.
    before = t.summary()
    fails(
        ValueError,
        lambda: t.tick(lambda: (t.minute + 5) * 60, lambda a, b: fake(a, b - 1)),
    )
    assert t.summary() == before
    t.db.close()
    t2.db.close()
    seed = state / "seed.json"
    shutil.copy(seed, state / "original")
    seed.write_text("[]")
    fails(ValueError, lambda: trial.Trial(state))
    shutil.copy(state / "original", seed)
    lock = state / "lock.json"
    data = json.loads(lock.read_text())
    data["start"] += 1
    write(lock, data)
    fails(ValueError, lambda: trial.Trial(state))


if __name__ == "__main__":
    test_execution()
    with tempfile.TemporaryDirectory() as tmp:
        test_journal(Path(tmp))
    print(
        "Synthetic journal, clock, missing data, tamper, execution and drawdown checks passed."
    )
