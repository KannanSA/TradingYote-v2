"""Run only on disposable synthetic records. No market API or active trial writes."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import trial
from .archive import write
from .book import CASH, DAY, EPOCH, START, Account
from .reentry import EntryAccount, Managed, sized
from .shadow import Shadow, assess, freeze
from .tests import fails, fake


def test_entries():
    old = Account()
    new = EntryAccount()
    px = np.array([100.0, 100.0])
    target = np.array([0.01, 0.01])
    for a in old, new:
        a.rebalance(px, target, 1.001, 0.999, False)
    assert old.fills == 0 and new.fills == 2
    new.rebalance(px, target + 0.009, 1.001, 0.999, False)
    assert new.fills == 2
    new.rebalance(px, np.zeros(2), 1.001, 0.999, False)
    assert new.fills == 4 and not new.qty.any()
    new.rebalance(px, np.array([0.003, 0.004]), 1.001, 0.999, False)
    assert new.fills == 4
    flat = np.full((100, 2), 100.0)
    new.peak = new.end / 0.752
    w, reason = sized([0.5, 0.5], flat, new, False)
    assert reason == "eligible" and np.count_nonzero(w) == 1 and w.sum() * new.end >= 5
    new.peak = new.end / 0.7501
    assert sized([1.0, 0.0], flat, new, False)[1] == "risk_minimum"
    new.dd = 0.25
    assert sized([1.0, 0.0], flat, new, True)[1] == "breach"


def test_paths():
    for mode, offset in (("base", 0), ("stress", 4)):
        bars = np.full((58, 4, 2), 100.0)
        bars[14:] = 89.0
        bars[15:] = 85.0
        ok = np.ones(len(bars), dtype=bool)
        a = Managed()
        b = Managed()
        a.trade(bars, ok, 0, 5, [0.5, 0.5], "eligible", mode)
        for i in range(len(bars)):
            b.trade(bars[i : i + 1], ok[i : i + 1], i, 5, [0.5, 0.5], "eligible", mode)
            if i == 14:
                assert b.due == 16 + offset
            if i == 15 + offset:
                assert b.fills == 2
        assert a.report() == b.report() and a.stops == 1 and a.fills == 4
        b.trade(bars, ok, DAY, DAY + 5, [0.01, 0.01], "eligible", mode)
        assert b.entries == 2 and b.blocked == 0 and b.last_entry == DAY + 5 + offset
        assert b.dd >= a.dd
        b.trade(bars, ok, 2 * DAY, 2 * DAY + 5, [0.0, 0.0], "cash_signal", mode)
        assert b.cash_signals == 1 and b.entries == 2
    eq = np.full((367, 2, 2), CASH)
    eq[2:, :, 0] *= np.exp(np.arange(1, 366)[:, None] * 0.001)
    result = assess(eq, np.zeros((2, 2)), 0)
    assert result["passed"] and result["alpha"] == 0.00625
    assert not assess(eq, np.full((2, 2), 0.25), 0)["passed"]


def test_shadow(state):
    n = trial.FIRST - (START - EPOCH).days
    prices = np.exp(
        np.column_stack((np.linspace(3.0, 4.0, n), np.linspace(2.0, 3.0, n)))
    )
    write(state / "seed.json", {"close": prices.tolist()})
    now = trial.FIRST * 86400 + 3600
    with patch.object(trial, "clock", return_value=now):
        trial.initialize(state)
    t = trial.Trial(state)
    t.tick(lambda: now, fake)
    freeze(t, lambda: now + 360)
    fails(FileExistsError, lambda: freeze(t))
    s = Shadow(t)
    s.sync(t, lambda: now + 360)
    for i in (7, 8, 9, 12, 13, 14, 1500, 8800):
        ts = now + i * 60
        t.tick(lambda ts=ts: ts, fake)
        d = s.sync(t, lambda ts=ts: ts)
        assert Shadow(t).sync(t, readonly=True) == d
        if i == 8:
            assert d["books"]["base"]["hold"]["fills"] == 0
        if i == 9:
            assert d["books"]["base"]["hold"]["fills"] == 2
    assert s.missed == 4
    path = state / f"recovery/plans/{trial.FIRST}.json"
    path.write_text(path.read_text().replace('"strong": true', '"strong": false'))
    fails(ValueError, lambda: Shadow(t).sync(t, readonly=True))
    t.db.close()


if __name__ == "__main__":
    test_entries()
    test_paths()
    with tempfile.TemporaryDirectory() as tmp:
        test_shadow(Path(tmp))
    print(
        "Re-entry, risk floor, costs, chunk equivalence, stop, review, restart and integrity tests passed."
    )
