"""Independent synthetic checks. No network, actual prices or live database."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import trial
from .archive import write
from .book import CASH, DAY, EPOCH, START
from .fast_engine import BAR, NAMES, ORIGIN, Sleeve, forecasts
from .fast_paper import Paper, assess, freeze
from .frozen_watch import Fixed, Watch, code, freeze_watch
from .progress import snapshot
from .tests import fails, fake
from .vol_target import VolPaper, enroll, joint_review, public, size


def test_execution():
    bars = np.full((BAR, 4, 2), 100.0)
    ok = np.ones(BAR, dtype=bool)
    bars[15:] = 90.0
    bars[17:] = 88.0
    for mode, delay in [("base", 0), ("stress", 4)]:
        a = Sleeve(True)
        b = Sleeve(True)
        a.process(bars, ok, 0, 5, [1.0, 0.0], mode)
        for i in range(BAR):
            b.process(bars[i : i + 1], ok[i : i + 1], i, 5, [1.0, 0.0], mode)
            if i == 5 + delay - 1:
                assert not b.fills
            if i == 15:
                assert b.trigger == 17 + delay
            if i == 16 + delay:
                assert b.fills == 1
        assert a.report() == b.report()
        assert a.fills == 2 and a.stops == 1 and a.cash == a.end
        assert a.rest_until == 17 + delay + DAY and a.dd > 0.12
        a.process(bars, ok, BAR, BAR + 5, [1.0, 0.0], mode)
        assert a.fills == 2
        clean = np.full_like(bars, 90.0)
        a.process(clean, ok, DAY + BAR, DAY + BAR + 5, [1.0, 0.0], mode)
        assert a.fills == 3 and a.qty[0] > 0
        a.dd = 0.25
        assert not a.aim([1.0, 0.0]).any()
        c = Sleeve(True)
        valid = ok.copy()
        valid[5 + delay] = False
        c.process(clean, valid, 0, 5, [1.0, 0.0], mode)
        assert not c.fills and c.missed == 1
        c.peak = c.end / 0.76
        w = c.aim([1.0, 0.0])
        c.process(clean, ok, 0, 5, w, mode)
        assert c.fills == 1 and c.cash > 0.75 * c.peak
        c = Sleeve(True)
        c.process(clean, ok, 0, 5, [1.0, 0.0], mode)
        c.boundary(np.array([120.0, 100.0]))
        c.process(clean, ok, BAR, BAR + 5, [1.0, 0.0], mode)
        assert c.fills == 2 and c.stops == 1
    e = np.full((367, 2, 2), CASH)
    e[2:, :, 0] *= np.exp(np.arange(1, 366)[:, None] * 0.001)
    assert joint_review(e, np.zeros((2, 2)), 0)["passed"]
    assert not joint_review(e, np.ones((2, 2)) * 0.25, 0)["passed"]
    w = np.ones((4, 2)) * 0.5
    volatile = np.tile(np.array([[100.0, 100.0], [250.0, 250.0]]), (150, 1))
    assert size(w, volatile).max() < 0.01
    assert size(w, np.ones_like(volatile)).max() == 0.5
    assert assess(e[:-1], np.zeros((2, 2)), 0) is None
    assert assess(e, np.zeros((2, 2)), 109)["passed"]
    assert not assess(e, np.zeros((2, 2)), 110)["passed"]
    assert not assess(e, np.ones((2, 2)) * 0.25, 0)["passed"]
    assert np.isclose(assess(e, np.zeros((2, 2)), 0)["alpha"], 0.05 / 24)


def test_track(state):
    day = trial.FIRST
    n = day - (START - EPOCH).days
    prices = np.exp(
        np.column_stack((np.linspace(3.0, 4.0, n), np.linspace(2.0, 3.0, n)))
    )
    write(state / "seed.json", {"close": prices.tolist()})
    start = day * 86400 + 1200
    with patch.object(trial, "clock", return_value=start):
        trial.initialize(state)
    t = trial.Trial(state)
    t.tick(lambda: start, fake)
    folder = state / "fast"
    folder.mkdir()
    size = (day * DAY + 60) // BAR - ORIGIN
    close = np.exp(np.random.default_rng(42).normal(0, 0.01, (size, 2)).cumsum(0))
    np.save(folder / "seed4h.npy", close)
    sig = forecasts(close)
    for i in (200, 1200, 3845, size - 5):
        prefix = forecasts(close[:i])
        for k, v in prefix.items():
            np.testing.assert_array_equal(v, sig[k][:i])
    freeze(t, lambda: start + 60)
    fails(FileExistsError, lambda: freeze(t))
    enroll(t, lambda: start + 63)
    vol = VolPaper(t)
    p = Paper(t)
    p.sync(t, lambda: start + 60)
    fixed = Fixed(0.6)
    np.testing.assert_allclose(fixed.aim(np.array([0.4, 0.5])), [0.24, 0.30])
    fixed.dd = 0.25
    assert fixed.aim(np.array([0.4, 0.5])).sum() == 0
    watch = None
    for minute in (22, 23, 24, 28, 239, 240, 246, 249, 250, 1450, 2440):
        now = day * 86400 + minute * 60
        t.tick(lambda now=now: now, fake)
        d = p.sync(t, lambda now=now: now)
        assert Paper(t).sync(t, readonly=True) == d
        vol.sync(t, lambda now=now: now)
        fresh = VolPaper(t)
        fresh.sync(t, readonly=True)
        assert public(fresh) == public(vol)
        if minute == 240:
            study = {
                "code": code()["annual_vol.py"],
                "sizing": code()["annual_risk.py"],
                "volatility": vol.code,
                "fractions": {"2026": {k: 0.80 for k in NAMES}},
            }
            write(folder / "annual_vol/2026-12-15.json", study)
            freeze_watch(t, lambda now=now: now)
            watch = Watch(t)
            assert len(watch.close) == len(vol.close)
        if watch is not None:
            watch.sync(t, lambda now=now: now)
            replay = Watch(t)
            replay.sync(t, readonly=True)
            out = snapshot(replay)
            assert out == snapshot(watch) and not out["reviews"] and out["descriptive"]
            assert out["plan"]["prices"] == vol.plan["prices"]
            if minute == 246:
                assert (
                    out["hold"]["base"]["fills"] == 2
                    and not out["hold"]["stress"]["fills"]
                )
            if minute == 250:
                assert out["hold"]["stress"]["fills"] == 2
        if minute == 23:
            assert d["hold"]["base"]["fills"] == 0
        if minute == 24:
            assert d["hold"]["base"]["fills"] == 2
        if minute == 28:
            assert d["hold"]["stress"]["fills"] == 2
    assert d["missed"] == 3 and d["count"] == 11
    assert len(d["rows"]) == len(NAMES)
    file = min((folder / "plans").glob("*.json"))
    record = json.loads(file.read_text())
    record["weights"]["guarded"]["ridge"]["base"] = [0.0, 2.0]
    write(file, record)
    fails(ValueError, lambda: Paper(t).sync(t, readonly=True))
    study["fractions"]["2026"]["rotation"] = 0.91
    write(folder / "annual_vol/2026-12-15.json", study)
    fails(ValueError, lambda: Watch(t))
    t.db.close()


if __name__ == "__main__":
    test_execution()
    with tempfile.TemporaryDirectory() as tmp:
        test_track(Path(tmp))
    print(
        "Synthetic execution, causal prefixes, clock, coverage, fee, stop, lock, restart and annual review checks passed."
    )
