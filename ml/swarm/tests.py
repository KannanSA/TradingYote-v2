"""Fast checks for the portfolio simulator and the frozen signal, including pre-trade timing."""

import unittest, json
import numpy as np
from arena import DEV, LAST, BASE, Tape, replay, OUT, ROOT, DATA, sha, index
from candidate import core, selected, allocate
from judge import run, months, sliding
from mixture import systems
from verify import python_ledger


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Tape()
        cls.w = selected(cls.t)

    def test_source(self):
        for x in json.loads((DATA / "data.json").read_text()):
            self.assertEqual(
                sha(ROOT / "data/1m" / (x["asset"] + ".parquet")), x["sha256"]
            )
        self.assertEqual(
            int(
                np.sum(
                    [x["clean"] for x in json.loads((DATA / "data.json").read_text())]
                )
            ),
            9695383,
        )

    def test_all_cash(self):
        y, n = replay(self.t, np.zeros_like(self.w))
        self.assertEqual(n, 0)
        np.testing.assert_equal(y, BASE)

    def test_full_investment(self):
        # A fixed target is only acted on once, so relative weights can drift.
        h = np.full_like(self.w, 0.5)
        eq, states, fills = replay(self.t, h, DEV, LAST, detail=True)
        p = self.t.prices()
        estimate = (
            BASE
            * np.mean(p[LAST - 1, 4:] / p[DEV, :2])
            * (1 - 0.001)
            * (1 - 0.0002)
            / ((1 + 0.001) * (1 + 0.0002))
        )
        self.assertAlmostEqual(eq[-1], estimate)
        self.assertEqual(np.count_nonzero(fills), 4)
        self.assertGreaterEqual(states[:, 1].min(), 0)

    def test_exposure(self):
        with self.assertRaises(ValueError):
            replay(self.t, np.ones_like(self.w))
        with self.assertRaises(ValueError):
            replay(self.t, -np.ones_like(self.w))
        self.assertTrue(np.all(self.w.sum(1) <= 1) and np.all(self.w >= 0))

    def test_lag_and_minute_marks(self):
        w = np.zeros_like(self.w)
        w[DEV + 1 : DEV + 3, 0] = 1
        track, state, changes = run(self.t, w, DEV, DEV + 6, True, True)
        a = self.t.px[0]
        self.assertEqual(track[244], BASE)
        q = BASE / (a[(DEV + 1) * 240 + 5, 0] * 1.0005 * 1.0015)
        self.assertAlmostEqual(track[245], q * a[(DEV + 1) * 240 + 5, 3])
        self.assertAlmostEqual(
            track[-1], q * a[(DEV + 3) * 240 + 5, 0] * 0.9995 * 0.9985
        )

    def test_late_data_does_not_affect_signals(self):
        t = Tape()
        u = index("2024-05-01")
        signals = systems(t)
        for x in signals.values():
            x[u:] = 0
        t.close[u:] *= np.array([2.0, 0.43])
        t.flow[u:] = -0.54
        t.cache = {}
        prices = t.prices()
        prices[u:, :4] *= 1.15
        earlier = allocate(t, core(t, signals))
        np.testing.assert_array_equal(earlier[:u], self.w[:u])
        self.assertFalse(np.array_equal(earlier[u:], self.w[u:]))

    def test_account(self):
        for h in [False, True]:
            amount, log, _, _ = python_ledger(
                self.t,
                self.w,
                DEV,
                LAST,
                *((0.0015, 0.0005, 5) if h else (0.001, 0.0002, 1)),
            )
            y, n = replay(self.t, self.w, DEV, LAST, h)
            self.assertAlmostEqual(amount, y[-1], places=6)
            self.assertEqual(len(log), n)

    def test_windows(self):
        idx = months(self.t, DEV, LAST)
        self.assertEqual(len(idx), 72)
        for h, expected in [(False, 46), (True, 44)]:
            hold = sliding(self.t, np.full_like(self.w, 0.5), idx, h)
            net = sliding(self.t, self.w, idx, h)
            self.assertEqual(int(sum(net > hold)), expected)

    def test_advanced_search(self):
        primary = json.loads((OUT / "main-review.json").read_text())
        self.assertFalse(any(r["passed"] for r in primary))
        self.assertEqual(
            json.loads((OUT / "participation/summary.json").read_text())["passing"], 8
        )


if __name__ == "__main__":
    unittest.main()
