import json
import unittest
import numpy as np
from common import DEV, HOLD, CFG, WORK
from broker import replay, tapes
from signals import Market, shift, roll
from search import evaluate


class Replay(unittest.TestCase):
    def setUp(self):
        self.a = np.full((1440, 4), 40000.0)
        self.b = np.full((1440, 4), 1500.0)
        self.s = np.zeros((24, 2))
        self.s[1, 0] = 1
        self.cfg = dict(freq=60, hold=60, cool=10, stop=0.05, take=0.06, trail=0.0)

    def go(self, **kwargs):
        return replay((self.a, self.b), self.s, self.cfg, detail=True, **kwargs)

    def test_timing_and_costs(self):
        d, t = self.go()
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0, 1], 61)
        self.assertEqual(t[0, 2], 121)
        self.assertAlmostEqual(t[0, 3], 0.005)
        self.assertAlmostEqual(t[0, 6], 0.4)
        self.assertAlmostEqual(d[-1, 0], CFG["cash"] - 0.48)
        self.assertAlmostEqual(self.go(stress=True)[0][-1, 0], CFG["cash"] - 0.8)

    def test_delayed_exit_side(self):
        self.a[65, 2] = 35000
        self.a[65, 1] = 44000
        self.a[67, 0] = 37000
        d, t = self.go()
        self.assertEqual(t[0, 2], 67)
        self.assertEqual(t[0, 8], 1)
        self.assertAlmostEqual(t[0, 5], 37000 * 0.9998)
        self.assertLess(d[-1, 0], CFG["cash"])

    def test_stale_entry_and_gap(self):
        self.a[61] = np.nan
        self.assertEqual(len(self.go()[1]), 0)
        self.a[61] = 40100
        self.a[69:80] = np.nan
        self.assertEqual(self.go()[1][0, 2], 80)

    def test_collar(self):
        self.a[61] = 41000
        self.assertEqual(len(self.go()[1]), 0)

    def test_one_asset_and_no_unpaid_tail(self):
        self.s[1, 1] = 2
        self.s[2, 0] = 4
        self.cfg["hold"] = 4320
        t = self.go()[1]
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0, 0], 1)
        self.assertAlmostEqual(t[0, 3], 0.15)
        self.assertEqual(t[0, 2], 1435)

    def test_no_signal(self):
        self.s.fill(0)
        d, t = self.go()
        self.assertEqual(len(t), 0)
        self.assertEqual(d[-1, 0], CFG["cash"])

    def test_time_alignment(self):
        a = np.arange(40.0).reshape(20, 2)
        orig = roll(shift(a, 1), 3)
        a[7:] = 1000
        copy = roll(shift(a, 1), 3)
        np.testing.assert_equal(orig[:8], copy[:8])
        self.assertNotEqual(orig[8, 0], copy[8, 0])

    def test_raw_flow(self):
        cfg = json.loads((WORK / "selection.json").read_text())["strategy"]
        m = Market(DEV, HOLD)
        tape = tapes(DEV, HOLD)
        r, d, t = evaluate(tape, m, cfg, True)
        # Independent recomputation at each actual entry from historical hourly
        # candles. No signal-hour OHLC can be used for that decision.
        self.assertEqual(cfg["family"], "flow")
        for trade in t:
            end = int(trade[1] - 1) // 60 + DEV // 60
            sym = int(trade[0])
            data = self.data[sym]
            valid = data["ok"][:end]
            raw = np.where(valid, data["c"][:end], np.nan)
            self.assertGreater(raw[-1], np.nanmean(raw[-240:]))
            self.assertGreater(np.nanmean(raw[-240:]), np.nanmean(raw[-1440:]))
            imb = 2 * data["buy"][end - 24 : end] / data["vol"][end - 24 : end] - 1
            self.assertGreater(imb.mean(), 0.04)

    @classmethod
    def setUpClass(cls):
        cls.data = [
            dict(np.load(WORK / f"{a}USDT.summary.npz")) for a in ("BTC", "ETH")
        ]


if __name__ == "__main__":
    unittest.main()
