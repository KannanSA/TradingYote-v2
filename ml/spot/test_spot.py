"""Check labels, quarterly model isolation, selection integrity and every candidate fill."""

import csv, unittest
import numpy as np
from context import DEV, END, F, ASSETS, OUT, WORK, HERE, CASH, read, digest, minute
from choose import snapshots
from features import extract
from labels import label
from extend import LOCK, START as PRIOR
from rules import Inputs
from consensus import common_scores, signal, params
from broker import tapes, replay
from learn import forecast, panel
from frozen import predict
from diagnostics import audit


class Spot(unittest.TestCase):
    def test_locks(self):
        self.assertEqual(read("lock.json")["hashes"], snapshots())
        self.assertEqual(
            read("spot-forest.json")["freeze_sha256"], digest(HERE / "frozen.json")
        )
        self.assertEqual(
            read("spot-forest.json")["sha256"], digest(OUT / "spot-forest.npz")
        )
        self.assertEqual(read("retrain.json")["sha256"], digest(OUT / "retrained.npy"))
        self.assertEqual(len(read("finalists.json")), 14)
        self.assertFalse(any(r["passes"] for r in read("finalists.json")))
        c = read("consensus.json")
        self.assertEqual(c["n_pass"], 1)
        winner = next(r for r in c["results"] if r["passed"])
        self.assertEqual(winner["config"], LOCK["contract"])
        self.assertEqual(winner["selection"], "retrospective")

    def test_future_feature_isolation(self):
        src = {}
        for symbol in ASSETS:
            with np.load(WORK / (symbol + ".summary.npz")) as f:
                for key in f.files:
                    src.setdefault(key, []).append(f[key][-2400:])
        v = {k: np.column_stack(x) for k, x in src.items()}
        old = extract(v)[0]
        v["c"][2200:] *= 3
        v["vol"][2200:] *= 4
        new = extract(v)[0]
        np.testing.assert_equal(old[:551], new[:551])
        self.assertFalse(np.array_equal(old[-1], new[-1], equal_nan=True))

    def test_stop_label(self):
        p = np.full((1440, 4), 100.0)
        p[245, 2] = 91.0
        p[246, 0] = 98.0
        p[247, 0] = 92.0
        y = label(p, 4, 0.05, 0.12)
        self.assertAlmostEqual(
            y[1], (92 * 0.9998 * 0.999 / (100 * 1.0002 * 1.001) - 1) / 0.05
        )
        self.assertTrue(np.isnan(y[-1]))

    def test_missing_label(self):
        p = np.full((1440, 4), 100.0)
        p[245] = np.nan
        self.assertTrue(np.isnan(label(p, 4, 0.05, 0.12)[1]))

    def test_embargo_and_reloaded_forecasts(self):
        data = panel()
        for prefix in ["", "payoff-"]:
            rows = read(prefix + "training-early.json") + read(
                prefix + "training-late.json"
            )
            self.assertEqual(len(rows), 28)
            self.assertEqual(rows[-1]["until"], "2026-12-15T00:00Z")
            for row in rows:
                begin = np.datetime64(row["start"][:-1])
                self.assertLess(
                    np.datetime64(row["last_label"][:-1]),
                    begin - np.timedelta64(1, "D"),
                )
                name = row["fold"]
                model = OUT / (prefix + "models") / (name + ".npz")
                self.assertEqual(digest(model), row["sha256"])
                original = np.load(model.with_suffix(".npy"))
                i = minute(name) // (F * 60)
                valid = data["valid"][i : i + len(original)]
                x = data["X"][i : i + len(original)][valid][::70]
                with np.load(model) as weights:
                    pred = forecast(x, dict(weights))
                np.testing.assert_allclose(pred, original[valid][::70], atol=1e-6)

    def test_portable_model(self):
        x = panel()["X"][-15:].reshape(-1, 66)
        with np.load(OUT / "spot-forest.npz") as w:
            pred = predict(x, dict(w))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((abs(pred) <= 4).all())

    def test_reconcile_all_entries(self):
        # Independent decisions and exit-path check on the entire 2018–26 series.
        c = LOCK["contract"]
        prices = tapes(PRIOR, END)
        score = np.concatenate(
            [np.load(OUT / "earlier.npy"), common_scores(Inputs(DEV, END))]
        )
        cfg = params(c)
        d, log = replay(prices, signal(score, c), cfg, detail=True)
        self.assertEqual(audit(log, prices, PRIOR, d), 228)
        self.assertAlmostEqual(d[-1, 0], read("extension.json")["extended"]["equity"])
        self.assertEqual(d[-1, 14], 0)
        rejected = 0
        # Include all tradable opportunities between consecutive positions.
        ready = 0
        n = len(prices[0])
        eligible = np.flatnonzero((score > c["level"]).any(axis=1)) * F * 60 + 1
        for trade in log:
            k, entry, exit = map(int, trade[:3])
            for expected in eligible[np.searchsorted(eligible, ready) :]:
                # Skip entries outside the execution collar or missing an actual open.
                asset = int(
                    np.argmax(np.nan_to_num(score[(expected - 1) // (60 * F)], nan=-10))
                )
                px0 = prices[asset]
                ref = px0[expected - 2, 3] if expected > 1 else px0[0, 0]
                if px0[expected, 0] * 1.0002 <= ref * 1.005:
                    break
                rejected += 1
            self.assertEqual(entry, expected)
            self.assertEqual(
                k,
                int(np.argmax(np.nan_to_num(score[(entry - 1) // (60 * F)], nan=-10))),
            )
            p = prices[k]
            window = p[entry : min(entry + cfg["hold"], n)]
            stops = np.flatnonzero(window[:, 2] <= trade[4] * (1 - c["stop"]))
            targets = np.flatnonzero(window[:, 1] >= trade[4] * (1 + c["take"]))
            gaps = np.flatnonzero(~np.isfinite(window[:, 3]))
            down = np.flatnonzero(score[:, k] < c["threshold"]) * F * 60 + 1
            times = [entry + cfg["hold"], n - 5]
            for x in (stops, targets, gaps):
                if len(x):
                    times.append(entry + int(x[0]) + 2)
            if (down > entry).any():
                times.append(int(down[down > entry][0]))
            due = min(times)
            while not np.isfinite(p[due, 0]):
                due += 1
            self.assertEqual(exit, due)
            ready = exit + cfg["cool"]
        self.assertFalse(np.any((eligible >= ready) & (eligible < n - 60)))
        self.assertEqual(rejected, d[-1, 13])

    def test_ledger(self):
        for stage in ["early", "late", "full"]:
            r = next(x for x in read("consensus.json")["results"] if x["passed"])[stage]
            with (
                OUT / "ledgers" / (LOCK["strategy_id"] + "-" + stage + "-trades.csv")
            ).open() as f:
                trades = list(csv.DictReader(f))
            self.assertAlmostEqual(
                sum(float(t["net"]) for t in trades) + CASH, r["equity"]
            )
            self.assertAlmostEqual(sum(float(t["fees"]) for t in trades), r["fees"])
            self.assertAlmostEqual(r["pnl"], r["btc"] + r["eth"])


if __name__ == "__main__":
    unittest.main()
