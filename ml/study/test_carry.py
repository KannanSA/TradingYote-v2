"""Check settlement history and cash flows independently of the rule ranking."""

import json
import unittest
import numpy as np
from unittest.mock import patch
from common import WORK, ASSETS
import carry
from carry import CAP, CONTROL, P, asset_path, inputs, tape, hour


def artificial(n=96, positive=True):
    # Constant mark and prices. Pre-entry rate at time zero cannot be earned.
    rows = [
        [
            40000.0,
            40000.0,
            40000.0,
            40000.0,
            40000.0,
            40000.0,
            (4 if positive else -4) if t % 8 == 0 else 0.0,
            0.0,
        ]
        for t in range(n)
    ]
    return rows, [1.0] * (n // 24)


class Funding(unittest.TestCase):
    def replay(self, rows, cost=(0, 0, 0)):
        with patch.object(carry, "tape", return_value=rows):
            return asset_path(0, CONTROL, "2025-01-01", "2025-01-05", cost)

    def test_sign_and_no_early_credit(self):
        for sign in [1, -1]:
            path, trades, summary = self.replay(artificial(positive=sign == 1))
            self.assertEqual(len(trades), 1)
            self.assertEqual(trades[0]["qty"], 0.003)
            self.assertAlmostEqual(summary["funding"], sign * 11 * 4 * 0.003)
            self.assertAlmostEqual(path[-1], CAP / 2 + summary["funding"])

    def test_both_legs_cost_money(self):
        path, trades, summary = self.replay(artificial(), P["base_bps"])
        self.assertAlmostEqual(summary["fees"], 0.36)
        self.assertAlmostEqual(summary["slippage"], 0.096)
        self.assertAlmostEqual(path[-1] - CAP / 2, summary["funding"] - 0.456)

    def test_isolated_margin(self):
        rows = artificial()
        rows[0][4][4] = 140000.0
        _, _, r = self.replay(rows)
        self.assertGreater(r["margin_breaches"], 0)

    def test_missing_open(self):
        rows = artificial()
        rows[0][2][0] = np.nan
        _, trades, _ = self.replay(rows)
        self.assertEqual(trades[0]["entry"], "2025-01-02T02Z")

    def test_decision_only_uses_previous_rates(self):
        for symbol in ASSETS:
            d = inputs(symbol, P["end"])
            first = hour(P["confirmation"])
            _, means = tape(symbol, P["confirmation"], P["end"], 60)
            for day in range(len(means)):
                end = first + 24 * day
                self.assertAlmostEqual(
                    means[day],
                    d[end - 179 * 8 : end + 1 : 8, 7].mean() * 10000,
                    places=8,
                )

    def test_no_cash_leakage(self):
        for name in ["confirm", "develop"]:
            report = json.loads((WORK / f"carry-{name}.json").read_text())
            self.assertAlmostEqual(report["pnl"], report["btc"] + report["eth"])
            self.assertAlmostEqual(
                report["baseline"]["pnl"],
                json.loads((WORK / "audit.json").read_text())[f"simple-{name}"][
                    "spot0"
                ],
            )
            self.assertAlmostEqual(
                report["pnl"],
                json.loads((WORK / "audit.json").read_text())[name]["spot0"],
            )


if __name__ == "__main__":
    unittest.main()
