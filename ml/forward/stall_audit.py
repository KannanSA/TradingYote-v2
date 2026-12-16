"""Read the stop-lab daily CSV without importing or changing any trial code.

Count dates strictly after the final change in each strategy's closing value.
The CSV reports scaled targets and lacks inventory and fill records. Blocked
orders are inferred by applying the cash-only entry rules to these targets.
Hold return measures growth of the existing benchmark from that same close.
"""

import csv
import datetime as dt
import json
import math
from pathlib import Path

DAILY = Path(__file__).resolve().parents[2] / "work/forward-test/lab/daily.csv"
MODELS = ("ensemble", "trend", "rotation", "forest")
BAND = 0.02
MINIMUM = 5.0


def _summary(rows, arm, benchmark):
    i = len(rows) - 1
    while i and rows[i - 1][arm] == rows[i][arm]:
        i -= 1
    anchor = rows[i]
    tail = rows[i + 1 :]
    balance = anchor[arm]
    targets = [max(r["btc"], r["eth"]) for r in tail]
    below_band = [x for x in targets if 0 < x < BAND]
    # Two assets below 2% apiece always leave enough cash for buy fees.
    enough = [x for x in below_band if x * balance >= MINIMUM]
    zero = targets.count(0)
    # If neither drawdown ever reached 24%, both 4x cushion caps were
    # positive. Finite volatility scaling also preserves nonzero votes.
    positive_cap = all(max(r["dd"], r["stress_dd"]) < 0.24 for r in tail)
    return {
        "last_change": anchor["utc"] if i else None,
        "anchor_close": anchor["utc"],
        "through": rows[-1]["utc"],
        "flat_days": len(tail),
        "balance": balance,
        "hold_return": rows[-1][benchmark] / anchor[benchmark] - 1,
        "nonzero_days": len(tail) - zero,
        "below_band_days": len(below_band),
        "blocked_ge5_days": len(enough),
        "below_minimum_days": len(below_band) - len(enough),
        "at_or_above_band_days": sum(x >= BAND for x in targets),
        "zero_target_days": zero,
        "signal_free_days": zero if positive_cap else None,
        "max_asset_weight": max(targets, default=0.0),
        "max_total_weight": max((r["btc"] + r["eth"] for r in tail), default=0.0),
        "min_active_largest_leg": min(
            (x * balance for x in targets if x > 0), default=None
        ),
        "band_usdt": BAND * balance,
        "additional_stop_triggers": rows[-1]["stops_" + arm] - anchor["stops_" + arm],
    }


def audit(path=DAILY):
    """Return base and stress findings by model, with returns as fractions."""
    groups = {k: [] for k in MODELS}
    with Path(path).open(newline="") as src:
        for raw in csv.DictReader(src):
            date = dt.date.fromisoformat(raw["utc"])
            rows = groups[raw["model"]]
            if rows and (date - dt.date.fromisoformat(rows[-1]["utc"])).days != 1:
                raise ValueError("Expected consecutive daily records per model")
            r = {
                k: float(raw[k])
                for k in (
                    "btc",
                    "eth",
                    "base",
                    "hold",
                    "stress",
                    "hold_stress",
                    "dd",
                    "stress_dd",
                )
            }
            if (
                not all(math.isfinite(x) for x in r.values())
                or min(r[k] for k in ("base", "hold", "stress", "hold_stress")) <= 0
                or min(r["btc"], r["eth"]) < 0
                or r["btc"] + r["eth"] > 1 + 1e-10
                or not (0 <= r["dd"] <= 1 and 0 <= r["stress_dd"] <= 1)
            ):
                raise ValueError("Invalid values on " + str(date))
            rows.append(
                dict(
                    r,
                    utc=str(date),
                    stops_base=int(raw["stops_base"]),
                    stops_stress=int(raw["stops_stress"]),
                )
            )
    if (
        not all(groups.values())
        or len({(rows[0]["utc"], rows[-1]["utc"]) for rows in groups.values()}) != 1
    ):
        raise ValueError("Expected four complete series with identical dates")
    return {
        name: {
            "base": _summary(rows, "base", "hold"),
            "stress": _summary(rows, "stress", "hold_stress"),
        }
        for name, rows in groups.items()
    }


if __name__ == "__main__":
    print(json.dumps(audit(DAILY), indent=2, allow_nan=False))
