"""Use only pre-2025 paths for all model/rule selection."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from context import DEV, HOLD, OUT, P, CASH
from rules import Inputs, configurations, risk
from broker import replay, tapes
from search import identifier, report, returns, save_csv
import time


def stats(paths, start):
    r = report(paths, start)
    r.update(cagr=(r["equity"] / CASH) ** (365.25 / len(paths)) - 1)
    return r


def main():
    start = time.monotonic()
    source = Inputs(DEV, HOLD)
    px = tapes(DEV, HOLD)
    rules = list(configurations())
    assert len({identifier(c) for c in rules}) == len(rules)

    def run(c):
        cfg = risk(c["risk"])
        signal = source.signals(c)
        d, _ = replay(px, signal, cfg)
        high, _ = replay(px, signal, cfg, stress=True, delay=5)
        r = stats(d, DEV)
        s = stats(high, DEV)
        r.update(
            id=identifier(c),
            family=c["family"],
            config=json.dumps(c, sort_keys=True),
            stress=s["net"],
            stress_dd=s["dd"],
            stress_sharpe=s["sharpe"],
            stress_worst=s["worst"],
            stress_years=s["years"],
            stress_halt=s["halted"],
        )
        r["pass_dev"] = bool(
            r["cagr"] >= P["target_cagr"]
            and r["years"] >= P["min_early_positive_years"]
            and r["trades"] >= P["min_early_trades"]
            and min(r["btc"], r["eth"], s["net"]) > 0
            and max(r["dd"], s["dd"]) < P["max_drawdown"]
            and not (r["halted"] or s["halted"])
        )
        # Penalise fragile rules and losing years before the second-stage neighbourhood test.
        r["quality"] = (
            min(r["sharpe"], s["sharpe"])
            + 0.12 * s["years"]
            + 0.03 * r["quarters"]
            + 0.8 * min(r["worst"], s["worst"])
            - 0.6 * max(r["dd"], s["dd"])
        )
        return r, returns(d[:, 0])

    records = []
    print("Screening", len(rules), "strategies", flush=True)
    with ThreadPoolExecutor(10) as pool:
        for i, b in enumerate(pool.map(run, rules), 1):
            records.append(b)
            if i % 400 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)
    rows, paths = zip(*records)
    np.save(OUT / "initial_returns", np.stack(paths))
    save_csv(OUT / "initial.csv", list(rows))
    print(
        "screened",
        len(rows),
        "profitable",
        sum(r["net"] > 0 for r in rows),
        "passed",
        sum(r["pass_dev"] for r in rows),
        flush=True,
    )
    for family in sorted({r["family"] for r in rows}):
        members = [r for r in rows if r["family"] == family]
        print(
            family,
            len(members),
            sum(r["pass_dev"] for r in members),
            max(r["cagr"] for r in members),
        )


if __name__ == "__main__":
    main()
