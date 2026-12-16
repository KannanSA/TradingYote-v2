"""Exploratory retrospective diagnostics. These comparisons are not new validation."""

import csv, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from context import DEV, HOLD, END, OUT, CASH, read
from rules import Inputs, risk
from finalists import evaluate, passes
from search import save_csv
from confirm import bound


def main():
    late = Inputs(HOLD, END)
    full = Inputs(DEV, END)
    rows = list(csv.DictReader((OUT / "initial.csv").open()))
    start = {r["id"]: r for r in read("lock.json")["finalists"]}

    def test(row):
        c = json.loads(row["config"])
        x = evaluate(late, late.signals(c), risk(c["risk"]), True)
        path = x.pop("path")
        x.pop("high")
        x.pop("ledger")
        p = bool(row["pass_dev"] == "True" and passes(x, "late"))
        s = dict(
            id=row["id"],
            family=row["family"],
            earlier=float(row["cagr"]),
            early_pass=row["pass_dev"] == "True",
            finalist=row["id"] in start,
            candidate=p,
            **x,
        )
        s["config"] = row["config"]
        s["full_cagr"] = s["full_dd"] = s["low"] = s["upper"] = None
        s["ok"] = False
        if p:
            ci = bound(np.diff(np.r_[CASH, path]) / np.r_[CASH, path[:-1]], 30)
            f = evaluate(full, full.signals(c), risk(c["risk"]))
            s.update(
                full_cagr=f["cagr"],
                full_dd=f["dd"],
                low=ci["low"],
                upper=ci["high"],
                ok=bool(ci["low"] > 0 and passes(f, "full")),
            )
        return s

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(test, rows))
    save_csv(OUT / "exploratory.csv", results)
    eligible = [r for r in results if r["early_pass"]]
    print(
        "initial / earlier passed / later filter / all",
        len(rows),
        len(eligible),
        sum(s["candidate"] for s in results),
        sum(s["ok"] for s in results),
        flush=True,
    )
    for r in sorted(
        eligible, key=lambda s: (s["ok"], s["candidate"], s["cagr"]), reverse=True
    )[:15]:
        print(
            r["id"],
            r["config"],
            [
                *[
                    round(100 * r[k], 2)
                    for k in ("earlier", "cagr", "net", "2025", "2026", "dd", "stress")
                ],
                r["quarters"],
                int(r["trades"]),
                round(r["btc"], 1),
                round(r["eth"], 1),
                r["low"],
            ],
        )


if __name__ == "__main__":
    main()
