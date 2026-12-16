"""Export audited account paths, year comparisons and 365-day restarts."""

import csv
import json
import numpy as np
from arena import (
    OUT,
    HERE,
    DEV,
    HOLD,
    LAST,
    BASE,
    Tape,
    index,
    savecsv,
    write,
    ROOT,
    dates,
    returns,
    maximum_dd,
)
from candidate import selected, ID
from judge import run, months, sliding


def main():
    t = Tape()
    w = selected(t)
    bh = np.full_like(w, 0.5)
    windows = months(t, DEV, LAST)
    rolling = [
        dict(start=str(t.time[i])[:10], last_day=str(t.time[i + 365 * 6 - 1])[:10])
        for i in windows
    ]
    performance = {}
    yearly = []
    curves = {}
    all_starts = []
    for stress in [False, True]:
        code = "stress" if stress else "base"
        first = sliding(t, w, windows, stress)
        ref = sliding(t, bh, windows, stress)
        for r, x, h in zip(rolling, first, ref):
            r[code] = float(x)
            r[code + "_benchmark"] = float(h)
        days = np.arange(DEV, LAST - 365 * 6 + 1, 6)
        p = t.prices(5 if stress else 1)
        days = days[np.isfinite(p[days, :2] + p[days + 365 * 6 - 1, 4:]).all(1)]
        net = sliding(t, w, days, stress)
        hold = sliding(t, bh, days, stress)
        all_starts.append(
            dict(
                cost=code,
                n=len(days),
                wins=int(sum(net > hold)),
                worst=float(net.min()),
                median_excess=float(np.median(net - hold)),
            )
        )
        for section, a, b in [
            ("full", DEV, LAST),
            ("late", HOLD, LAST),
            ("early", DEV, HOLD),
            ("earlier", index("2019-01-01"), DEV),
            ("extended", index("2019-01-01"), LAST),
        ]:
            tag = section + "_" + code
            dt, y, q, m, d = dates(a, b)
            values = {}
            outcomes = {}
            for name, allocation in [("strategy", w), ("benchmark", bh)]:
                track, states, log = run(t, allocation, a, b, stress, True)
                eq = track[1439::1440]
                annual = returns(track, y * 240 + 239)
                outcomes[name] = annual
                v = eq[-1]
                values[name] = dict(
                    net=v / BASE - 1,
                    annualised=float((v / BASE) ** (365.25 / len(eq)) - 1),
                    dd=maximum_dd(track),
                    balance=float(v),
                    fees=float(states[-1, 4]),
                    slip=float(states[-1, 5]),
                    fills=int(states[-1, 6]),
                    annual=annual.tolist(),
                    quarters=returns(track, q * 240 + 239).tolist(),
                )
                curves.setdefault(tag, {})[name] = eq.round(5).tolist()
                del track
            values["years"] = [str(dt[j])[:4] for j in y]
            values["annual_wins"] = int(
                np.sum(outcomes["strategy"] > outcomes["benchmark"])
            )
            values["first"] = str(dt[0])[:10]
            values["last"] = str(dt[-1])[:10]
            performance[tag] = values
            if section == "full":
                for year, v, h in zip(
                    values["years"], outcomes["strategy"], outcomes["benchmark"]
                ):
                    yearly.append(
                        dict(year=year, case=code, strategy=v, buy_hold=h, excess=v - h)
                    )
    savecsv(OUT / "annual.csv", yearly)
    savecsv(OUT / "windows.csv", rolling)
    savecsv(
        OUT / "equity.csv",
        [
            dict(
                date=str(t.time[i])[:10],
                **{
                    k + "_" + n: curves["full_" + k][n][j]
                    for k in ["base", "stress"]
                    for n in ["strategy", "benchmark"]
                },
            )
            for j, i in enumerate(range(DEV, LAST, 6))
        ],
    )
    report = dict(
        candidate=ID,
        starting=BASE,
        stats=performance,
        windows=rolling,
        every_day=all_starts,
        audit=json.loads((OUT / "audit.json").read_text()),
    )
    write(OUT / "results.json", report)
    with (OUT / "exposure.csv").open() as f:
        report["exposures"] = list(csv.DictReader(f))
    for row in report["exposures"]:
        if row["rule"] in ("50/50 hold", "target x 100%"):
            account = performance[row["period"] + "_" + row["costs"]][
                "strategy" if row["rule"].startswith("target") else "benchmark"
            ]
            np.testing.assert_allclose(float(row["max_drawdown"]), account["dd"])
            np.testing.assert_allclose(float(row["annualised"]), account["annualised"])
    with (OUT / "walk.csv").open() as f:
        report["walk"] = list(csv.DictReader(f))
    assert len(report["walk"]) == 12
    report["curves"] = curves
    css = (
        (ROOT / "ml/study/report.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    if (HERE / "report.html").exists():
        html = (
            (HERE / "report.html")
            .read_text()
            .replace("/*THEME*/", css)
            .replace(
                "/*DATA*/null",
                json.dumps(report, allow_nan=False, separators=(",", ":")),
            )
        )
        (ROOT / "dashboard/public/swarm.html").write_text(html)
    print(
        "Validated report", performance["full_base"]["strategy"]["balance"], all_starts
    )


if __name__ == "__main__":
    main()
