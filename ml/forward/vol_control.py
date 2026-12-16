"""Historical control only. Isolate the effect of the peak guard on 25% vol sizing."""

import csv
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from . import lab
from .archive import STATE, digest, load_minutes, write
from .book import COSTS, DAY, EPOCH, START
from .fast_engine import (
    BAR,
    NAMES,
    ORIGIN,
    benchmark,
    forecasts,
    portfolios,
    step,
    targets,
)
from .fast_paper import OUT, Trial
from .fund_index import dollars
from .recovery_lab import summary
from .vol_target import VolPaper, size

DEST = OUT / "uncapped"


def run():
    DEST.mkdir(exist_ok=True)
    t = Trial(STATE)
    live = VolPaper(t)
    t.db.close()
    source = json.loads((OUT / "latest.json").read_text())
    industry = json.loads((OUT / "industry.json").read_text())
    end = dt.date.fromisoformat(source["through"])
    tape, valid, seed = load_minutes()
    if seed != json.loads((STATE / "seed.json").read_text()):
        raise ValueError("Changed seed")
    tape, valid = lab.extend(tape, valid, end)
    close = tape[BAR * 2 - 1 :: BAR, 3]
    signals = forecasts(close)["full"]
    books = portfolios(["full"])
    hold = benchmark()
    dates = []
    series = {k: {m: [] for m in COSTS} for k in (*NAMES, "hold")}
    exposures = {k: {m: [] for m in COSTS} for k in NAMES}
    first = (lab.FIRST - START).days * DAY
    origin = (START - EPOCH).days * DAY
    temp = DEST / "daily.tmp"
    with temp.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "date_utc",
                "strategy",
                "costs",
                "net_value",
                "buy_hold",
                "max_drawdown",
                "fraction_invested",
                "fills",
                "paid_cost",
            ]
        )
        for i in range(first, len(tape), BAR):
            j = (i + origin) // BAR - ORIGIN - 1
            assert (j + 2) * BAR == i
            risk = size(signals[j], close[: j + 1])
            weights = targets(books, {"full": risk})
            step(
                books,
                hold,
                tape[i : i + BAR],
                valid[i : i + BAR],
                i + origin,
                i + origin + 5,
                i == first,
                weights,
            )
            if (i + BAR) % DAY:
                continue
            date = START + dt.timedelta(days=i // DAY)
            dates.append(date)
            for m, h in hold.items():
                series["hold"][m].append(h.end)
                for n, arms in books["full"].items():
                    a = arms[m]
                    if a.qty.min() < 0 or a.cash < 0 or not np.isfinite(a.end):
                        raise ValueError("Invalid spot account")
                    exposure = 1 - a.cash / a.end
                    series[n][m].append(a.end)
                    exposures[n][m].append(exposure)
                    w.writerow(
                        [date, n, m, a.end, h.end, a.dd, exposure, a.fills, a.cost]
                    )
    rows = {}
    for n, arms in books["full"].items():
        rows[n] = {}
        for m, a in arms.items():
            if abs(hold[m].end - source["hold"][m]["end"]) > 1e-8:
                raise ValueError("Benchmark mismatch")
            values = series[n][m]
            s = summary(dates, values, series["hold"][m], a.report(), exposures[n][m])
            s["recent"] = a.end / values[-366] - 1
            levels = {
                str(d.year): v
                for d, v in zip(dates, values, strict=True)
                if d.day == 31 and d.month == 12
            }
            usd = dollars(levels, industry["fx"])
            s["fund_years_usd"] = usd
            s["fund_total_usd"] = math.prod(1 + r for r in usd.values()) - 1
            s["fund_wins"] = sum(
                int(v > industry["years"][yr]) for yr, v in usd.items()
            )
            rows[n][m] = s
            print(
                "uncapped",
                n,
                m,
                f"{a.end:.2f} USDT net {s['net']:+.2%} DD {s['dd']:.4%} capture {s['up_capture']:.1%} avg {s['avg_exposure']:.1%} quarters {s['wins']} USD22–25 {s['fund_total_usd']:+.2%} last {s['last_change']}",
                flush=True,
            )
    temp.replace(DEST / "daily.csv")
    result = {
        "id": live.id,
        "code": digest(Path(__file__)),
        "hash": digest(DEST / "daily.csv"),
        "rows": rows,
        "start": str(lab.FIRST),
        "through": str(end),
    }
    file = DEST / f"{end}.json"
    if file.exists():
        if json.loads(file.read_text()) != result:
            raise ValueError("Changed volatility-only control")
    else:
        write(file, result, once=True)
    write(DEST / "latest.json", result)


if __name__ == "__main__":
    run()
