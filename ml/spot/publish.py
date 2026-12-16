"""Build a portable report with equity curves, fee tests and local trade history."""

import json, csv
from context import ROOT, HERE, OUT, CASH, read, DEV, END
from confirm import bench
from broker import tapes
from extend import START, LOCK
from finalists import STAGES


def rows(p):
    with (OUT / "ledgers" / p).open() as f:
        return list(csv.DictReader(f))


def main():
    result = read("consensus.json")
    candidate = next(x for x in result["results"] if x["id"] == LOCK["strategy_id"])
    before = read("extension.json")
    stress = read("stress.json")
    frames = {}
    for stage, (a, b) in dict(
        STAGES, earlier=(START, DEV), extended=(START, END)
    ).items():
        name = candidate["id"] + "-" + stage if stage in STAGES else stage
        r = candidate[stage] if stage in STAGES else before[stage]
        daily = rows(name + "-daily.csv")
        trades = rows(name + "-trades.csv")

        def pack(k):
            return [round(float(x[k]), 6) for x in daily]

        equity = [pack("balance"), pack("high_cost")]
        baseline = bench(tapes(a, b)).round(6).tolist()
        assert len(daily) == len(baseline) and len(trades) == r["trades"]
        frames[stage] = dict(
            first=daily[0]["day"],
            last=daily[-1]["day"],
            stats=r,
            eq=equity,
            benchmark=baseline,
            trades=[
                [
                    x["symbol"][:3],
                    x["entry_minute"][:10],
                    x["exit_minute"][:10],
                    x["reason"],
                    float(x["fees"]),
                    float(x["net"]),
                ]
                for x in trades
            ],
        )

    def compact(model):
        return dict(
            name=model["config"]["family"],
            early=model["early"]["cagr"],
            late=model["late"]["net"],
            stress=model["late"]["stress"],
            dd=model["late"]["dd"],
        )

    with (OUT / "walk.csv").open() as f:
        walks = list(csv.DictReader(f))
    assert len(walks) == 10
    figures = dict(
        walk=walks,
        base=CASH,
        frames=frames,
        finalists=[compact(m) for m in read("finalists.json")],
        stress=stress,
    )
    style = (
        (HERE.parent / "study/report.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    target = ROOT / "dashboard/public/spot.html"
    target.write_text(
        (HERE / "report.html")
        .read_text()
        .replace("/*BASE*/", style)
        .replace(
            "/*DATA*/null", json.dumps(figures, separators=(",", ":"), allow_nan=False)
        )
    )
    print(target, target.stat().st_size)


if __name__ == "__main__":
    main()
