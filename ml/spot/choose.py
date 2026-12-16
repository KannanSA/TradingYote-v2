"""Select a finalist per family without inspecting later returns."""

from concurrent.futures import ThreadPoolExecutor
import csv, json
import numpy as np
from context import DEV, HOLD, OUT, HERE, ROOT, save, digest, read
from screen import stats
from rules import Inputs, risk
from broker import replay, tapes
from search import save_csv


def perturb(c):
    params = risk(c["risk"])
    for amount in [0.85, 1.15]:
        for k in ["level", "hold", "cool", "stop", "take", "trail"]:
            if k == "level":
                yield k + str(amount), dict(c, level=c[k] * amount), params
            elif params[k]:
                yield (
                    k + str(amount),
                    c,
                    dict(params, **{k: type(params[k])(params[k] * amount)}),
                )


def snapshots():
    return {
        p.name: digest(p)
        for p in [
            HERE / "plan.json",
            HERE / "rules.py",
            HERE / "features.py",
            HERE / "learn.py",
            HERE / "labels.py",
            HERE / "choose.py",
            HERE / "screen.py",
            HERE.parent / "study/protocol.json",
            ROOT / "engine/backtest/portfolio.cpp",
            ROOT / "engine/backtest/spot_labels.cpp",
            OUT / "initial.csv",
            OUT / "training-early.json",
            OUT / "payoff-training-early.json",
            OUT / "panel.npz",
            OUT / "payoffs.npy",
        ]
    }


def main():
    src = Inputs(DEV, HOLD)
    px = tapes(DEV, HOLD)
    records = list(csv.DictReader((OUT / "initial.csv").open()))

    def score(row):
        c = json.loads(row["config"])
        trials = []
        for kind, cc, params in perturb(c):
            d, _ = replay(px, src.signals(cc), params, stress=True, delay=5)
            r = stats(d, DEV)
            trials.append(
                dict(
                    id=row["id"],
                    variation=kind,
                    cagr=r["cagr"],
                    sharpe=r["sharpe"],
                    worst=r["worst"],
                    years=r["years"],
                    max_dd=r["dd"],
                    halt=r["halted"],
                )
            )
        quality = [
            x["sharpe"] + 0.12 * x["years"] - 0.6 * x["max_dd"] + 0.8 * x["worst"]
            for x in trials
        ]
        good = sum(
            x["cagr"] > 0 and x["max_dd"] < 0.25 and not x["halt"] for x in trials
        ) / len(trials)
        rank = 0.35 * float(row["quality"]) + 0.65 * np.quantile(quality, 0.25)
        return dict(
            id=row["id"],
            family=c["family"],
            config=c,
            rank=float(rank),
            stable_fraction=good,
            median_stressed_cagr=float(np.median([t["cagr"] for t in trials])),
        ), trials

    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(score, [r for r in records if r["pass_dev"] == "True"]))
    candidates, sets = zip(*results)
    trials = [t for row in sets for t in row]
    save_csv(OUT / "checks.csv", trials)
    ordered = sorted(
        candidates,
        key=lambda row: (row["stable_fraction"] >= 0.8, row["rank"], row["id"]),
        reverse=True,
    )
    save_csv(
        OUT / "stability.csv",
        [dict(r, config=json.dumps(r["config"], sort_keys=True)) for r in ordered],
    )
    seen = set()
    chosen = []
    for row in ordered:
        if row["family"] not in seen:
            chosen.append(row)
            seen.add(row["family"])
    result = dict(
        method="Rank by stability under 15% parameter changes and five-minute, higher-cost replays. First is primary. Other families are secondary comparisons.",
        screened=len(records),
        profitable=sum(float(x["net"]) > 0 for x in records),
        advanced=len(ordered),
        perturbations=len(trials),
        primary=chosen[0]["id"],
        finalists=chosen,
        hashes=snapshots(),
        plan_sha256=digest(HERE / "plan.json"),
    )
    if (OUT / "lock.json").exists():
        assert read("lock.json") == result, (
            "Use a new YOTE_SPOT directory for a new study"
        )
    save("lock.json", result)
    print(len(records), len(ordered), len(trials), len(chosen), chosen[0], flush=True)


if __name__ == "__main__":
    main()
