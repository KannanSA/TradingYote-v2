"""Exact minute drawdowns and independently restarted rolling buy-and-hold comparisons."""

from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json, sys
import numpy as np
from arena import (
    BASE,
    OUT,
    DEV,
    HOLD,
    LAST,
    HERE,
    write,
    sha,
    replay,
    passive,
    dates,
    returns,
    savecsv,
    Tape,
    maximum_dd,
)
from committee import frozen, TRACKS

PLAN = json.loads((HERE / "protocol.json").read_text())
NAMES = TRACKS + ["committee"]
STAGES = {"early": (DEV, HOLD), "late": (HOLD, LAST), "full": (DEV, LAST)}


@lru_cache(None)
def marker():
    fn = ct.CDLL(str(OUT / "portfolio.so")).draw
    p = ct.c_void_p
    fn.argtypes = [
        p,
        p,
        ct.c_int,
        p,
        p,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        p,
    ]
    fn.restype = ct.c_double
    return fn


def run(t, w, a, b, stress=False, detail=False, delay=None):
    lag = delay or (5 if stress else 1)
    eq, states, fills = replay(t, w, a, b, stress, True, delay=lag)
    p, q = (z[a * 240 : b * 240] for z in t.px)
    track = np.empty(len(p)) if detail else None
    dd = marker()(
        p.ctypes.data,
        q.ctypes.data,
        b - a,
        states.ctypes.data,
        fills.ctypes.data,
        lag,
        float(eq[-1]),
        BASE,
        0.0015 if stress else 0.001,
        0.0005 if stress else 0.0002,
        track.ctypes.data if detail else None,
    )
    if detail:
        np.testing.assert_allclose(track[-1], eq[-1])
        np.testing.assert_allclose(dd, maximum_dd(track))
        return track, states, fills
    return dd, eq, states[-1]


def months(t, start, end):
    k = np.arange(start, end - 365 * 6 + 1, 6)
    return k[t.time[k].astype("datetime64[M]") == t.time[k].astype("datetime64[D]")]


def sliding(t, w, starts, stress):
    return np.array(
        [
            replay(t, w, int(i), int(i + 365 * 6), stress)[0][-1] / BASE - 1
            for i in starts
        ]
    )


def snapshot(names):
    return {name: sha(OUT / name / "selection.json") for name in names}


def lock(t, names=NAMES, tag="main"):
    allrows = []
    for name in names:
        d, weights = frozen(name)
        for row in d["frozen"]:
            if not row["low"] and row["id"] != d["primary"]["id"]:
                continue
            item = row.copy()
            item["track_leader"] = item["id"] == d["primary"]["id"]
            item["minute"] = run(t, weights[row["id"]], DEV, HOLD)[0]
            item["stress_minute"] = run(t, weights[row["id"]], DEV, HOLD, True)[0]
            item["eligible"] = bool(
                max(item["minute"], item["stress_minute"])
                <= PLAN["max_minute_close_dd"]
                and min(item["multiple"], item["stress_multiple"]) > 1
                and item["fills"] >= PLAN["min_trades"]
            )
            allrows.append(item)
    allrows.sort(key=lambda r: (r["eligible"], r["rank"]), reverse=True)
    record = {
        "sources": snapshot(names),
        "plan": sha(HERE / "protocol.json"),
        "primary": allrows[0]["id"],
        "rows": allrows,
    }
    path = OUT / (tag + "-lock.json")
    if path.exists():
        assert json.loads(path.read_text()) == record
    write(path, record)
    print(
        "Frozen",
        tag,
        len(allrows),
        "eligible",
        sum(r["eligible"] for r in allrows),
        "primary",
        allrows[0],
        flush=True,
    )


def report(t, w, a, b, stress, ref):
    dd, eq, last = run(t, w, a, b, stress)
    year = dates(a, b)[1]
    totals = returns(eq, year)
    limits = returns(ref, year)
    r = dict(
        net=float(eq[-1] / BASE - 1),
        excess=float((eq[-1] - ref[-1]) / BASE),
        multiple=float(eq[-1] / ref[-1]),
        wins=int(np.count_nonzero(totals > limits)),
        years=int(np.count_nonzero(totals > 0)),
        dd=dd,
        fees=float(last[4]),
        slip=float(last[5]),
        fills=int(last[6]),
        skipped=int(last[7]),
    )
    r.update({str(t.time[a + i])[:4]: float(v) for i, v in zip(year, totals)})
    return r


def evaluate(t, names=NAMES, tag="main"):
    record = json.loads((OUT / (tag + "-lock.json")).read_text())
    assert record["sources"] == snapshot(names) and record["plan"] == sha(
        HERE / "protocol.json"
    )
    allw = {k: v for name in names for k, v in frozen(name)[1].items()}
    starts = months(t, DEV, LAST)
    bhold = np.full_like(t.close, 0.5)
    refs = {
        (k, h): passive(t, a, b, h)
        for k, (a, b) in STAGES.items()
        for h in [False, True]
    }
    base = [sliding(t, bhold, starts, h) for h in [False, True]]

    def judge(r):
        w = allw[r["id"]]
        d = {
            k: r[k] for k in ["track", "id", "eligible", "track_leader", "rank", "spec"]
        }
        d["primary"] = d["id"] == record["primary"]
        passed = True
        for h in [False, True]:
            prefix = "stress_" if h else ""
            for k, (a, b) in STAGES.items():
                z = report(t, w, a, b, h, refs[k, h])
                d.update({prefix + k + "_" + i: v for i, v in z.items()})
                passed &= (
                    z["dd"] <= PLAN["max_minute_close_dd"]
                    and z["multiple"] > 1
                    and z["net"] > 0
                    and z["fills"] >= PLAN["min_trades"]
                )
                if k == "full":
                    passed &= z["wins"] >= PLAN["annual_wins"]
            rs = sliding(t, w, starts, h)
            d[prefix + "rolling_wins"] = int(np.count_nonzero(rs > base[h]))
            d[prefix + "rolling_count"] = len(starts)
            d[prefix + "rolling"] = float(np.mean(rs > base[h]))
            d[prefix + "rolling_med"] = float(np.median(rs - base[h]))
            passed &= d[prefix + "rolling"] >= PLAN["min_rolling_share"]
        d["passed"] = bool(passed)
        return d

    with ThreadPoolExecutor(5) as workers:
        rows = list(workers.map(judge, record["rows"]))
    savecsv(OUT / (tag + "-review.csv"), rows)
    write(OUT / (tag + "-review.json"), rows)
    for r in rows:
        if r["primary"] or r["track_leader"] or r["passed"]:
            print(
                "final",
                r["id"],
                r["track"],
                r["primary"],
                r["full_net"],
                r["full_wins"],
                r["full_dd"],
                r["late_net"],
                r["rolling"],
                r["stress_rolling"],
                r["passed"],
            )
    print("total", len(rows), "passed", sum(r["passed"] for r in rows))


if __name__ == "__main__":
    t = Tape()
    if sys.argv[1] == "lock":
        lock(t)
    elif sys.argv[1] == "evaluate":
        evaluate(t)
    elif sys.argv[1] == "guard":
        lock(t, ["regime"], "guard")
        evaluate(t, ["regime"], "guard")
    else:
        raise ValueError("choose lock, evaluate or guard")
