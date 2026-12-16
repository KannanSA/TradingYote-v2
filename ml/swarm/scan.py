"""Repeated searches on already inspected dates. Keep complete rejection counts."""

import numpy as np
import hashlib, sys
from concurrent.futures import ThreadPoolExecutor
from arena import (
    DEV,
    LAST,
    OUT,
    Tape,
    BASE,
    dates,
    returns,
    encode,
    savecsv,
    replay,
    maximum_dd,
    passive,
    write,
)
from judge import run, STAGES, months, sliding, PLAN
from itertools import islice


def scan(track, generate):
    t = Tape()
    folder = OUT / track
    folder.mkdir(exist_ok=True)
    starts = months(t, DEV, LAST)
    base = [sliding(t, np.full_like(t.close, 0.5), starts, h) for h in (False, True)]
    ref = {
        (a, b, h): passive(t, a, b, h)
        for a, b in STAGES.values()
        for h in (False, True)
    }

    def replay_one(task):
        cfg, w = task
        token = hashlib.sha256((track + encode(cfg)).encode()).hexdigest()[:14]
        w = np.ascontiguousarray(w, dtype=float)
        assert w.shape == t.close.shape and w.min() >= 0 and w.sum(1).max() <= 1.0000001
        w = w / np.maximum(1, w.sum(1, keepdims=True))
        row = {"id": token, "config": encode(cfg)}
        for stage in STAGES:
            for tag in ["base", "stress"]:
                for metric in ["net", "multiple", "draw_4h", "years", "dd", "fills"]:
                    row[stage + "_" + tag + "_" + metric] = None
        row.update(rolling=None, stress_rolling=None, stage=0, passed=False)
        for name in ["early", "full", "late"]:
            a, b = STAGES[name]
            for h in (False, True):
                eq, n = replay(t, w, a, b, h)
                key = name + ("_stress_" if h else "_base_")
                j = ref[a, b, h]
                row[key + "net"] = float(eq[-1] / BASE - 1)
                row[key + "multiple"] = float(eq[-1] / j[-1])
                row[key + "draw_4h"] = maximum_dd(eq)
                row[key + "years"] = int(
                    (returns(eq, dates(a, b)[1]) > returns(j, dates(a, b)[1])).sum()
                )
                row[key + "fills"] = n
                if eq[-1] <= max(j[-1], BASE) or n < 8 or row[key + "draw_4h"] > 0.25:
                    return row, None
                row["stage"] += 1
        for h in (False, True):
            dd, _, _ = run(t, w, DEV, LAST, h)
            key = "stress_" if h else "base_"
            row["full_" + key + "dd"] = dd
            if dd > 0.25:
                return row, None
            row["stage"] += 1
        for h in (False, True):
            for name in ["early", "late"]:
                a, b = STAGES[name]
                dd, _, _ = run(t, w, a, b, h)
                row[name + ("_stress_" if h else "_base_") + "dd"] = dd
                if dd > 0.25:
                    return row, None
            row["stage"] += 1
        for h in (False, True):
            rs = sliding(t, w, starts, h)
            row["stress_rolling" if h else "rolling"] = float(np.mean(rs > base[h]))
        row["passed"] = bool(
            min(row["rolling"], row["stress_rolling"]) >= PLAN["min_rolling_share"]
            and min(row["full_base_years"], row["full_stress_years"])
            >= PLAN["annual_wins"]
        )
        return row, w

    rows = []
    selected = {}
    it = generate(t)
    with ThreadPoolExecutor(6) as pool:
        while True:
            chunk = list(islice(it, 96))
            if not chunk:
                break
            for r, w in pool.map(replay_one, chunk):
                rows.append(r)
                if w is not None:
                    selected[r["id"]] = w
            if len(rows) % 1920 == 0:
                print(len(rows), len(selected), flush=True)
    assert len(set(r["id"] for r in rows)) == len(rows)
    savecsv(folder / "screen.csv", rows)
    clean = [r for r in rows if r["rolling"] is not None]
    clean.sort(
        key=lambda r: (
            r["passed"],
            min(r["full_base_years"], r["full_stress_years"]),
            min(r["rolling"], r["stress_rolling"]),
            r["early_stress_multiple"],
        ),
        reverse=True,
    )
    retained = clean[:100]
    np.savez_compressed(
        folder / "retained.npz", **{r["id"]: selected[r["id"]] for r in retained}
    )
    summary = dict(
        n=len(rows),
        low=len(clean),
        passing=sum(r["passed"] for r in clean),
        stages={n: sum(r["stage"] >= n for r in rows) for n in range(11)},
        retained=retained,
    )
    write(folder / "summary.json", summary)
    print(
        track, len(rows), len(clean), summary["passing"], summary["stages"], flush=True
    )
    for x in clean[:5]:
        print(
            x["config"],
            x["rolling"],
            x["stress_rolling"],
            x["full_base_net"],
            x["full_base_dd"],
            x["full_base_years"],
            x["full_stress_years"],
        )


if __name__ == "__main__":
    import regime, committee

    for name in sys.argv[1:]:
        scan(name, {"guarded": regime.candidates, "votes": committee.candidates}[name])
