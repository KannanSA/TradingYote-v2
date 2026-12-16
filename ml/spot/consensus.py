"""Post-selection robustness experiment. All periods are exploratory here.

Use the median of nine independently seeded forecasts instead of choosing a
favourable seed. The primary variant uses only early data for parameter selection.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import numpy as np
from context import DEV, HOLD, END, F, CASH, OUT, read, save, digest
from finalists import passes, STAGES, evaluate
from diagnostics import alternative, audit
from broker import replay, tapes
from rules import Inputs, risk
from confirm import bound
from search import returns, save_csv, periods, identifier


def common_scores(src):
    a = src.score("forest", "long")
    b = np.load(OUT / "retrained.npy")[
        :, (src.start - DEV) // (F * 60) : (src.end - DEV) // (F * 60)
    ]
    return np.median(np.concatenate([a[None], b]), axis=0)


def variants():
    for level, threshold, hours, cool, stop, take in product(
        [0.8, 1.0, 1.2],
        [-0.65, -0.35, -0.05],
        [72, 84, 96, 108, 120],
        [12, 24, 36],
        [0.045, 0.055, 0.065],
        [0.10, 0.135, 0.17],
    ):
        yield dict(
            level=level,
            threshold=threshold,
            hours=hours,
            cooldown=cool,
            stop=stop,
            take=take,
        )


def params(c):
    return dict(
        risk("move"),
        hold=c["hours"] * 60,
        cool=c["cooldown"] * 60,
        stop=c["stop"],
        take=c["take"],
    )


def signal(raw, c):
    return np.ascontiguousarray(
        np.where(raw > c["level"], raw + 1, np.where(raw < c["threshold"], -1.0, 0.0)),
        dtype="f4",
    )


def main():
    src = {k: Inputs(*v) for k, v in STAGES.items()}
    scores = {k: common_scores(i) for k, i in src.items()}
    all_rules = list(variants())
    # Map each rule to neighbours with a single setting changed by one grid step.
    grid = np.arange(len(all_rules)).reshape((3, 3, 5, 3, 3, 3))

    def run(c, k):
        return evaluate(src[k], signal(scores[k], c), params(c))

    def develop(c):
        d = run(c, "early")
        return dict(
            id=identifier(c),
            config=json.dumps(c, sort_keys=True),
            early=d["cagr"],
            early_stress=d["stress_cagr"],
            early_dd=d["dd"],
            early_years=d["years"],
            early_pass=passes(d, "early"),
        )

    with ThreadPoolExecutor(10) as pool:
        rows = list(pool.map(develop, all_rules))
    for idx, point in enumerate(np.ndindex(grid.shape)):
        peers = [idx]
        for j, n in enumerate(grid.shape):
            for step in [-1, 1]:
                if 0 <= point[j] + step < n:
                    peers.append(
                        int(grid[point[:j] + (point[j] + step,) + point[j + 1 :]])
                    )
        group = [rows[q] for q in peers]
        rows[idx]["floor"] = float(
            np.quantile([r["early_stress"] - 0.3 * r["early_dd"] for r in group], 0.25)
        )
        rows[idx]["early_neighbours"] = sum(r["early_pass"] for r in group) / len(group)
    chosen = max(
        rows,
        key=lambda r: (r["early_pass"], r["floor"], r["early_neighbours"], r["id"]),
    )
    lock = dict(
        selected=chosen.copy(),
        exploratory=True,
        count=len(rows),
        early_pass=sum(x["early_pass"] for x in rows),
        signal_hash=digest(OUT / "retrained.npy"),
    )
    if (OUT / "consensus-lock.json").exists():
        assert read("consensus-lock.json") == lock
    save("consensus-lock.json", lock)
    print(lock, flush=True)

    def later(i):
        r = rows[i]
        c = all_rules[i]
        # Only examine earlier qualifiers, plus the single locked representative.
        r.update(
            late=None,
            late_stress=None,
            late_dd=None,
            late_25=None,
            late_26=None,
            late_quarters=None,
            late_btc=None,
            late_eth=None,
            late_trades=None,
            low=None,
            full=None,
            full_dd=None,
            full_years=None,
            ok=False,
        )
        if not r["early_pass"] and r["id"] != chosen["id"]:
            return
        d = run(c, "late")
        r.update(
            late=d["cagr"],
            late_stress=d["stress_cagr"],
            late_dd=d["dd"],
            late_25=d["2025"],
            late_26=d["2026"],
            late_quarters=d["quarters"],
            late_btc=d["btc"],
            late_eth=d["eth"],
            late_trades=d["trades"],
        )
        if passes(d, "late") or r["id"] == chosen["id"]:
            full = run(c, "full")
            r.update(full=full["cagr"], full_dd=full["dd"], full_years=full["years"])
            if passes(full, "full") or r["id"] == chosen["id"]:
                daily, _ = replay(
                    tapes(HOLD, END), signal(scores["late"], c), params(c)
                )
                r["low"] = bound(returns(daily[:, 0]), 30)["low"]
                r["ok"] = bool(
                    passes(d, "late")
                    and passes(full, "full")
                    and r["early_pass"]
                    and r["low"] > 0
                )

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(later, range(len(rows))))
    save_csv(OUT / "consensus.csv", rows)
    survivors = [r for r in rows if r["ok"]]
    print("primary", chosen, "retrospective passes", len(survivors), flush=True)
    # Rank retrospective survivors by their development neighbourhood score. No further changes.
    picks = [chosen]
    if survivors:
        leader = max(
            survivors, key=lambda r: (r["floor"], r["early_neighbours"], r["id"])
        )
        if leader["id"] != chosen["id"]:
            picks.append(leader)
    results = []
    for row in picks:
        c = json.loads(row["config"])
        result = dict(
            id=row["id"],
            config=c,
            selection="early" if row["id"] == chosen["id"] else "retrospective",
            passed=row["ok"],
        )
        for k, inputs in src.items():
            s = signal(scores[k], c)
            cfg = params(c)
            d = evaluate(inputs, s, cfg, record=True)
            path, high, tr = d.pop("path"), d.pop("high"), d.pop("ledger")
            pct, log = replay(tapes(inputs.start, inputs.end), s, cfg, detail=True)
            audit(log, tapes(inputs.start, inputs.end), inputs.start, pct)
            dates, y, q, m = periods(inputs.start, len(path))
            d["quarterly"] = returns(path, q).tolist()
            if k == "late":
                d["interval"] = bound(returns(path), 30)
                for tag, delay, stress in [("base", 1, False), ("stress", 5, True)]:
                    x, _ = replay(alternative(), s, cfg, stress=stress, delay=delay)
                    d["usdc_" + tag] = x[-1, 0] / CASH - 1
            if k == "full":
                d["later_without_reset"] = path[-1] / path[(HOLD - DEV) // 1440 - 1] - 1
            result[k] = d
            name = row["id"] + "-" + k
            save_csv(OUT / f"ledgers/{name}-trades.csv", tr)
            save_csv(
                OUT / f"ledgers/{name}-daily.csv",
                [
                    dict(day=str(day), balance=v, high_cost=h)
                    for day, v, h in zip(dates, path, high)
                ],
            )
        results.append(result)
        print(
            row["id"],
            c,
            result["late"]["net"],
            result["late"]["interval"],
            result["full"]["cagr"],
            flush=True,
        )
    save(
        "consensus.json",
        dict(
            count=len(rows),
            early_pass=lock["early_pass"],
            n_pass=len(survivors),
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
