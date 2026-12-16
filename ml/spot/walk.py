"""Re-select the nine-forest rule every January using only earlier years."""

from concurrent.futures import ThreadPoolExecutor
from math import ceil
import json
import numpy as np
from context import DEV, END, OUT, HERE, read, minute, save
from consensus import variants, signal, params, common_scores
from rules import Inputs
from finalists import evaluate
from search import identifier, save_csv


def select(year, rules):
    end = minute(str(year) + "-01-01")
    x = Inputs(DEV, end)
    scores = common_scores(x)
    assert scores.shape == ((end - DEV) // 240, 2)

    def test(c):
        r = evaluate(x, signal(scores, c), params(c))
        ok = (
            r["cagr"] >= 0.1
            and min(r["btc"], r["eth"], r["stress"]) > 0
            and max(r["dd"], r["stress_dd"]) < 0.25
            and not (r["halted"] or r["stress_halt"])
            and r["years"] >= ceil(0.8 * (year - 2020))
            and r["trades"] >= 8 * (year - 2020)
        )
        return dict(
            id=identifier(c),
            config=c,
            ok=bool(ok),
            score=r["stress_cagr"] - 0.3 * r["dd"],
        )

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(test, rules))
    grid = np.arange(len(rules)).reshape((3, 3, 5, 3, 3, 3))
    for i, point in enumerate(np.ndindex(grid.shape)):
        group = [results[i]]
        for j, n in enumerate(grid.shape):
            for step in (-1, 1):
                if 0 <= point[j] + step < n:
                    group.append(
                        results[
                            int(grid[point[:j] + (point[j] + step,) + point[j + 1 :]])
                        ]
                    )
        results[i].update(
            floor=float(np.quantile([r["score"] for r in group], 0.25)),
            nearby=float(np.mean([r["ok"] for r in group])),
        )
    pick = max(results, key=lambda x: (x["ok"], x["floor"], x["nearby"], x["id"]))
    pick.update(
        year=year,
        n_eligible=sum(x["ok"] for x in results),
        training_through=str(year - 1) + "-12-31",
    )
    if year == 2025:
        assert pick["id"] == read("consensus-lock.json")["selected"]["id"]
    return pick


def main():
    all_rules = list(variants())
    assert len(all_rules) == 1215
    choices = []
    for year in range(2022, 2027):
        choice = select(year, all_rules)
        print(choice, flush=True)
        choices.append(choice)
    save("walk-choices.json", choices)
    frozen = json.loads((HERE / "frozen.json").read_text())["contract"]
    assert (
        identifier(frozen)
        == json.loads((HERE / "frozen.json").read_text())["strategy_id"]
    )
    rows = []
    for pick in choices:
        y = pick["year"]
        a = minute(str(y) + "-01-01")
        b = min(END, minute(str(y + 1) + "-01-01"))
        x = Inputs(a, b)
        scores = common_scores(x)

        def run(c):
            return evaluate(x, signal(scores, c), params(c))

        p = run(pick["config"])
        f = run(frozen)
        for high in [False, True]:
            k = "stress" if high else "net"
            d = "stress_dd" if high else "dd"
            rows.append(
                dict(
                    year=y,
                    case="stress" if high else "base",
                    id=pick["id"],
                    qualified=pick["ok"],
                    n_eligible=pick["n_eligible"],
                    prior=p[k],
                    prior_dd=p[d],
                    retrospective=f[k],
                    retrospective_dd=f[d],
                )
            )
    save_csv(OUT / "walk.csv", rows)
    for k in ("base", "stress"):
        print(
            k,
            [
                (c, round(sum(r[c] for r in rows if r["case"] == k) / 5, 5))
                for c in ["prior", "retrospective"]
            ],
        )


if __name__ == "__main__":
    main()
