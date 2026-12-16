"""Re-select only on prior years. Never import the retrospective winner into a selector."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import tempfile, os, json
import numpy as np
import learning, trend, rotation, mixture, committee
from arena import BASE, DEV, LAST, OUT, Tape, index, write, savecsv, screen
from judge import run, PLAN

FAMILIES = {
    "trend": trend.candidates,
    "learning": learning.candidates,
    "rotation": rotation.candidates,
    "rebound": rotation.rebound_candidates,
    "protection": learning.protection,
    "mixture": mixture.candidates,
}
YEARS = range(2022, 2027)


def elect(t, stop, folder):
    # Each ranking is rebuilt including committee members from scratch.
    for name, generator in FAMILIES.items():
        screen(name, generator, stop=stop, output=folder)
    screen(
        "committee",
        lambda tape: committee.candidates(tape, folder),
        stop=stop,
        output=folder,
    )
    finalists = []
    count = 0
    for name in committee.TRACKS + ["committee"]:
        d, weights = committee.frozen(name, folder)
        count += d["n"]
        for row in d["frozen"]:
            if not row["low"] and row["id"] != d["primary"]["id"]:
                continue
            w = weights[row["id"]]
            worst = max(run(t, w, DEV, stop, h)[0] for h in [False, True])
            ok = (
                worst <= PLAN["max_minute_close_dd"]
                and min(row["multiple"], row["stress_multiple"]) > 1
                and row["fills"] >= PLAN["min_trades"]
            )
            finalists.append((ok, row["rank"], row, w, worst))
    assert count == 23848
    ok, _, r, w, loss = max(finalists, key=lambda x: x[:2])
    return dict(
        id=r["id"],
        family=r["track"],
        spec=json.loads(r["spec"]),
        qualified=ok,
        qualifiers=sum(int(z[0]) for z in finalists),
        count=count,
        prior_dd=loss,
        prior_net=r["net"],
    ), w


def annual(year):
    t = Tape()
    a = index(str(year) + "-01-01")
    b = min(LAST, index(str(year + 1) + "-01-01"))
    assert a < b
    with (
        tempfile.TemporaryDirectory(dir=OUT) as scratch,
        open(os.devnull, "w") as sink,
        redirect_stdout(sink),
    ):
        choice, allocation = elect(t, a, Path(scratch))
    if year == 2025:
        assert (
            choice["id"] == json.loads((OUT / "main-lock.json").read_text())["primary"]
        )
    # Keep choices even if the training criteria missed. Never promote the runner-up.
    choice["year"] = year
    choice["last_training_day"] = str(t.time[a - 1])[:10]
    assert choice["last_training_day"] == str(year - 1) + "-12-31"
    write(OUT / f"choice-{year}.json", choice)
    print(year, choice, flush=True)
    return allocation[a:b]


def run_all():
    with ProcessPoolExecutor(3) as executor:
        weights = list(executor.map(annual, YEARS))
    start = index("2022-01-01")
    w = np.zeros((LAST, 2))
    w[start:] = np.vstack(weights)
    np.save(OUT / "walk-targets.npy", w)
    export()


def export():
    t = Tape()
    w = np.load(OUT / "walk-targets.npy")
    hold = np.full_like(w, 0.5)
    retro = np.load(OUT / "targets.npy")
    rows = []
    for year in list(YEARS) + ["all"]:
        a = index(str(2022 if year == "all" else year) + "-01-01")
        b = LAST if year == "all" else min(LAST, index(str(year + 1) + "-01-01"))
        pick = (
            json.loads((OUT / f"choice-{year}.json").read_text())
            if year != "all"
            else {}
        )
        for high in (False, True):
            r = dict(
                year=year,
                case="stress" if high else "base",
                id=pick.get("id"),
                track=pick.get("family"),
                qualified=pick.get("qualified"),
                n_eligible=pick.get("qualifiers"),
            )
            for label, allocation in [
                ("prior", w),
                ("retrospective", retro),
                ("hold", hold),
            ]:
                dd, eq, _ = run(t, allocation, a, b, high)
                r[label] = float(eq[-1] / BASE - 1)
                r[label + "_dd"] = dd
            rows.append(r)
            print(r, flush=True)
    savecsv(OUT / "walk.csv", rows)


if __name__ == "__main__":
    run_all()
