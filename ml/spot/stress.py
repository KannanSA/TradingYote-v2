"""Freeze all details before conducting secondary diagnostics and accounting checks."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import csv, json
from context import DEV, HOLD, END, F, OUT, CASH, save, read
from rules import Inputs, risk
from extend import LOCK
from consensus import common_scores, signal, params
from diagnostics import audit, alternative, summary
from search import save_csv, returns
from broker import replay, tapes
from select_candidate import max_test
from confirm import bound


def main():
    c = LOCK["contract"]
    cfg = params(c)
    src = Inputs(HOLD, END)
    x = common_scores(src)
    px = tapes(HOLD, END)
    sig = signal(x, c)
    d, t = replay(px, sig, cfg, detail=True)
    checked = audit(t, px, HOLD, d)
    original = next(
        r for r in read("consensus.json")["results"] if r["id"] == LOCK["strategy_id"]
    )
    assert abs(d[-1, 0] - original["late"]["equity"]) < 1e-7
    variants = []
    for param in ["level", "hours", "cooldown", "stop", "take", "threshold"]:
        for mult in (0.85, 1.15):
            opt = dict(c)
            opt[param] = opt[param] * mult
            cf = params(opt)
            cf.update(hold=round(cf["hold"]), cool=round(cf["cool"]))
            dd, _ = replay(px, signal(x, opt), cf, stress=True, delay=5)
            variants.append(summary(f"{param} x {mult}", dd, HOLD))
    extra = []
    for name, lag, high, usdc in [
        ("original", 1, False, False),
        ("costs_only", 1, True, False),
        ("five_minutes", 5, False, False),
        ("combined", 5, True, False),
        ("fifteen_minutes", 15, True, False),
        ("USDC", 1, False, True),
        ("USDC_combined", 5, True, True),
    ]:
        tape = alternative() if usdc else px
        dd, tt = replay(tape, sig, cfg, delay=lag, stress=high, detail=True)
        if name == "USDC":
            checked += audit(tt, tape, HOLD, dd)
        extra.append(summary(name, dd, HOLD))
    scores = Inputs(DEV, END)
    allseeds = np.concatenate(
        [scores.score("forest", "long")[None], np.load(OUT / "retrained.npy")]
    )
    for j in range(9):
        raw = np.median(np.delete(allseeds, j, axis=0), axis=0)
        dd, _ = replay(px, signal(raw[(HOLD - DEV) // (F * 60) :], c), cfg)
        extra.append(summary("omit_seed_" + str(j), dd, HOLD))
    # Account for the maximum over qualifying, correlated trials with the same block draws.
    # This remains approximate. The included trials undercount adaptive research choices.
    pool = []
    for name in ["initial", "consensus"]:
        for row in csv.DictReader((OUT / (name + ".csv")).open()):
            if row.get("early_pass", row.get("pass_dev")) == "True":
                pool.append((name, json.loads(row["config"])))

    def path(job):
        name, cf = job
        if name == "initial":
            forecasts, limits = src.signals(cf), risk(cf["risk"])
        else:
            forecasts, limits = signal(x, cf), params(cf)
        balance, _ = replay(px, forecasts, limits)
        return returns(balance[:, 0])

    with ThreadPoolExecutor(8) as threads:
        matrix = np.stack(list(threads.map(path, pool)))
    prob = max_test(matrix, original["late"]["sharpe"])
    r = returns(d[:, 0])
    out = dict(
        perturbations=variants,
        execution=extra,
        accounts_verified=checked,
        tests=len(pool),
        approx_max_p=prob,
        block_intervals={b: bound(r, b) for b in [7, 30, 60, 90]},
        without_top_3=(d[-1, 0] - np.sort(t[:, 7])[-3:].sum()) / CASH - 1,
    )
    save("stress.json", out)
    save_csv(OUT / "stress.csv", variants + extra)
    print([(s["test"], round(s["net"] * 100, 2)) for s in variants + extra])
    print(
        "Approximate family p",
        len(pool),
        prob,
        "without top three",
        out["without_top_3"],
    )


if __name__ == "__main__":
    main()
