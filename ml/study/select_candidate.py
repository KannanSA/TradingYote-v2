"""One selection. This script never loads the final interval."""

import csv
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from broker import replay, tapes
from common import CFG, WORK, HERE, DEV, HOLD, write
from signals import Market
from search import report, save_csv


def bootstrap(n, reps, block=30):
    rng = np.random.default_rng(CFG["seed"])
    starts = rng.integers(0, n, size=(reps, (n + block - 1) // block))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def max_test(paths, chosen):
    # Approximate centered max-t bootstrap against flat cash, common blocks for all rules.
    # Adaptive follow-up choices and nonstationarity are not corrected by this statistic.
    n = paths.shape[1]
    sd = paths.std(axis=1)
    x = paths / np.where(sd > 1e-10, sd, 1)[:, None]
    observed = chosen * np.sqrt(n / 365)
    index = bootstrap(n, 4096)
    counts = np.vstack([np.bincount(row, minlength=n) for row in index]).astype("f4")
    assert np.isfinite(x).all() and np.max(np.abs(x)) < 100
    # Direct double-precision accumulation, independent of the vendor BLAS.
    maximum = np.einsum("ik,jk->ij", counts.astype("f8") - 1, x, optimize=False).max(
        axis=1
    ) / np.sqrt(n)
    assert np.isfinite(maximum).all()
    return float((1 + (maximum >= observed).sum()) / (1 + len(maximum)))


def neighbors(cfg):
    for delay in [2, 5]:
        yield "delay" + str(delay), cfg, delay
    for scale in [0.8, 1.2]:
        for param in ["hold", "cool", "stop", "take", "trail"]:
            if cfg[param]:
                yield (
                    param + str(scale),
                    dict(cfg, **{param: type(cfg[param])(cfg[param] * scale)}),
                    1,
                )
        if "level" in cfg and cfg["level"]:
            yield "threshold" + str(scale), dict(cfg, level=cfg["level"] * scale), 1
        elif cfg["family"] in ["hour", "minute", "swing", "blend"]:
            yield (
                "rank" + str(scale),
                dict(cfg, n=min(99, cfg["n"] + (-2 if scale < 1 else 2))),
                1,
            )
        else:
            yield "window" + str(scale), dict(cfg, n=int(cfg["n"] * scale)), 1


def main():
    path = WORK / "screen.csv"
    rows = list(csv.DictReader(path.open()))
    returns_grid = np.load(WORK / "screen_returns.npy")
    assert len(rows) == len(returns_grid)
    market = Market(DEV, HOLD)
    tape = tapes(DEV, HOLD)

    def robustness(row):
        c = json.loads(row["config"])
        points = []
        for name, other, delay in neighbors(c):
            s = market.signals(other)
            days, _ = replay(tape, s, other, True, delay=delay)
            r = report(days, DEV)
            points.append(
                dict(
                    id=row["id"],
                    perturbation=name,
                    delay=delay,
                    net=r["net"],
                    sharpe=r["sharpe"],
                    dd=r["dd"],
                    years=r["years"],
                    passes=bool(r["net"] > 0 and r["dd"] <= 0.25 and not r["halted"]),
                )
            )
        share = float(np.mean([a["passes"] for a in points]))
        stability = float(np.median([a["sharpe"] for a in points]))
        low = float(np.quantile([a["sharpe"] for a in points], 0.25))
        return dict(
            id=row["id"],
            config=row["config"],
            years=int(row["years"]),
            quarters=int(row["quarters"]),
            share=share,
            median=stability,
            lower_quartile=low,
            robust=(share >= 0.80 and low > 0),
            sharpe=float(row["sharpe"]),
        ), points

    with ThreadPoolExecutor(6) as executor:
        tests = list(
            executor.map(robustness, [r for r in rows if r["passes"] == "True"])
        )
    table = sorted(
        [r for r, _ in tests],
        key=lambda r: (
            r["robust"],
            r["years"],
            r["lower_quartile"],
            r["median"],
            r["quarters"],
            r["id"],
        ),
        reverse=True,
    )
    save_csv(WORK / "stability.csv", table)
    save_csv(WORK / "sensitivity.csv", [p for _, arr in tests for p in arr])
    first = table[0]
    print("Top", first, flush=True)
    if not first["robust"]:
        raise RuntimeError("No stable candidate, keep cash")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    lock = dict(
        id=first["id"],
        strategy=json.loads(first["config"]),
        n=len(rows),
        positive=sum(float(r["net"]) > 0 for r in rows),
        prelim=len(table),
        robust=sum(r["robust"] for r in table),
        sensitivities=sum(len(arr) for _, arr in tests),
        screens_sha256=digest(path),
        protocol_sha256=digest(HERE / "protocol.json"),
        criterion="Among candidates with >=80% profitable, drawdown-limited perturbations and positive lower quartile stressed Sharpe, sort by positive years then lower quartile, median stressed Sharpe, positive quarters and ID.",
        selected=first,
        approx_max_p=max_test(returns_grid, first["sharpe"]),
    )
    dest = WORK / "selection.json"
    if dest.exists() and json.loads(dest.read_text()) != lock:
        raise ValueError("Selection already locked. Use a separate study folder.")
    write("selection.json", lock)
    print(
        "screening",
        lock["n"],
        "prelim",
        lock["prelim"],
        "stable",
        lock["robust"],
        "perturbations",
        lock["sensitivities"],
        "approx p",
        lock["approx_max_p"],
    )


if __name__ == "__main__":
    main()
