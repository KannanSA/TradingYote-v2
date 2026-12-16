"""Stress tests and independent cash reconciliation. Research only."""

from context import CASH, OUT, DEV, HOLD, END, F, read, save, digest
import csv, json
import numpy as np
from choose import perturb
from rules import Inputs, risk
from finalists import STAGES, check, trade_rows
from screen import stats
from broker import replay, tapes
from market_check import QUOTE
from search import returns, save_csv
from confirm import bound

TREE = "a38736034d00"


def alternative():
    assert all(
        digest(OUT / (s + ".npy")) == read("usdc-data.json")[s]["sha256"] for s in QUOTE
    )
    return tuple(np.load(OUT / (s + ".npy"), mmap_mode="r") for s in QUOTE)


def audit(tr, px, start, d):
    pnl = fees = slip = 0.0
    previous = -1
    for t in tr:
        k, a, b = map(int, t[:3])
        n = t[3]
        assert a > previous and b > a and n > 0 and n <= [0.005, 0.15][k]
        assert a % (F * 60) == 1
        previous = b
        op, cl = px[k][[a, b], 0]
        spend = op * 1.0002 * n
        collect = cl * 0.9998 * n
        assert spend * 1.001 <= CASH + pnl + 1e-7
        commission = (spend + collect) * 0.001
        net = collect - spend - commission
        np.testing.assert_allclose(
            [spend / n, collect / n, commission, net], t[4:8], atol=1e-8, rtol=0
        )
        fees += commission
        slip += (op + cl) * 0.0002 * n
        pnl += net
    np.testing.assert_allclose(
        [CASH + pnl, fees, slip], d[-1, [0, 3, 4]], atol=1e-7, rtol=0
    )
    return len(tr)


def summary(name, d, start):
    r = stats(d, start)
    return dict(
        test=name,
        net=r["net"],
        cagr=r["cagr"],
        equity=r["equity"],
        dd=r["dd"],
        years=r["years"],
        positive_quarters=r["quarters"],
        trades=int(r["trades"]),
        btc=r["btc"],
        eth=r["eth"],
        halt=bool(r["halted"]),
        year25=r["2025"],
        year26=r["2026"],
    )


def decision(score, level=1.0):
    return np.ascontiguousarray(
        np.where(score > level, 1 + score, np.where(score < -0.35, -1.0, 0.0)),
        dtype="f4",
    )


def main():
    eligible = []
    for row in csv.DictReader((OUT / "exploratory.csv").open()):
        if row["candidate"] == "True":
            eligible.append(dict(id=row["id"], config=json.loads(row["config"])))
    inputs = {k: Inputs(*s) for k, s in STAGES.items()}
    runs = [check(x, inputs) for x in eligible]
    save("shortlist.json", runs)
    base = next(r for r in runs if r["id"] == TREE)
    c = base["config"]
    cfg = risk(c["risk"])
    px = tapes(HOLD, END)
    src = inputs["late"]
    signals = src.signals(c)
    d, tr = replay(px, signals, cfg, detail=True)
    checked = audit(tr, px, HOLD, d)
    costs = [summary("original", d, HOLD)]
    for name, tape, stress, delay in [
        ("delay5", px, False, 5),
        ("delay15", px, False, 15),
        ("higher_cost", px, True, 1),
        ("combined", px, True, 5),
        ("usdc", alternative(), False, 1),
        ("usdc_stress", alternative(), True, 5),
    ]:
        daily, log = replay(tape, signals, cfg, stress=stress, delay=delay, detail=True)
        costs.append(summary(name, daily, HOLD))
        if name == "usdc":
            checked += audit(log, tape, HOLD, daily)
            rows = list(trade_rows(log, HOLD))
            for t in rows:
                t["symbol"] = t["symbol"].replace("USDT", "USDC")
            save_csv(OUT / "usdc-trades.csv", rows)
    near = []
    for name, config, params in perturb(c):
        daily, _ = replay(px, src.signals(config), params, stress=True, delay=5)
        near.append(summary(name, daily, HOLD))
    save_csv(OUT / "neighbours.csv", near)
    save_csv(OUT / "costs.csv", costs)
    seeds = []
    series = np.load(OUT / "retrained.npy")
    for period in ["late", "full"]:
        a, b = STAGES[period]
        oracle = inputs[period].score("forest", "long")
        matrix = series[:, (a - DEV) // (F * 60) :]
        xx = np.concatenate([oracle[None], matrix])
        px0 = tapes(a, b)
        assert np.array_equal(decision(oracle), inputs[period].signals(c))
        for j, signal in enumerate([*xx, np.median(xx, axis=0), np.mean(xx, axis=0)]):
            d0, _ = replay(px0, decision(signal), cfg)
            d1, _ = replay(px0, decision(signal), cfg, stress=True, delay=5)
            name = ["median", "mean"][j - 9] if j >= 9 else f"seed_{j}"
            seeds.append(
                dict(period=period, stress=d1[-1, 0] / CASH - 1, **summary(name, d0, a))
            )
    save_csv(OUT / "seeds.csv", seeds)
    full = inputs["full"]
    dc, tc = replay(tapes(DEV, END), full.signals(c), cfg, detail=True)
    checked += audit(tc, tapes(DEV, END), DEV, dc)
    rets = returns(d[:, 0])
    data = dict(
        base=TREE,
        verified_trades=checked,
        costs=costs,
        neighbors=near,
        seeds=seeds,
        without_largest_trade=(d[-1, 0] - np.max(tr[:, 7])) / CASH - 1,
        without_three_largest=(d[-1, 0] - np.sort(tr[:, 7])[-3:].sum()) / CASH - 1,
        intervals={str(b): bound(rets, b) for b in (7, 30, 60, 90)},
    )
    save("diagnostics.json", data)
    for group in [costs, near, seeds]:
        print([(x["test"], round(100 * x["net"], 2)) for x in group], flush=True)
    print(
        "Full",
        base["full"]["cagr"],
        base["full"]["net"],
        base["full"]["dd"],
        base["full"]["later_without_reset"],
        base["full"]["years"],
    )


if __name__ == "__main__":
    main()
