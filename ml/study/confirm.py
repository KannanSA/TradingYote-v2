"""Apply one locked strategy, mark daily equity, and report time dependence and fees."""

import hashlib
import json
import numpy as np
from common import START, DEV, HOLD, END, CFG, HERE, WORK, write
from signals import Market
from broker import replay, tapes, NAMES, TRADES
from search import evaluate, identifier, save_csv, periods, returns
from select_candidate import bootstrap


def bound(dr, block):
    index = bootstrap(len(dr), 10000, block)
    dist = np.expm1(np.log1p(dr)[index].sum(axis=1))
    low, high = np.quantile(dist, [0.025, 0.975])
    return dict(
        low=float(low), high=float(high), chance_nonpositive=float(np.mean(dist <= 0))
    )


def bench(tapes):
    # Passive 50/50 buy-and-hold scales to the same cash, with both costs on
    # entry and liquidation. It is fully invested, without position caps.
    c = CFG["cash"]
    fee, slip = CFG["fee_bps"] / 1e4, CFG["slip_bps"] / 1e4
    paths = []
    for a in tapes:
        first = int(np.flatnonzero(np.isfinite(a[1:, 0]))[0] + 1)
        last = int(np.flatnonzero(np.isfinite(a[-5:, 0]))[0] + len(a) - 5)
        qty = 0.5 * c / (a[first, 0] * (1 + slip) * (1 + fee))
        closes = a[:, 3].reshape(-1, 1440)
        marks = np.where(np.isfinite(closes), np.arange(1440), -1).max(axis=1)
        if min(marks) < 0:
            raise ValueError("empty day")
        path = qty * closes[np.arange(len(marks)), marks]
        path[-1] = qty * a[last, 0] * (1 - slip) * (1 - fee)
        paths.append(path)
    return paths[0] + paths[1]


def verify_lock():
    lock = json.loads((WORK / "selection.json").read_text())
    assert identifier(lock["strategy"]) == lock["id"]
    assert (
        hashlib.sha256((WORK / "screen.csv").read_bytes()).hexdigest()
        == lock["screens_sha256"]
    )
    assert (
        hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
        == lock["protocol_sha256"]
    )
    return lock


def run(lock, stage, start, end):
    tape = tapes(start, end)
    market = Market(start, end)
    cfg = lock["strategy"]
    r, days, trades = evaluate(tape, market, cfg, True)
    sig = market.signals(cfg)
    stress, _ = replay(tape, sig, cfg, True)
    delay, _ = replay(tape, sig, cfg, delay=5)
    assert np.isfinite(days).all()
    dates, yidx, qidx, midx = periods(start, len(days))
    ref = bench(tape)
    rows = []
    for date, row, high_fee, long_delay, bh in zip(dates, days, stress, delay, ref):
        rows.append(
            {
                "date": str(date),
                **dict(zip(NAMES, row)),
                "stress_equity": high_fee[0],
                "slow_equity": long_delay[0],
                "buy_hold": bh,
            }
        )
    save_csv(WORK / f"{stage}-daily.csv", rows)
    entries = []
    reasons = ["unknown", "stop", "target", "timeout", "signal", "end", "halt", "gap"]
    for t in trades:
        a = dict(zip(TRADES, t))
        a["symbol"] = "BTCUSDT" if t[0] == 0 else "ETHUSDT"
        a["reason"] = reasons[int(t[-1])]
        for k in ["entry_minute", "exit_minute"]:
            a[k] = str(np.datetime64(START, "m") + int(start + a[k])) + "Z"
        entries.append(a)
    if entries:
        save_csv(WORK / f"{stage}-trades.csv", entries)
    for unit, ids in [("annual", yidx), ("quarterly", qidx), ("monthly", midx)]:
        r[unit] = [
            dict(
                end=str(dates[i]),
                equity=float(days[i, 0]),
                net=float(normal),
                stress=float(costly),
                buy_hold=float(hold),
            )
            for i, normal, costly, hold in zip(
                ids,
                returns(days[:, 0], ids),
                returns(stress[:, 0], ids),
                returns(ref, ids),
            )
        ]
    r["intervals"] = {str(b): bound(returns(days[:, 0]), b) for b in [7, 30, 60]}
    r["positive_bound"] = r["intervals"]["30"]["low"] > 0
    r["delay5"] = delay[-1, 0] / CFG["cash"] - 1
    r["passive"] = ref[-1] / CFG["cash"] - 1
    r["passive_dd"] = float(
        max(1 - ref / np.maximum.accumulate(np.r_[CFG["cash"], ref])[1:])
    )
    r["qualified"] = (
        r["positive_bound"] and r["passes"] if stage == "confirm" else r["passes"]
    )
    write(stage + ".json", r)
    print(
        stage,
        {
            k: r[k]
            for k in [
                "equity",
                "pnl",
                "net",
                "stress",
                "passive",
                "delay5",
                "sharpe",
                "dd",
                "trades",
                "btc",
                "eth",
                "fees",
                "quarters",
                "months",
                "qualified",
            ]
        },
    )
    print(r["annual"], r["intervals"]["30"], flush=True)
    return r


if __name__ == "__main__":
    lock = verify_lock()
    run(lock, "develop", DEV, HOLD)
    run(lock, "confirm", HOLD, END)
