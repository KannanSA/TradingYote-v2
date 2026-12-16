"""Evaluate all frozen families. Preserve the original primary even if another path does better."""

import json
from context import OUT, P, CASH, DEV, HOLD, END, stamp, read, save
from choose import snapshots
from rules import Inputs, risk
from screen import stats
from broker import replay, tapes, TRADES
from search import returns, save_csv, periods, identifier
from confirm import bound, bench
from common import ASSETS

STAGES = {"early": (DEV, HOLD), "late": (HOLD, END), "full": (DEV, END)}


def row_summary(d, high, start):
    x = stats(d, start)
    s = stats(high, start)
    x.update(
        stress=s["net"],
        stress_cagr=s["cagr"],
        stress_dd=s["dd"],
        stress_halt=s["halted"],
    )
    return x


def passes(x, period):
    enough = (
        x["cagr"] >= P["target_cagr"]
        and min(x["btc"], x["eth"]) > P["min_asset_pnl"]
        and x["stress"] > 0
    )
    limited = max(x["dd"], x["stress_dd"]) < P["max_drawdown"] and not (
        x["halted"] or x["stress_halt"]
    )
    if period == "full":
        return bool(enough and limited)
    freq = (
        x["years"] >= P[f"min_{period}_positive_years"]
        and x["trades"] >= P[f"min_{period}_trades"]
    )
    return bool(
        enough
        and limited
        and freq
        and (period == "early" or x["quarters"] >= P["min_late_positive_quarters"])
    )


def trade_rows(log, start):
    reasons = ["unknown", "stop", "target", "timeout", "signal", "end", "halt", "gap"]
    for t in log:
        item = dict(zip(TRADES, t))
        item["symbol"] = ASSETS[int(t[0])]
        item["reason"] = reasons[int(t[-1])]
        for k in ("entry_minute", "exit_minute"):
            item[k] = stamp(start + int(item[k]))
        yield item


def evaluate(src, signal, cfg, record=False):
    start, end = src.start, src.end
    px = tapes(start, end)
    d, tr = replay(px, signal, cfg, detail=record)
    high, _ = replay(px, signal, cfg, stress=True, delay=5)
    r = row_summary(d, high, start)
    if record:
        r["path"] = d[:, 0]
        r["high"] = high[:, 0]
        r["ledger"] = list(trade_rows(tr, start))
    return r


def check(row, inputs, store=True):
    c = row["config"]
    assert row["id"] == identifier(c)
    result = dict(id=row["id"], config=c)
    for k, src in inputs.items():
        r = evaluate(src, src.signals(c), risk(c["risk"]), True)
        path = r.pop("path")
        high = r.pop("high")
        trades = r.pop("ledger")
        dates, y, q, m = periods(src.start, len(path))
        r["passes"] = passes(r, k)
        if k == "late":
            r["interval"] = bound(returns(path), 30)
            r["passes"] = bool(r["passes"] and r["interval"]["low"] > 0)
        if k == "full":
            split = (HOLD - DEV) // 1440 - 1
            r["later_without_reset"] = path[-1] / path[split] - 1
        r["annual_high"] = dict(zip([str(d)[:4] for d in dates[y]], returns(high, y)))
        r["quarterly"] = returns(path, q).tolist()
        result[k] = r
        if store:
            root = OUT / "ledgers"
            root.mkdir(exist_ok=True)
            tag = row["id"] + "-" + k
            if trades:
                save_csv(root / f"{tag}-trades.csv", trades)
            save_csv(
                root / f"{tag}-daily.csv",
                [
                    dict(day=str(dt), balance=v, high_cost=w)
                    for dt, v, w in zip(dates, path, high)
                ],
            )
    result["passes"] = bool(all(result[k]["passes"] for k in inputs))
    return result


def flatten(row):
    out = {"id": row["id"], "family": row["config"]["family"], "passed": row["passes"]}
    for k in ["early", "late", "full"]:
        for field in [
            "cagr",
            "net",
            "stress",
            "dd",
            "quarters",
            "years",
            "trades",
            "btc",
            "eth",
            "fees",
            "slippage",
            "sharpe",
            "equity",
            "halted",
            "passes",
        ]:
            out[k + "_" + field] = row[k][field]
    out.update(
        year_2025=row["late"]["2025"],
        year_2026_ytd=row["late"]["2026"],
        lower=row["late"]["interval"]["low"],
        upper=row["late"]["interval"]["high"],
        later_without_reset=row["full"]["later_without_reset"],
        config=json.dumps(row["config"], sort_keys=True),
    )
    return out


def main():
    lock = read("lock.json")
    assert snapshots() == lock["hashes"]
    inputs = {k: Inputs(*v) for k, v in STAGES.items()}
    results = []
    for choice in lock["finalists"]:
        r = check(choice, inputs)
        results.append(r)
        x = r["late"]
        print(
            r["id"],
            r["config"]["family"],
            *[
                round(100 * v, 2)
                for v in (
                    r["early"]["cagr"],
                    x["net"],
                    x["cagr"],
                    x["2025"],
                    x["2026"],
                    x["stress"],
                    x["dd"],
                    x["interval"]["low"],
                )
            ],
            int(x["trades"]),
            r["passes"],
            flush=True,
        )
    save("finalists.json", results)
    save_csv(OUT / "finalists.csv", [flatten(r) for r in results])
    for k, (start, end) in STAGES.items():
        path = bench(tapes(start, end))
        dates = periods(start, len(path))[0]
        save_csv(
            OUT / f"benchmark-{k}.csv",
            [dict(day=str(d), balance=v) for d, v in zip(dates, path)],
        )
        print("passive", k, path[-1] / CASH - 1)


if __name__ == "__main__":
    main()
