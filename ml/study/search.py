"""Development-only search. Confirm the pre-selected candidate in a separate command."""

import csv, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
from common import CFG, DEV, HOLD, START, WORK
from signals import Market, universe
from broker import replay, tapes, NAMES


def identifier(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


@lru_cache(None)
def periods(start, n):
    dates = np.datetime64(START) + start // 1440 + np.arange(n)
    months = dates.astype("datetime64[M]").astype(int)

    def last(keys):
        return np.flatnonzero(np.r_[keys[1:] != keys[:-1], True])

    return dates, last(months // 12), last(months // 3), last(months)


def returns(equity, index=None):
    path = np.r_[CFG["cash"], equity if index is None else equity[index]]
    return np.diff(path) / path[:-1]


def report(days, start):
    equity = days[:, 0]
    dates, y, q, m = periods(start, len(days))
    yr, qr, mr, dr = [returns(equity, k) for k in [y, q, m, None]]
    stats = dict(zip(NAMES, days[-1].tolist()))
    stats.update(
        pnl=equity[-1] - CFG["cash"],
        net=equity[-1] / CFG["cash"] - 1,
        years=int(sum(yr > 0)),
        quarters=int(sum(qr > 0)),
        months=int(sum(mr > 0)),
        worst=float(min(yr)),
        worst_q=float(min(qr)),
        positive_q=float(np.mean(qr > 0)),
        sharpe=float(np.mean(dr) / max(np.std(dr), 1e-10) * np.sqrt(365)),
        exposure=stats["minutes"] / (len(dr) * 1440),
        win_rate=stats["wins"] / max(1, stats["trades"]),
        pf=stats["gains"] / max(0.0001, stats["losses"]),
    )
    stats.update({str(d)[:4]: r for d, r in zip(dates[y], yr)})
    return stats


def passes(r, confirm=False):
    return (
        r["net"] > 0
        and r["stress"] > 0
        and r["dd"] <= CFG["max_dd"]
        and r["btc"] > 0
        and r["eth"] > 0
        and not r["halted"]
        and r["years"] >= (2 if confirm else CFG["min_dev_years"])
        and r["quarters"] >= CFG["min_test_quarters" if confirm else "min_dev_quarters"]
        and r["trades"] >= CFG["min_test_trades" if confirm else "min_trades"]
    )


def evaluate(tape, market, cfg, detail=False):
    signals = market.signals(cfg)
    days, trades = replay(tape, signals, cfg, detail=detail)
    r = report(days, market.start)
    stressed, _ = replay(tape, signals, cfg, stress=True)
    r["stress"] = stressed[-1, 0] / CFG["cash"] - 1
    r["config"] = json.dumps(cfg, sort_keys=True)
    r["family"] = cfg["family"]
    r["id"] = identifier(cfg)
    r["passes"] = bool(passes(r, market.start == HOLD))
    return r, days, trades


def save_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    market = Market(DEV, HOLD)
    tape = tapes(DEV, HOLD)
    strategies = universe()
    assert len({identifier(k) for k in strategies}) == len(strategies)

    def run(cfg):
        r, days, _ = evaluate(tape, market, cfg)
        return r, returns(days[:, 0])

    with ThreadPoolExecutor(7) as executor:
        batch = list(executor.map(run, strategies))
    rows, path = zip(*batch)
    save_csv(WORK / "screen.csv", rows)
    np.save(WORK / "screen_returns", np.stack(path))
    print(
        "Strategies",
        len(rows),
        "profitable",
        sum(r["net"] > 0 for r in rows),
        "pass",
        sum(r["passes"] for r in rows),
    )
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        best = max(group, key=lambda r: r["sharpe"])
        print(
            family,
            len(group),
            sum(r["passes"] for r in group),
            sum(r["net"] > 0 for r in group),
            round(best["net"], 3),
            round(best["sharpe"], 2),
            best["years"],
            best["quarters"],
        )
    for r in sorted(rows, key=lambda r: (r["passes"], r["sharpe"]), reverse=True)[:8]:
        print(
            r["id"],
            r["config"],
            np.round(
                [
                    r[k]
                    for k in (
                        "net",
                        "stress",
                        "dd",
                        "sharpe",
                        "quarters",
                        "2020",
                        "2021",
                        "2022",
                        "2023",
                        "2024",
                    )
                ],
                3,
            ),
        )


if __name__ == "__main__":
    main()
