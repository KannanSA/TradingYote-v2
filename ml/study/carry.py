"""Offline only. Fully cash-funded spot inventory and a separate collateral account.
All signals reference only settled funding. No blockchain or exchange write path.
"""

from functools import lru_cache
from itertools import product
import json, sys, math
import numpy as np
from common import ASSETS, WORK, minute, load, write
from futures import P, H, FIRST, stamp
from search import periods, returns, save_csv, identifier
from confirm import bound

CAP = P["capital"]


def parameters():
    grid = P["parameters"]
    return [dict(zip(grid, values)) for values in product(*grid.values())]


CONTROL = dict(
    window_days=30, entry_mean_bps=-1000, exit_mean_bps=-1000, tenor_days=180
)


def hour(day):
    return (stamp(day) - FIRST) // H


@lru_cache(None)
def inputs(asset, until):
    end = hour(until)
    perp = load(asset + "-klines")[:end]
    mark = load(asset + "-markPriceKlines")[:end]
    m0 = minute(P["start"])
    spot = load(asset + ".price")[m0 : m0 + end * 60]
    spot_open = spot[::60, 0]
    spot_close = spot[59::60, 3].copy()

    # Only marks can be stale. An order needs both observed opens.
    def last_known(a):
        good = np.isfinite(a)
        k = np.maximum.accumulate(np.where(good, np.arange(len(a)), -1))
        if k[0] < 0:
            raise ValueError("no seed")
        return a[k]

    pclose = last_known(perp[:, 3])
    close = last_known(spot_close)
    rate = np.zeros(end)
    funding = np.zeros(end)
    hits = np.zeros(end, int)
    for row in json.loads((WORK / f"{asset}-funding.json").read_text()):
        ts = row["fundingTime"]
        if ts >= stamp(until):
            continue
        i = (ts - FIRST) // H
        assert 0 <= i < end and ts % H < 1000
        # Use actual reported mark where available. The early records lack
        # this field, so use the contemporaneous opening mark from the mark tape.
        price = float(row["markPrice"] or mark[i, 0])
        if not np.isfinite(price) or price <= 0:
            raise ValueError("missing settlement mark")
        rate[i] = float(row["fundingRate"])
        funding[i] = price * rate[i]
        hits[i] += 1
    if not np.array_equal(np.flatnonzero(hits), np.arange(0, end, 8)) or hits.max() > 1:
        raise ValueError("incomplete funding coverage")
    if not np.isfinite(mark[:, 1]).all():
        raise ValueError("missing intrahour margin data")
    return np.column_stack(
        [spot_open, perp[:, 0], close, pclose, mark[:, 1], mark[:, 3], funding, rate]
    )


@lru_cache(None)
def tape(asset, start, end, window):
    data = inputs(asset, end)
    i = hour(start)
    # The 02:00 orders use the trailing 3*days funding settlements through
    # 00:00 UTC. There is no fill on a settlement boundary.
    f = data[::8, 7]
    cs = np.r_[0, np.cumsum(f)]
    n = window * 3
    daily = (cs[i // 8 + 1 :: 3] - cs[i // 8 + 1 - n : len(cs) - n : 3]) * 1e4 / n
    assert len(daily) == (len(data) - i) // 24
    return data[i:].tolist(), daily.tolist()


def asset_path(k, config, start, end, cost):
    sf, pf, slip = [x / 10000 for x in cost]
    asset = ASSETS[k]
    tape_rows, signals = tape(asset, start, end, config["window_days"])
    initial = CAP / 2
    cash = initial
    margin = received = p0 = s0 = openfee = before = score = 0.0
    qty = 0.0
    entry = 0
    due = len(tape_rows) - 2
    daily = []
    trades = []
    total_fees = total_slip = total_funding = 0.0
    margin_events = missing = 0
    lowest = None
    peak = initial
    drawdown = 0.0
    for t, (so, po, sc, pc, mh, mc, funding, rate) in enumerate(tape_rows):
        at_order = t % 24 == 2
        tail = t >= len(tape_rows) - 2
        if at_order:
            score = signals[t // 24]
        ready = math.isfinite(so) and math.isfinite(po)
        if qty:
            credit = funding * qty
            margin += credit
            total_funding += credit
            received += credit
            if at_order and (
                score < config["exit_mean_bps"]
                or t - entry >= config["tenor_days"] * 24
            ):
                due = t
            if t >= due and ready and t % 8 != 0:
                sell = so * (1 - slip)
                cover = po * (1 + slip)
                fees = (sf * sell + pf * cover) * qty
                cash = margin + qty * (sell + p0 - cover) - fees
                total_fees += fees
                total_slip += slip * qty * (so + po)
                trades.append(
                    dict(
                        symbol=asset,
                        entry=str(np.datetime64(start, "h") + entry) + "Z",
                        exit=str(np.datetime64(start, "h") + t) + "Z",
                        qty=qty,
                        spot_in=s0,
                        spot_out=sell,
                        short_in=p0,
                        short_out=cover,
                        fee=fees + openfee,
                        funding=received,
                        net=cash - before,
                    )
                )
                qty = 0.0
                due = len(tape_rows) - 2
            elif not ready:
                missing += 1
        elif (
            at_order
            and ready
            and not tail
            and score >= config["entry_mean_bps"]
            and t < len(tape_rows) - 24
        ):
            # Size off the previous close. Respect both leg caps, minimums,
            # actual quantity grid and unencumbered cash. No borrowing.
            ref = max(tape_rows[t - 1][2:4])
            q = (
                math.floor(
                    1000 * min(P["max_qty"][k], P["allocation_per_leg"] * cash / ref)
                )
                / 1000
            )
            s0 = so * (1 + slip)
            p0 = po * (1 - slip)
            openfee = (sf * s0 + pf * p0) * q
            if (
                q * po >= P["min_notional"][k]
                and q * so >= 5
                and q * (s0 + po) + openfee <= cash
            ):
                before = cash
                qty = q
                margin = cash - qty * s0 - openfee
                entry = t
                total_fees += openfee
                total_slip += slip * qty * (so + po)
                received = 0.0
        if qty:
            # Separate collateral. Check the worst observed mark within the
            # hour, ignoring unrealized spot gains. A breach invalidates the run.
            ratio = (margin + qty * (p0 - mh)) / (qty * mh)
            lowest = ratio if lowest is None else min(lowest, ratio)
            if ratio <= 0.02:
                margin_events += 1
            if ratio < 0.35:
                due = min(due, t + 2)
            balance = margin + qty * (sc + p0 - pc)
        else:
            balance = cash
        peak = max(peak, balance)
        drawdown = max(drawdown, 1 - balance / peak)
        if t % 24 == 23:
            daily.append(balance)
    assert qty == 0 and abs(initial + sum(x["net"] for x in trades) - cash) < 1e-6
    return (
        np.array(daily),
        trades,
        dict(
            net=cash - initial,
            fees=total_fees,
            slippage=total_slip,
            funding=total_funding,
            dd=drawdown,
            margin_breaches=margin_events,
            minimum_margin=lowest,
            missing=missing,
        ),
    )


def simulate(cfg, start, end, cost):
    first = [asset_path(i, cfg, start, end, cost) for i in (0, 1)]
    paths, trades, info = zip(*first)
    equity = paths[0] + paths[1]
    dates, y, q, m = periods(minute(start), len(equity))
    annual = returns(equity, y)
    r = dict(
        id=identifier(cfg),
        config=json.dumps(cfg, sort_keys=True),
        equity=float(equity[-1]),
        pnl=float(equity[-1] - CAP),
        net=float(equity[-1] / CAP - 1),
        worst=float(min(annual)),
        years=int(sum(annual > 0)),
        quarters=int(sum(returns(equity, q) > 0)),
        months=int(sum(returns(equity, m) > 0)),
        trades=sum(map(len, trades)),
        dd=float(max(1 - equity / np.maximum.accumulate(np.r_[CAP, equity])[1:])),
        btc=info[0]["net"],
        eth=info[1]["net"],
    )
    for k in ["fees", "slippage", "funding", "margin_breaches", "missing"]:
        r[k] = sum(x[k] for x in info)
    r.update({str(d)[:4]: float(v) for d, v in zip(dates[y], annual)})
    return r, equity, trades[0] + trades[1], info


def both(cfg, start, end):
    r, path, all_trades, info = simulate(cfg, start, end, P["base_bps"])
    stress, costly, _, highinfo = simulate(cfg, start, end, P["stress_bps"])
    r.update(
        stress=stress["net"],
        stress_floor=stress["worst"],
        stress_breaches=stress["margin_breaches"],
    )
    r["pass"] = bool(
        r["net"] > 0
        and min(r["btc"], r["eth"], r["worst"], r["stress"]) > 0
        and not r["margin_breaches"]
        and not r["stress_breaches"]
    )
    return r, path, all_trades, info, costly


def develop():
    rows = [both(c, P["development"], P["confirmation"])[0] for c in parameters()]
    save_csv(WORK / "carry-screen.csv", rows)
    viable = [r for r in rows if r["pass"]]
    print("carry tests", len(rows), "viable", len(viable), flush=True)
    # If none passes, report failure rather than silently shrinking criteria.
    winner = max(
        viable or rows, key=lambda r: (r["stress_floor"], r["stress"], r["id"])
    )
    lock = {"winner": winner, "eligible": len(viable), "n": len(rows)}
    if (WORK / "carry-lock.json").exists():
        assert json.loads((WORK / "carry-lock.json").read_text()) == lock
    write("carry-lock.json", lock)
    print(winner)


def confirm():
    lock = json.loads((WORK / "carry-lock.json").read_text())
    cfg = json.loads(lock["winner"]["config"])
    assert identifier(cfg) == lock["winner"]["id"]
    for stage, start, end in [
        ("develop", P["development"], P["confirmation"]),
        ("confirm", P["confirmation"], P["end"]),
    ]:
        r, path, trades, info, high = both(cfg, start, end)
        control, base, reference_trades, _, _ = both(CONTROL, start, end)
        save_csv(
            WORK / f"simple-{stage}-trades.csv",
            sorted(reference_trades, key=lambda t: t["entry"]),
        )
        dates, y, q, m = periods(minute(start), len(path))
        save_csv(
            WORK / f"carry-{stage}-daily.csv",
            [
                dict(day=str(d), equity=v, stressed=s, control=b)
                for d, v, s, b in zip(dates, path, high, base)
            ],
        )
        if trades:
            save_csv(
                WORK / f"carry-{stage}-trades.csv",
                sorted(trades, key=lambda t: t["entry"]),
            )
        r.update(assets=info, baseline=control, interval=bound(returns(path), 30))
        r["quarterly"] = [
            dict(end=str(d), net=float(v)) for d, v in zip(dates[q], returns(path, q))
        ]
        r["qualified"] = bool(
            lock["eligible"]
            and r["pass"]
            and r["quarters"] >= 5
            and r["dd"] <= 0.1
            and r["interval"]["low"] > 0
        )
        write(f"carry-{stage}.json", r)
        print(
            stage,
            {
                k: v
                for k, v in r.items()
                if k not in ["assets", "quarterly", "baseline"]
            },
            "control",
            control["net"],
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["develop"]:
        develop()
    elif sys.argv[1:] == ["confirm"]:
        confirm()
    else:
        sys.exit("choose develop or confirm")
