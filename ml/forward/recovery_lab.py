"""Matched spot replays. Keep the old simulations as controls, never sort by return."""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from . import lab
from .archive import STATE, digest, load_minutes, write
from .book import CASH, COSTS, DAY, EPOCH, START, Account, iso
from .reentry import BASE, BULL, NAMES, EntryAccount, Managed, signals, sized
from .shadow import identity
from .stall_audit import audit

OUT = STATE / "recovery"


def periods(values, indices):
    levels = np.r_[CASH, np.asarray(values)[indices]]
    return levels[1:] / levels[:-1] - 1


def summary(dates, series, bench, stats, exposures):
    # Year and quarter comparisons use continuous accounts. Exclude incomplete
    # months and quarters from the capture ratio and calendar-quarter wins.
    next_days = [d + dt.timedelta(days=1) for d in dates]
    years = [
        i
        for i, d in enumerate(next_days)
        if (d.month == 1 and d.day == 1) or i == len(dates) - 1
    ]
    months = [i for i, d in enumerate(next_days) if d.day == 1]
    quarters = [i for i in months if next_days[i].month in (1, 4, 7, 10)]
    a = periods(series, months)
    h = periods(bench, months)
    positive = h > 0

    def geom(x):
        return np.expm1(np.log1p(x[positive]).mean())

    capture = float(geom(a) / geom(h)) if positive.any() else None
    q, w = periods(series, quarters), periods(bench, quarters)
    y, b = periods(series, years), periods(bench, years)
    exposure = np.asarray(exposures)
    active = np.flatnonzero(exposure > 1e-10)
    flat_gaps = np.diff(np.r_[-1, active, len(exposure)]) - 1
    last = np.flatnonzero(np.diff(np.r_[CASH, series]) != 0)
    return {
        **stats,
        "up_capture": capture,
        "up_months": int(positive.sum()),
        "months": len(months),
        "quarters": len(q),
        "wins": int((q > w).sum()),
        "avg_exposure": float(exposure.mean()),
        "invested_days": len(active),
        "cash_streak": int(flat_gaps.max()),
        "last_change": str(dates[last[-1]]) if len(last) else None,
        "beats": bool(stats["end"] > max(CASH, bench[-1]) and stats["dd"] < 0.25),
        "annual": [
            {"end": str(dates[i]), "net": float(r), "hold": float(s)}
            for i, r, s in zip(years, y, b, strict=True)
        ],
    }


def reference_controls(control):
    prior = json.loads((lab.OUT / "latest.json").read_text())
    if digest(lab.OUT / "daily.csv") != prior["daily"]:
        raise ValueError("The original simulation is incomplete")
    for row in prior["rows"]:
        for arm in COSTS:
            report = control[row["name"]][arm]
            portfolio = row["accounts"][arm]["strategy"]
            report["cash_only"] = bool(
                not any(portfolio["units"]) and portfolio["end"] == portfolio["cash"]
            )
            report["net"] = portfolio["net"]
            report["dd"] = portfolio["dd"]
            if not report["cash_only"]:
                report["blocked_ge5_days"] = None
    return prior


def simulate(tape, valid, end, out=OUT):
    control = audit(lab.OUT / "daily.csv")
    prior = reference_controls(control)
    if str(end) != prior["through"]:
        raise ValueError("Controls and experiments must have matching dates")
    first = (lab.FIRST - START).days
    daily = tape[DAY - 1 :: DAY, 3]
    dates = [START + dt.timedelta(days=n) for n in range(first, len(daily))]
    if (
        len(dates) != (end - lab.FIRST).days
        or not valid[first * DAY :].reshape(-1, DAY)[:, [5, 9]].all()
    ):
        raise ValueError("Missing regular execution price")
    # The band-only comparisons below reuse the old coupled risk calculation
    # and original intraday execution to isolate the effect of the entry fix.
    ablation = {name: {m: {"strategy": EntryAccount()} for m in COSTS} for name in BASE}
    pending = {name: dict.fromkeys(COSTS, None) for name in BASE}
    accounts = {k: {m: Managed() for m in COSTS} for k in NAMES}
    hold = {m: Account() for m in COSTS}
    series = {k: {m: [] for m in COSTS} for k in (*NAMES, "hold")}
    exposures = {k: {m: [] for m in COSTS} for k in (*NAMES, "hold")}
    changes = {k: dict.fromkeys(COSTS, 0) for k in BASE}
    fits = set()
    tmp = out / "daily.tmp"
    strong_days = 0
    with tmp.open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "utc",
                "model",
                "case",
                "strong",
                "btc_target",
                "eth_target",
                "reason",
                "equity",
                "hold",
                "max_dd",
                "btc_units",
                "eth_units",
                "cash",
                "end_exposure",
                "fills",
                "reentries",
                "eligible_blocked",
                "stops",
                "band_only_equity",
                "band_only_dd",
            ]
        )
        for i, date in enumerate(dates):
            n = i + first
            start = (date - EPOCH).days * DAY
            bars = tape[n * DAY : (n + 1) * DAY]
            ok = valid[n * DAY : (n + 1) * DAY]
            votes, strong = signals(daily[:n], start // DAY)
            strong_days += int(strong)
            fits.add(start // DAY // 28)
            for mode, (fee, slip, delay) in COSTS.items():
                h = hold[mode]
                h.step(
                    bars,
                    np.array([0.5, 0.5]) if not i else None,
                    5 + delay,
                    fee,
                    slip,
                    not i,
                )
                series["hold"][mode].append(h.end)
                exposures["hold"][mode].append(1 - h.cash / h.end)
            for name in NAMES:
                if name in BASE:
                    weights = lab.scale(votes[name], daily[:n], ablation[name])
                for mode, (fee, slip, delay) in COSTS.items():
                    ref = None
                    if name in BASE:
                        ref = ablation[name][mode]["strategy"]
                        before = ref.end
                        pending[name][mode], _ = lab.stopped_day(
                            ref,
                            bars,
                            ok,
                            weights,
                            fee,
                            slip,
                            delay,
                            not i,
                            pending[name][mode],
                        )
                        anchor = control[name][mode]["last_change"]
                        if anchor and str(date) > anchor and ref.end != before:
                            changes[name][mode] += 1
                    a = accounts[name][mode]
                    target, why = sized(
                        votes[name], daily[:n], a, strong and name in BULL
                    )
                    a.trade(bars, ok, start, start + 5, target, why, mode)
                    if a.blocked or a.cash < 0 or a.qty.min() < 0:
                        raise ArithmeticError(
                            "Blocked eligible entry or negative balance"
                        )
                    series[name][mode].append(a.end)
                    exposures[name][mode].append(1 - a.cash / a.end)
                    wr.writerow(
                        [
                            date,
                            name,
                            mode,
                            int(strong),
                            *target,
                            why,
                            a.end,
                            hold[mode].end,
                            a.dd,
                            *a.qty,
                            a.cash,
                            1 - a.cash / a.end,
                            a.fills,
                            a.entries,
                            a.blocked,
                            a.stops,
                            ref.end if ref else "",
                            ref.dd if ref else "",
                        ]
                    )
    tmp.replace(out / "daily.csv")
    rows = {}
    for k in (*NAMES, "hold"):
        row = {}
        for mode in COSTS:
            h = hold[mode]
            old = prior["rows"][0]["accounts"][mode]["hold"]
            if abs(old["end"] - h.end) > 1e-8 or abs(old["dd"] - h.dd) > 1e-10:
                raise ValueError("Mismatched benchmark")
            stats = h.info() if k == "hold" else accounts[k][mode].report()
            m = summary(
                dates, series[k][mode], series["hold"][mode], stats, exposures[k][mode]
            )
            if k in BASE:
                m["entry_only"] = {
                    **ablation[k][mode]["strategy"].info(),
                    "active_after_stall": changes[k][mode],
                }
            if k != "hold" and stats["last_entry"] is not None:
                m["last_entry_utc"] = iso(stats["last_entry"])
            row[mode] = m
        rows[k] = row
        print(
            k,
            *[
                f"{mode} {a['net']:+.2%} DD {a['dd']:.2%} capture {a['up_capture']:.1%} {a['wins']}/{a['quarters']} quarters | last {a['last_change']}"
                for mode, a in row.items()
            ],
            flush=True,
        )
    return {
        "start": str(lab.FIRST),
        "through": str(end),
        "days": len(dates),
        "strong_days": strong_days,
        "rows": rows,
        "fits_per_model": len(fits),
        "audit": control,
        "code": digest(Path(__file__)),
        "hash": digest(out / "daily.csv"),
    }


def run():
    with (OUT / "lab.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        doc = json.loads((OUT / "lock.json").read_text())
        if doc["fingerprint"] != identity(STATE):
            raise ValueError("Experiment inputs changed")
        os.nice(5)
        end = dt.date.fromisoformat(
            json.loads((lab.OUT / "latest.json").read_text())["through"]
        )
        tape, valid, seed = load_minutes()
        if seed != json.loads((STATE / "seed.json").read_text()):
            raise ValueError("Unexpected training data")
        result = simulate(*lab.extend(tape, valid, end), end)
        result["id"] = doc["id"]
        dest = OUT / f"{end}.json"
        if dest.exists():
            if json.loads(dest.read_text()) != result:
                raise ValueError("Historical replay changed")
        else:
            write(dest, result, once=True)
        write(OUT / "latest.json", result)


if __name__ == "__main__":
    run()
