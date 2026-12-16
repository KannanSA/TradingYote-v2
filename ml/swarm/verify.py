"""Independent self-financing cash ledger, size constraints and sensitivity tests."""

import os
from pathlib import Path
import numpy as np
from arena import (
    OUT,
    ROOT,
    DEV,
    LAST,
    BASE,
    HOLD,
    ASSETS,
    Tape,
    savecsv,
    write,
    maximum_dd,
    START,
)
from judge import run, months, sliding
from candidate import core, allocate, selected, ID


def time_string(m):
    return str(START + np.timedelta64(int(m), "m")) + "Z"


def python_ledger(
    t, w, a, b, fee=0.001, slip=0.0002, delay=1, rounded=False, custom=None
):
    tape = t.px if custom is None else custom
    cash = BASE
    q = np.zeros(2)
    previous = np.full(2, -1.0)
    rows = []
    values = []
    rejected = 0
    scale = np.array([1e5, 1e4])
    changes = (
        np.flatnonzero(np.r_[True, np.any(w[a + 1 : b] != w[a : b - 1], axis=1)]) + a
    )
    pending = set(changes.tolist())
    for i in range(a, b + 1):
        tail = i == b
        if not tail and i not in pending:
            continue
        target = np.zeros(2) if tail else w[i]
        if not tail and np.array_equal(previous, target):
            continue
        when = i * 240 + (-5 if tail else delay)
        j = when - (a * 240 if custom is not None else 0)
        px = np.array([tape[0][j, 0], tape[1][j, 0]])
        if not np.isfinite(px).all():
            if tail:
                raise ValueError("unavailable close")
            pending.add(i + 1)
            continue
        v = cash + q @ px
        delta = v * target / px - q
        scale_buys = 1.0
        for sign in (-1, 1):
            need = np.maximum(0, sign * delta)
            prices = px * (1 + sign * slip)
            if sign > 0:
                cost = (need @ prices) * (1 + fee)
                if cost > cash:
                    scale_buys = cash / cost
                need *= scale_buys
            if rounded:
                need = np.floor(need * scale + 1e-9) / scale
                too_small = (need > 0) & (need * prices < 5)
                rejected += int(too_small.sum())
                need[too_small] = 0
            for k in range(2):
                if need[k] <= 0:
                    continue
                gross = prices[k] * need[k]
                commission = gross * fee
                cash -= sign * gross + commission
                q[k] += sign * need[k]
                assert cash >= -1e-6 and np.min(q) >= -1e-8
                cash = max(0.0, cash)
                q = np.maximum(q, 0.0)
                rows.append(
                    dict(
                        order_utc=time_string(when),
                        pair=ASSETS[k],
                        side="Buy" if sign > 0 else "Sell",
                        units=need[k],
                        market_open=px[k],
                        fill=prices[k],
                        fee=commission,
                        slippage=need[k] * px[k] * slip,
                        cash=cash,
                        btc=q[0],
                        eth=q[1],
                        closeout=tail,
                    )
                )
        previous = target
        values.append([when, cash, *q])
    assert not np.any(q > 1e-8) or rounded
    return float(cash), rows, rejected, np.array(values)


def ledger_marks(t, changes, a, b):
    p = np.column_stack([px[a * 240 : b * 240, 3] for px in t.px])
    for k in [0, 1]:
        idx = np.maximum.accumulate(
            np.where(np.isfinite(p[:, k]), np.arange(len(p)), 0)
        )
        p[:, k] = p[idx, k]
    steps = np.r_[0, (changes[:, 0] - a * 240).astype(int), len(p)]
    states = np.vstack([[BASE, 0, 0], changes[:, 1:]])
    account = np.repeat(states, np.diff(steps), axis=0)
    return account[:, 0] + account[:, 1] * p[:, 0] + account[:, 2] * p[:, 1]


def stress(t, w):
    rows = []
    for name, fee, slip, delay, rounded in [
        ("base", 10, 2, 1, False),
        ("base_lots", 10, 2, 1, True),
        ("stress", 15, 5, 5, False),
        ("stress_lots", 15, 5, 5, True),
        ("delay_15", 15, 5, 15, True),
        ("higher_fee", 25, 10, 5, True),
        ("fee_40", 40, 10, 5, True),
    ]:
        value, log, rejected, events = python_ledger(
            t, w, DEV, LAST, fee / 1e4, slip / 1e4, delay, rounded
        )
        eq = ledger_marks(t, events, DEV, LAST)
        bh = python_ledger(
            t, np.full_like(w, 0.5), DEV, LAST, fee / 1e4, slip / 1e4, delay, rounded
        )[0]
        if name in ["base", "stress"]:
            audit, states, fills = run(t, w, DEV, LAST, name == "stress", True)
            np.testing.assert_allclose(audit, eq, rtol=1e-9, atol=1e-7)
            np.testing.assert_allclose(
                sum(o["fee"] for o in log), states[-1, 4], rtol=1e-8
            )
            np.testing.assert_allclose(
                sum(o["slippage"] for o in log), states[-1, 5], rtol=1e-8
            )
            if name == "base":
                savecsv(OUT / "fills.csv", log)
        rows.append(
            dict(
                case=name,
                ending=value,
                net=value / BASE - 1,
                relative=value / bh,
                drawdown=maximum_dd(eq),
                orders=len(log),
                fee=sum(o["fee"] for o in log),
                slip=sum(o["slippage"] for o in log),
                small_orders_rejected=rejected,
            )
        )
    return rows


def sensitivities(t, w):
    base = core(t)
    bh = np.full_like(w, 0.5)
    q = months(t, DEV, LAST)
    ref = sliding(t, bh, q, True)
    rows = []
    for setting, n in [
        ("window", 90),
        ("lookback", 180),
        ("vol", 0.025),
        ("trigger", 0.06),
        ("brake", 0.20),
    ]:
        for coef in [0.9, 1.1]:
            value = round(n * coef) if n >= 1 else n * coef
            weights = allocate(t, base, **{setting: value})
            dd, eq, _ = run(t, weights, DEV, LAST, True)
            rolling = sliding(t, weights, q, True)
            rows.append(
                dict(
                    setting=setting,
                    value=value,
                    net=eq[-1] / BASE - 1,
                    drawdown=dd,
                    rolling=float(np.mean(rolling > ref)),
                )
            )
    return rows


def main():
    t = Tape()
    w = selected(t)
    tests = stress(t, w)
    variants = sensitivities(t, w)
    # Separately observed spot USDC prices. Same USDT signal and no conversion.
    usd = [
        np.load(
            Path(os.environ.get("YOTE_SPOT", ROOT / "work/spot")) / f"{asset}USDC.npy",
            mmap_mode="r",
        )
        for asset in ("BTC", "ETH")
    ]
    alternate = {}
    for name, weights in [("candidate", w), ("hold", np.full_like(w, 0.5))]:
        alternate[name] = (
            python_ledger(t, weights, HOLD, LAST, rounded=True, custom=usd)[0] / BASE
            - 1
        )
    write(
        OUT / "audit.json",
        dict(id=ID, execution=tests, perturbations=variants, usdc=alternate),
    )
    savecsv(OUT / "execution.csv", tests)
    print(
        [
            (r["case"], round(r["net"], 3), round(r["drawdown"], 4), r["orders"])
            for r in tests
        ]
    )
    print(
        [
            (
                r["setting"],
                r["value"],
                round(r["net"], 2),
                round(r["drawdown"], 2),
                round(r["rolling"], 2),
            )
            for r in variants
        ]
    )
    print(alternate)


if __name__ == "__main__":
    main()
