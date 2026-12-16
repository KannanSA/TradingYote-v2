"""Two-asset signal matrices. Positive = buy priority, zero = hold, negative = exit."""

import ctypes as c
import sys
import numpy as np
from common import WORK, CFG, ASSETS, load

NAMES = "equity btc eth fees slippage trades wins gains losses dd minutes stops targets stale halted btcTrades ethTrades".split()
TRADES = (
    "symbol entry_minute exit_minute qty entry_price exit_price fees net reason".split()
)

lib = c.CDLL(
    str(WORK / ("portfolio.dylib" if sys.platform == "darwin" else "portfolio.so"))
)
fn = lib.simulate
pointer = c.c_void_p
fn.argtypes = (
    [pointer] * 3 + [c.c_int] * 5 + [c.c_double] * 7 + [pointer, pointer, c.c_int]
)
fn.restype = c.c_int


def tapes(start, end):
    return tuple(load(a + ".price")[start:end] for a in ASSETS)


def replay(px, signals, cfg, stress=False, detail=False, delay=1):
    a, b = px
    n = len(a)
    freq = cfg["freq"]
    assert a.shape == b.shape == (n, 4) and n % 1440 == 0
    assert (
        a.flags.c_contiguous
        and b.flags.c_contiguous
        and a.dtype == b.dtype == np.float64
    )
    assert signals.shape == (n // freq, 2) and np.isfinite(signals).all()
    signals = np.ascontiguousarray(signals, dtype="f4")
    days = np.empty((n // 1440, len(NAMES)))
    trades = np.empty((n // freq + 1, len(TRADES))) if detail else None
    costs = "stress_" if stress else ""
    count = fn(
        a.ctypes.data,
        b.ctypes.data,
        signals.ctypes.data,
        n,
        freq,
        delay,
        cfg["hold"],
        cfg["cool"],
        cfg["stop"],
        cfg["take"],
        cfg["trail"],
        CFG[costs + "fee_bps"] / 1e4,
        CFG[costs + "slip_bps"] / 1e4,
        CFG["cash"],
        CFG["position_fraction"],
        days.ctypes.data,
        trades.ctypes.data if detail else None,
        len(trades) if detail else 0,
    )
    if count < 0:
        raise ValueError(f"simulation error {count}")
    if detail:
        trades = trades[:count].copy()
        np.testing.assert_allclose(
            trades[:, 7].sum(), days[-1, 0] - CFG["cash"], atol=1e-7
        )
        np.testing.assert_allclose(trades[:, 6].sum(), days[-1, 3], atol=1e-7)
    return days, trades
