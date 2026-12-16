"""Generate fee-inclusive, stop-aware payoff targets for a second set of models."""

import ctypes as c
import numpy as np
import sys
from context import OUT, ASSETS, F, load, save, digest

CONTRACTS = [(24, 0.035, 0.07), (72, 0.05, 0.12), (168, 0.07, 0.18), (336, 0.085, 0.26)]


def label(px, h, stop, take, freq=F * 60):
    path = OUT / ("labels.dylib" if sys.platform == "darwin" else "labels.so")
    fn = c.CDLL(str(path)).labels
    fn.restype = None
    fn.argtypes = [
        c.c_void_p,
        c.c_int64,
        c.c_int64,
        c.c_int,
        c.c_double,
        c.c_double,
        c.c_void_p,
    ]
    assert (
        px.dtype == np.float64
        and px.flags.c_contiguous
        and px.shape[1] == 4
        and len(px) % freq == 0
    )
    y = np.full(len(px) // freq, np.nan)
    fn(px.ctypes.data, len(px), freq, h * 60, stop, take, y.ctypes.data)
    return y


if __name__ == "__main__":
    y = np.stack(
        [
            np.stack([label(load(a + ".price"), *k) for k in CONTRACTS], axis=1)
            for a in ASSETS
        ],
        axis=1,
    )
    np.save(OUT / "payoffs", y)
    save(
        "payoffs.json",
        dict(
            contracts=CONTRACTS,
            finite=np.isfinite(y).sum(0).tolist(),
            sha256=digest(OUT / "payoffs.npy"),
        ),
    )
    print(y.shape, np.nanmin(y), np.nanmax(y))
