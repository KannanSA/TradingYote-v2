"""Build time-aligned spot data and causal feature windows from the verified Parquets."""

import hashlib
import json
import subprocess
import numpy as np
import pyarrow.parquet as pq
from common import ROOT, DATA, WORK, ASSETS, M0, END, DEV, HOLD, write

FIELDS = ["open_ms", "open", "high", "low", "close", "volume", "taker_buy", "trades"]
FORMAT = np.dtype(
    [(name, "<i8" if name in ("open_ms", "trades") else "<f8") for name in FIELDS]
)


def lag(a, n):
    result = np.empty(len(a))
    result[:n] = np.nan
    result[n:] = a[:-n]
    return result


def build(asset, checksum):
    path = DATA / f"{asset}.parquet"
    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    if digest != checksum:
        raise ValueError("Parquet checksum mismatch")
    t = pq.read_table(path)
    raw = {k: t[k].to_numpy() for k in t.column_names}
    ms = raw["open_ms"]
    idx = ms // 60000 - M0
    if not (np.diff(ms) > 0).all():
        raise ValueError("Reversed prices")
    # Off-grid, empty and malformed minutes cannot trade or train.
    ok = (
        (idx >= 0)
        & (idx < END)
        & (ms % 60000 == 0)
        & (raw["close_ms"] == ms + 59999)
        & (raw["trades"] > 0)
        & (raw["volume"] > 0)
    )
    idx = idx[ok]
    if np.any(np.diff(idx) <= 0):
        raise ValueError("duplicate times")
    table = np.empty(len(idx), dtype=FORMAT)
    for k in FIELDS:
        table[k] = raw[k][ok]
        if not np.isfinite(table[k]).all():
            raise ValueError(k)
    for v in ("open", "close"):
        assert np.all(
            (table[v] >= table["low"])
            & (table[v] <= table["high"])
            & (table["low"] > 0)
        )
    tmp = WORK / f"{asset}.tmp"
    table.tofile(tmp)
    sample = WORK / (asset + ".windows")
    subprocess.run([ROOT / "build/sample", tmp, sample, str(M0)], check=True)
    tmp.unlink()
    # Out-of-sample interval available to the separate original-engine sanity check.
    table[(idx >= DEV) & (idx < HOLD)].tofile(WORK / f"{asset}.dev.bars")
    rec = np.fromfile(sample, dtype=[("i", "<i8"), ("x", "<f4", (8, 8))])
    sample.unlink()
    # Dense minutes retain empty locations as missing. No tradable row is invented.
    tape = np.full((END, 4), np.nan)
    for j, k in enumerate(["open", "high", "low", "close"]):
        tape[idx, j] = table[k]
    np.save(WORK / f"{asset}.price", tape)
    oo, hi, lo, cl = (a.reshape(-1, 60) for a in tape.T)
    vol = np.zeros((END, 2))
    vol[idx, 0] = table["volume"]
    vol[idx, 1] = table["taker_buy"]
    volumes, buys = vol.reshape(-1, 60, 2).sum(axis=1).T
    close = cl[:, -1]
    high = hi.max(axis=1)
    low = lo.min(axis=1)
    open_ = oo[:, 0]
    complete = np.isfinite(high)
    # One-hour return, range, location, order flow, volume change, 6h and 24h returns, volatility.
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.log(close / lag(close, 1))
        corr = np.log(cl[:, 1:] / cl[:, :-1])
        f = np.column_stack(
            [
                100 * r,
                100 * np.log(high / low),
                2 * (close - low) / np.maximum(high - low, 1e-8) - 1,
                2 * buys / volumes - 1,
                np.log((volumes + 1e-6) / (lag(volumes, 1) + 1e-6)),
                35 * np.log(close / lag(close, 6)),
                18 * np.log(close / lag(close, 24)),
                100 * np.sqrt(np.sum(corr**2, axis=1)),
            ]
        )
    f = np.clip(f, -6, 6).astype("f4")
    valid = (
        np.convolve(complete.astype(int), np.ones(32, dtype=int), "full")[
            : len(complete)
        ]
        == 32
    )
    xx = np.lib.stride_tricks.sliding_window_view(f, 8, axis=0).transpose(0, 2, 1)
    keep = valid[7:] & np.isfinite(xx).all(axis=(1, 2))
    hourly = np.arange(8, len(f) + 1)[keep] * 60
    np.savez(WORK / f"{asset}.hour.npz", i=hourly, x=xx[keep])
    np.savez(WORK / f"{asset}.minute.npz", i=rec["i"], x=rec["x"])
    np.savez(
        WORK / f"{asset}.summary.npz",
        o=open_,
        h=high,
        l=low,
        c=close,
        vol=volumes,
        buy=buys,
        ok=complete,
    )
    meta = {
        "asset": asset,
        "sha256": digest,
        "source": len(ms),
        "clean": len(idx),
        "valid_hourly_windows": len(hourly),
        "valid_minute_windows": len(rec),
        "complete_hours": int(complete.sum()),
    }
    print(meta, flush=True)
    return meta


if __name__ == "__main__":
    manifest = {
        r["symbol"]: r["sha256"]
        for r in json.loads((DATA / "coverage.json").read_text())
    }
    write("data.json", [build(a, manifest[a]) for a in ASSETS])
