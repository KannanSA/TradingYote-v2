"""Check the original Binance parquet hashes and isolate the known daily series."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .book import DAY, END, EPOCH, PAIRS, START

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE = ROOT / "work/forward-test"
MARKET = ROOT / "data/1m"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write(path, data, once=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if once:
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    else:
        tmp.replace(path)


def load_minutes():
    import pyarrow.parquet as pq

    count = (END - START).days * DAY
    first = (START - EPOCH).days * DAY
    tape = np.full((count, 4, 2), np.nan)
    sources = {}
    for j, pair in enumerate(PAIRS):
        source = MARKET / f"{pair}.parquet"
        key = digest(source)
        if key != next(
            v["sha256"]
            for v in json.loads((MARKET / "coverage.json").read_text())
            if v["symbol"] == pair
        ):
            raise ValueError("Input checksum mismatch")
        names = [
            "open_ms",
            "close_ms",
            "open",
            "high",
            "low",
            "close",
            "trades",
            "volume",
        ]
        last = -1
        for batch in pq.ParquetFile(source).iter_batches(columns=names):
            begin, end, op, hi, lo, cl, n, v = (
                batch.column(x).to_numpy() for x in names
            )
            idx = begin // 60000 - first
            valid = (
                (idx >= 0)
                & (idx < count)
                & (begin % 60000 == 0)
                & (end == begin + 59999)
                & (n > 0)
                & (v > 0)
            )
            if not valid.any():
                continue
            z = idx[valid]
            if z[0] <= last or (np.diff(z) <= 0).any():
                raise ValueError("Invalid minute time")
            last = z[-1]
            if not (
                (lo > 0)
                & (lo <= op)
                & (lo <= cl)
                & (hi >= op)
                & (hi >= cl)
                & np.isfinite(hi)
            )[valid].all():
                raise ValueError("Invalid candle")
            tape[z, :, j] = np.column_stack([op, hi, lo, cl])[valid]
        sources[pair] = {
            "sha256": key,
            "valid_minutes": int(np.isfinite(tape[:, 3, j]).sum()),
        }
    # As-of close for training only. No trading on manufactured bars.
    known = np.isfinite(tape[:, 3]).all(axis=1)
    for j in range(2):
        valid = np.isfinite(tape[:, 3, j])
        prev = np.maximum.accumulate(np.where(valid, np.arange(count), 0))
        missing = ~valid & (prev > 0)
        tape[missing, :, j] = tape[prev[missing], 3, j, None]
    daily = tape[DAY - 1 :: DAY, 3].copy()
    if not np.isfinite(daily).all():
        raise ValueError("Daily seed incomplete")
    return (
        tape,
        known,
        {
            "sources": sources,
            "start": str(START),
            "exclusive": str(END),
            "close": daily.tolist(),
        },
    )


if __name__ == "__main__":
    _, _, seed = load_minutes()
    dest = STATE / "seed.json"
    if dest.exists():
        if json.loads(dest.read_text()) != seed:
            raise ValueError("Existing training seed differs")
    else:
        write(dest, seed, once=True)
    print(
        len(seed["close"]),
        "previously examined UTC days",
        seed["sources"],
        digest(dest),
    )
