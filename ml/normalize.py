"""Canonical UTC minute candles, compact replay input and auditable gap inventory."""

from history import CACHE, ROOT, PAIRS, MIN, utc, klines
import hashlib, json
from zipfile import ZipFile
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

NAMES = [
    "open_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_ms",
    "quote_volume",
    "trades",
    "taker_buy",
    "taker_buy_quote",
    "ignore",
]
TYPES = {
    name: (pa.int64() if name in ["open_ms", "close_ms", "trades"] else pa.float64())
    for name in NAMES
}
SCHEMA = pa.schema(list(TYPES.items())[:-1])


def normalize(table):
    arrays = []
    for k in SCHEMA.names:
        arr = table[k].to_numpy()
        if k in ["open_ms", "close_ms"] and arr[0] > 10**14:
            arr = arr // 1000
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def from_zip(entry):
    path = CACHE / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError(path)
    with ZipFile(path) as z:
        src = pa.BufferReader(z.read(z.namelist()[0]))
        t = csv.read_csv(
            src,
            read_options=csv.ReadOptions(column_names=NAMES),
            convert_options=csv.ConvertOptions(column_types=TYPES),
        )
    return normalize(t)


def holes(stamps, first, end):
    boundary = np.r_[first - MIN, np.unique(stamps // MIN * MIN), end]
    missing = np.flatnonzero(np.diff(boundary) > MIN)
    return [(int(boundary[i] + MIN), int(boundary[i + 1])) for i in missing]


def make(sym, meta):
    first, end = meta["starts"][sym], meta["cutoff"]
    tables = [from_zip(f) for f in meta["archives"] if f["file"].startswith(sym)]
    t = pa.concat_tables(tables)
    times = t["open_ms"].to_numpy()
    if not np.all(np.diff(times) > 0):
        raise ValueError("overlap or reversed archive")
    missing = holes(times, first, end)
    print(sym, len(t), "archive rows and", len(missing), "ranges to check", flush=True)
    extra = []
    for a, b in missing:
        while a < b:
            batch = klines(sym, a, b)
            if not batch:
                break
            extra.extend(batch)
            assert int(batch[-1][0]) >= a
            a = int(batch[-1][0]) + MIN
    if extra:
        arr = pa.Table.from_arrays(
            [
                np.asarray(
                    col, dtype=np.int64 if TYPES[k] == pa.int64() else np.float64
                )
                for k, col in zip(NAMES, zip(*extra))
            ],
            names=NAMES,
        )
        t = pa.concat_tables([t, normalize(arr)]).sort_by([("open_ms", "ascending")])
    t = t.combine_chunks()
    col = {k: t[k].to_numpy() for k in SCHEMA.names}
    stamps = col["open_ms"]
    assert stamps[0] == first and stamps[-1] < end
    assert np.all(np.diff(stamps) > 0)
    # Retain the exchange timestamps, even when maintenance interrupted the candle.
    assert all(np.isfinite(c).all() for c in col.values())
    assert np.all(col["low"] > 0) and np.all(col["volume"] >= 0)
    for k in ["open", "close"]:
        assert np.all(col["high"] >= col[k]) and np.all(col["low"] <= col[k])
    assert np.all(col["taker_buy"] >= 0) and np.all(
        col["taker_buy"] <= col["volume"] + 1e-8
    )
    missing = holes(stamps, first, end)
    gaps = [
        dict(
            start_utc=utc(a).isoformat(),
            end_exclusive_utc=utc(b).isoformat(),
            minutes=(b - a) // MIN,
        )
        for a, b in missing
    ]
    path = ROOT / f"{sym}.parquet"
    pq.write_table(t, path, compression="zstd", row_group_size=100000)
    # Little-endian record: epoch ms, OHLC, base volume, aggressor buy volume, number of trades.
    rec = np.empty(
        len(t),
        dtype=[("open_ms", "<i8")]
        + [(k, "<f8") for k in ["open", "high", "low", "close", "volume", "taker_buy"]]
        + [("trades", "<i8")],
    )
    for k in rec.dtype.names:
        rec[k] = col[k]
    rec.tofile(ROOT / f"{sym}.bars")
    info = dict(
        symbol=sym,
        rows=len(t),
        first=utc(int(stamps[0])).isoformat(),
        last=utc(int(stamps[-1])).isoformat(),
        archive_rows=len(t) - len(extra),
        rest_rows=len(extra),
        zero_volume=int(np.sum(col["volume"] == 0)),
        gap_minutes=sum(g["minutes"] for g in gaps),
        off_grid=int(np.sum(stamps % MIN != 0)),
        irregular_close=int(np.sum(col["close_ms"] != stamps + MIN - 1)),
        extra_opens=int(len(t) - len(np.unique(stamps // MIN))),
        gaps=gaps,
        sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
    )
    assert (
        info["rows"] - info["extra_opens"] + info["gap_minutes"] == (end - first) // MIN
    )
    print({k: v for k, v in info.items() if k != "gaps"}, flush=True)
    return info


if __name__ == "__main__":
    meta = json.loads((ROOT / "archives.json").read_text())
    details = [make(sym, meta) for sym in PAIRS]
    (ROOT / "coverage.json").write_text(json.dumps(details, indent=2))
