"""Check sensitivity to the market where a signal is filled. Uses public spot files only."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from context import OUT, HOLD, END, START, stamp, digest, save, read
import history, normalize

QUOTE = ("BTCUSDC", "ETHUSDC")
ARCHIVE = OUT / "usdc"
history.CACHE = normalize.CACHE = ARCHIVE


def calendar():
    days = np.arange(
        np.datetime64(START) + HOLD // 1440, np.datetime64(START) + END // 1440, 1
    )
    months = np.unique(days.astype("datetime64[M]"))[:-1]
    return [str(d) for d in months] + [
        str(d)
        for d in days[days.astype("datetime64[M]") == days[-1].astype("datetime64[M]")]
    ]


def fetch():
    ARCHIVE.mkdir(exist_ok=True)
    tasks = [(s, d) for s in QUOTE for d in calendar()]
    if (OUT / "usdc-archives.json").exists():
        rows = read("usdc-archives.json")
        if all(
            (ARCHIVE / r["file"]).is_file()
            and digest(ARCHIVE / r["file"]) == r["sha256"]
            for r in rows
        ):
            return rows
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(history.get_archive, tasks))
    for task, r in zip(tasks, rows):
        if r is None:
            raise ValueError(task)
    save("usdc-archives.json", rows)
    return rows


def main():
    rows = fetch()
    output = {}
    first = int(np.datetime64(stamp(HOLD)[:-1], "ms").astype(int))
    for sym in QUOTE:
        indices = []
        result = np.full((END - HOLD, 4), np.nan)
        for f in rows:
            if not f["file"].startswith(sym):
                continue
            t = normalize.from_zip(f)
            ms = t["open_ms"].to_numpy()
            ok = (
                (t["trades"].to_numpy() > 0)
                & (t["volume"].to_numpy() > 0)
                & (ms % 60000 == 0)
                & (t["close_ms"].to_numpy() == ms + 59999)
            )
            i = (ms[ok] - first) // 60000
            assert np.all((i >= 0) & (i < len(result)))
            indices.extend(i)
            result[i] = np.column_stack(
                [t[k].to_numpy()[ok] for k in ["open", "high", "low", "close"]]
            )
        assert (np.diff(indices) > 0).all()
        valid = result[indices]
        assert np.isfinite(valid).all() and np.all(valid[:, 2] > 0)
        assert np.all(valid[:, 1] >= valid[:, [0, 3]].max(1)) and np.all(
            valid[:, 2] <= valid[:, [0, 3]].min(1)
        )
        path = OUT / (sym + ".npy")
        np.save(path, result)
        output[sym] = dict(
            valid=len(indices),
            unavailable=len(result) - len(indices),
            sha256=digest(path),
        )
        print(sym, output[sym], flush=True)
    save("usdc-data.json", output)


if __name__ == "__main__":
    main()
