"""Common time axis and local spot portfolio search. No order routing."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import os, json, csv, ctypes as ct, hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("YOTE_SWARM", ROOT / "work/swarm"))
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("YOTE_STUDY", ROOT / "work/study"))
ASSETS = ["BTCUSDT", "ETHUSDT"]
START = np.datetime64("2017-08-17T00:00")
END = np.datetime64("2026-12-15T00:00")
STEP = np.timedelta64(240, "m")
BASE = 641.25


def index(date):
    return int((np.datetime64(date) - START) // STEP)


DEV, HOLD, LAST = map(index, ["2020-01-01", "2025-01-01", "2026-12-15"])


def write(file, obj):
    file = Path(file)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ffill(x):
    k = np.maximum.accumulate(
        np.where(np.isfinite(x), np.arange(len(x))[:, None], -1), axis=0
    )
    return np.where(k >= 0, x[k, np.arange(x.shape[1])], np.nan)


class Tape:
    def __init__(self):
        self.time = np.arange(START, END, STEP)
        records = []
        self.px = []
        for sym in ASSETS:
            with np.load(DATA / (sym + ".summary.npz")) as z:
                records.append({k: z[k].reshape(-1, 4) for k in z.files})
            self.px.append(np.load(DATA / (sym + ".price.npy"), mmap_mode="r"))
        valid = np.column_stack([s["ok"].all(1) for s in records])
        self.valid = np.vstack([np.zeros((1, 2), bool), valid[:-1]])

        def field(name, method):
            a = np.column_stack([method(s[name]) for s in records])
            return np.where(
                self.valid, np.vstack([np.full((1, 2), np.nan), a[:-1]]), np.nan
            )

        self.close = ffill(field("c", lambda a: a[:, -1]))
        self.open = field("o", lambda a: a[:, 0])
        self.high = field("h", lambda a: a.max(1))
        self.low = field("l", lambda a: a.min(1))
        self.volume = field("vol", lambda a: a.sum(1))
        self.flow = 2 * field("buy", lambda a: a.sum(1)) / self.volume - 1
        self.cache = {}
        assert len(self.time) == LAST == len(self.close) and all(
            len(p) == LAST * 240 for p in self.px
        )

    def prices(self, lag=1):
        if lag not in self.cache:
            op = np.column_stack([p[lag::240, 0] for p in self.px])
            marks = ffill(np.column_stack([p[239::240, 3] for p in self.px]))
            last = np.column_stack([p[235::240, 0] for p in self.px])
            self.cache[lag] = np.ascontiguousarray(
                np.column_stack([op, marks, last]), dtype=float
            )
        return self.cache[lag]


@lru_cache(None)
def native():
    f = ct.CDLL(str(OUT / "portfolio.so")).run
    p = ct.c_void_p
    f.argtypes = [p, p, ct.c_int, ct.c_double, ct.c_double, ct.c_double, p, p, p]
    f.restype = ct.c_int
    return f


def replay(t, w, start=DEV, end=HOLD, stress=False, detail=False, delay=None):
    delay = delay or (5 if stress else 1)
    p = t.prices(delay)[start:end]
    w = np.ascontiguousarray(w[start:end], dtype="f8")
    n = end - start
    assert p.shape == (n, 6) and w.shape == (n, 2) and 0 < delay < 235
    eq = np.empty(n)
    states = np.zeros((n, 8)) if detail else None
    trades = np.zeros((n + 1, 2)) if detail else None
    count = native()(
        p.ctypes.data,
        w.ctypes.data,
        n,
        0.0015 if stress else 0.001,
        0.0005 if stress else 0.0002,
        BASE,
        eq.ctypes.data,
        states.ctypes.data if detail else None,
        trades.ctypes.data if detail else None,
    )
    if count < 0:
        raise ValueError("invalid replay " + str(count))
    if detail:
        return eq, states, trades
    return eq, count


def passive(t, start, end, stress=False):
    return replay(t, np.full(t.close.shape, 0.5), start, end, stress)[0]


def returns(a, ends=None):
    y = np.r_[BASE, a if ends is None else a[ends]]
    return y[1:] / y[:-1] - 1


@lru_cache(None)
def dates(a, b):
    times = START + np.arange(a, b) * STEP
    month = times.astype("datetime64[M]").astype(int)

    def ends(xs):
        return np.flatnonzero(np.r_[xs[:-1] != xs[1:], True])

    return (
        times,
        ends(month // 12),
        ends(month // 3),
        ends(month),
        ends(times.astype("datetime64[D]")),
    )


def maximum_dd(y):
    return float(np.max(1 - y / np.maximum.accumulate(np.r_[BASE, y])[1:]))


def rolling(t, start, end, stress=False):
    # Reset 50/50 monthly and hold for 365 days for each independent comparison.
    times = dates(start, end)[0]
    steps = np.arange(0, end - start - 365 * 6 + 1, 6)
    steps = steps[
        times[steps].astype("datetime64[M]") == times[steps].astype("datetime64[D]")
    ]
    lag = 5 if stress else 1
    v = t.prices(lag)[start:end]
    beg = v[steps, :2]
    last = v[steps + 365 * 6 - 1, 4:6]
    ok = np.isfinite(beg + last).all(1)
    fee, slip = (0.0015, 0.0005) if stress else (0.001, 0.0002)
    return steps[ok], np.mean(last[ok] / beg[ok], 1) * (1 - slip) * (1 - fee) / (
        (1 + slip) * (1 + fee)
    )


def compare(a, b, start, end, windows):
    times, y, q, mon, day = dates(start, end)
    yr, by = returns(a, y), returns(b, y)
    adv = (1 + yr) / (1 + by)
    wd, ratio = windows
    u = np.r_[BASE, a]
    rel = u[wd + 365 * 6] / u[wd] / ratio
    return dict(
        net=float(a[-1] / BASE - 1),
        multiple=float(a[-1] / b[-1]),
        dd=maximum_dd(a),
        wins=int((yr > by).sum()),
        positive=int((yr > 0).sum()),
        rolling=float(np.mean(rel > 1)),
        median=float(np.median(rel)),
        worst=float(np.min(adv)),
        weak=float(np.min(yr)),
        quarters=int((returns(a, q) > returns(b, q)).sum()),
    )


class Judge:
    def __init__(self, t, start=DEV, end=HOLD):
        self.t = t
        self.start = start
        self.end = end
        self.refs = [passive(t, start, end, stress) for stress in (False, True)]
        self.rolling = [rolling(t, start, end, stress) for stress in (False, True)]

    def run(self, w):
        a, b = self.start, self.end
        eq, n = replay(self.t, w, a, b)
        hi, _ = replay(self.t, w, a, b, True)
        r = compare(eq, self.refs[0], a, b, self.rolling[0])
        s = compare(hi, self.refs[1], a, b, self.rolling[1])
        r.update(
            fills=n,
            stress=s["net"],
            stress_dd=s["dd"],
            stress_multiple=s["multiple"],
            stress_rolling=s["rolling"],
            stress_wins=s["wins"],
        )
        worst = max(r["dd"], s["dd"])
        score = (
            np.log(min(r["multiple"], s["multiple"]))
            + 0.28 * min(r["wins"], s["wins"])
            + 1.6 * min(r["rolling"], s["rolling"])
            + 0.32 * np.log(min(s["worst"], r["worst"]))
            - 4 * worst
            - 8 * max(0, worst - 0.25)
        )
        r.update(rank=float(score), low=bool(worst <= 0.25 and n >= 8))
        return r


def encode(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
    )


def savecsv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def screen(name, candidates, *, stop=HOLD, output=OUT):
    t = Tape()
    folder = output / name
    folder.mkdir(exist_ok=True)
    j = Judge(t, end=stop)
    rows = []
    top = {}
    import heapq

    heaps = [[], [], [], []]
    print(
        name,
        "development buy-hold",
        j.refs[0][-1] / BASE - 1,
        "rolling starts",
        len(j.rolling[0][0]),
        flush=True,
    )
    for i, (spec, w) in enumerate(candidates(t)):
        w = np.asarray(w, dtype="f8")
        assert (
            w.shape == t.close.shape
            and np.isfinite(w).all()
            and np.min(w) >= -1e-8
            and np.max(w.sum(1)) <= 1.0000001
        ), (i, spec)
        w = np.maximum(w, 0.0)
        w /= np.maximum(1.0, w.sum(1, keepdims=True))
        r = j.run(w)
        token = hashlib.sha256((name + encode(spec)).encode()).hexdigest()[:14]
        r.update(track=name, id=token, spec=encode(spec))
        rows.append(r)
        ranks = [
            r["rank"],
            r["rank"] if r["low"] else None,
            min(r["multiple"], r["stress_multiple"]) if r["low"] else None,
            r["net"],
        ]
        for heap, rank in zip(heaps, ranks):
            if rank is not None and (len(heap) < 24 or rank > heap[0][0]):
                heapq.heappush(heap, (rank, i))
                top[i] = w.copy()
                if len(heap) > 24:
                    _, old = heapq.heappop(heap)
                    if not any(x[1] == old for h in heaps for x in h):
                        top.pop(old, None)
        if (i + 1) % 1000 == 0:
            print(name, i + 1, flush=True)
    assert len(rows) > 0 and len({r["id"] for r in rows}) == len(rows), (
        "Ensure all settings are uniquely named"
    )
    savecsv(folder / "screen.csv", rows)
    best = sorted(top, key=lambda i: (rows[i]["low"], rows[i]["rank"]), reverse=True)
    np.savez_compressed(folder / "weights.npz", **{rows[i]["id"]: top[i] for i in best})
    write(
        folder / "selection.json",
        dict(
            n=len(rows),
            early=int(sum(r["multiple"] > 1 for r in rows)),
            low_wins=int(sum(r["multiple"] > 1 and r["low"] for r in rows)),
            primary=rows[best[0]],
            frozen=[rows[i] for i in best],
            sha256=sha(folder / "weights.npz"),
        ),
    )
    print(
        name,
        len(rows),
        "beat benchmark",
        sum(r["multiple"] > 1 for r in rows),
        "with low DD",
        sum(r["multiple"] > 1 and r["low"] for r in rows),
        "selected",
        rows[best[0]],
        flush=True,
    )
    return rows
