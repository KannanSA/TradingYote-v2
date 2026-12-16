"""Decision time is the end of the last complete hour. No trade uses its closing price."""

import json
import numpy as np
from context import OUT, ASSETS, WORK, END, START, F, P, save, load, digest
from common import DATA


def lag(x, n):
    y = np.full(x.shape, np.nan)
    y[n:] = x[:-n]
    return y


def mean(x, n):
    # Gaps are missing observations. Exclude sparse lookbacks, especially at small scales.
    m = np.isfinite(x)
    num = np.pad(np.cumsum(np.where(m, x, 0.0), axis=0), ((1, 0), (0, 0)))
    den = np.pad(np.cumsum(m, axis=0), ((1, 0), (0, 0)))
    k = den[n:] - den[:-n]
    a = np.full_like(x, np.nan)
    np.divide(num[n:] - num[:-n], k, out=a[n - 1 :], where=k >= n * 0.96)
    return a


def extreme(x, n, high):
    # The current hour is already closed.
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    a = np.full_like(x, np.nan)
    a[n - 1 :] = (np.fmax if high else np.fmin).reduce(w, axis=-1)
    return a


def extract(src):
    ok = src["ok"]
    c, h, l, v, b = [
        np.where(ok, src[k], np.nan) for k in ("c", "h", "l", "vol", "buy")
    ]
    r = np.log(c / lag(c, 1))
    flow = 2 * b / v - 1
    features = {}
    sigma = np.sqrt(mean(r * r, 168)).clip(0.001, 0.07)
    features["volatility"] = np.log(sigma * 100)
    features["relative_vol"] = np.log(sigma / sigma[:, ::-1])
    features["bar_position"] = (2 * c - l - h) / np.maximum(h - l, c * 0.00001)
    features["range"] = np.log(h / l) / sigma
    features["volume"] = np.log(v / mean(v, 168))
    for n in [4, 12, 24, 72, 168, 336, 720, 1440]:
        z = np.log(c / lag(c, n)) / (sigma * np.sqrt(n))
        features[f"move{n}"] = z
        features[f"rel{n}"] = z - z[:, ::-1]
        features[f"gap{n}"] = np.log(c / mean(c, n)) / (sigma * np.sqrt(n))
        features[f"flow{n}"] = mean(flow, n) * 10
        features[f"vol{n}"] = np.sqrt(mean(r * r, n)) / sigma - 1
        if n <= 168:
            features[f"activity{n}"] = np.log(mean(v, n) / mean(v, 720))
            features[f"imbalance{n}"] = mean(flow, n) - mean(flow, 336)
        if n in (24, 168, 720):
            high = extreme(h, n, True)
            low = extreme(l, n, False)
            features[f"location{n}"] = (c - low) / np.maximum(
                high - low, c * 0.00001
            ) * 2 - 1
            features[f"draw{n}"] = np.log(c / high) / (sigma * np.sqrt(n))
    features["asset"] = np.ones_like(c) * np.array([-1, 1])
    i = np.arange(1, len(c) + 1)
    for period in [24, 168]:
        for wave in [np.sin, np.cos]:
            features[wave.__name__ + str(period)] = np.repeat(
                wave(i[:, None] * 2 * np.pi / period), 2, axis=1
            )

    # The decision at 00:00 uses 23:00 through 23:59. Index 0 has no prior history.
    def align(a):
        return np.concatenate([np.full_like(a[:1], np.nan), a[F - 1 : -1 : F]])

    X = np.stack([align(x) for x in features.values()], axis=2)
    valid = (
        np.isfinite(align(c))
        & np.isfinite(align(sigma))
        & (np.isfinite(X).mean(2) > 0.85)
    )
    X = np.clip(X, -10, 10)
    return X, valid, align(sigma), list(features)


def targets(price, i, sigma):
    # Entry one minute after the decision, exit at the same delay. Purge all missing paths.
    op = price[:, 0]
    bad = np.r_[0, np.cumsum(~np.isfinite(op))]
    outputs = []
    for h in P["horizons"]:
        a = i + 1
        b = a + h * 60
        y = np.full(len(i), np.nan)
        j = np.flatnonzero(b < len(op))
        j = j[bad[b[j] + 1] == bad[a[j]]]
        net = np.log(op[b[j]] / op[a[j]]) + np.log(
            (1 - 0.0002) * (1 - 0.001) / ((1 + 0.0002) * (1 + 0.001))
        )
        y[j] = np.clip(net / (sigma[j] * np.sqrt(h)), -3, 3)
        outputs.append(y)
    return np.stack(outputs, axis=1)


def main():
    meta = json.loads((WORK / "data.json").read_text())
    for m, asset in zip(meta, ASSETS):
        assert (
            m["asset"] == asset and digest(DATA / (asset + ".parquet")) == m["sha256"]
        )
    src = {}
    for asset in ASSETS:
        with np.load(WORK / (asset + ".summary.npz")) as f:
            for key in f.files:
                src.setdefault(key, []).append(f[key])
    X, valid, vol, names = extract({k: np.column_stack(v) for k, v in src.items()})
    i = np.arange(0, END, F * 60)
    assert len(X) == len(i)
    y = np.stack(
        [
            targets(load(asset + ".price"), i, vol[:, k])
            for k, asset in enumerate(ASSETS)
        ],
        axis=1,
    )
    np.savez(OUT / "panel.npz", X=X, valid=valid, i=i, y=y)
    save(
        "features.json",
        dict(
            names=names,
            source=meta,
            observations=valid.sum(0).tolist(),
            first=str(START),
            panel_sha256=digest(OUT / "panel.npz"),
        ),
    )
    print(X.shape, valid.sum(0))


if __name__ == "__main__":
    main()
