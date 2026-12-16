"""Spot exposure from quarterly conditional forecasts of returns and adverse moves.
Purely historical data. Forests exported as numeric arrays, never pickled.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("YOTE_SWARM", ROOT / "work/swarm")) / "learning"
SOURCE = Path(os.environ.get("YOTE_SPOT", ROOT / "work/spot"))
STUDY = Path(os.environ.get("YOTE_STUDY", ROOT / "work/study"))
START = np.datetime64("2017-08-17T00:00")
END = np.datetime64("2026-12-15T00:00")
SEED = 30049
FREQ = 240
HORIZONS = (1, 3, 7, 14)
PURGE = 24 * 60
TICK = np.timedelta64(1, "m")
VERSION = 1


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets(i, sigma, p):
    """Log return after two fills and worst downside from entry observed on a 4h grid."""
    price = p[:, 0]
    holes = np.r_[0, np.cumsum(~np.isfinite(price))]
    charge = np.log(0.9998 * 0.999 / (1.0002 * 1.001))
    y = np.full((len(i), len(HORIZONS) * 2), np.nan)
    for j, h in enumerate(HORIZONS):
        a = i + 1
        z = a + h * 1440
        k = np.flatnonzero(z < len(price))
        k = k[holes[z[k] + 1] == holes[a[k]]]
        x = price[a[k]]
        lows = np.minimum.reduce(
            [price[a[k] + step * FREQ] for step in range(1, h * 6 + 1)]
        )
        denom = np.clip(sigma[k] * np.sqrt(h * 24), 0.01, 0.35)
        y[k, j] = (np.log(price[z[k]] / x) + charge) / denom
        y[k, j + len(HORIZONS)] = np.minimum(0, np.log(lows / x) + charge) / denom
    return y.clip(-3, 3)


def pack(model):
    size = max(t.tree_.node_count for t in model.estimators_)
    out = np.zeros(
        (len(model.estimators_), size, 4 + len(HORIZONS) * 2), dtype=np.float64
    )
    for j, t in enumerate(model.estimators_):
        g = t.tree_
        out[j, : g.node_count] = np.column_stack(
            [
                g.children_left,
                g.children_right,
                g.feature,
                g.threshold,
                g.value[:, :, 0],
            ]
        )
    return out


def predict(matrix, data):
    z = np.where(np.isfinite(matrix), matrix, data["median"]).astype("f4")
    forest = data["forest"]
    estimate = np.zeros((len(z), len(HORIZONS) * 2))
    rows = np.arange(len(z))
    for tree in forest:
        nodes = np.zeros(len(z), dtype=np.int32)
        for _ in range(8):
            f = tree[nodes]
            nodes = np.where(
                f[:, 0] < 0,
                nodes,
                np.where(z[rows, f[:, 2].astype(int)] <= f[:, 3], f[:, 0], f[:, 1]),
            ).astype(np.int32)
        estimate += tree[nodes, 4:]
    return ((estimate / len(forest) - data["centre"]) / data["scale"]).clip(-4, 4)


def train():
    from sklearn.ensemble import ExtraTreesRegressor

    HOME.mkdir(parents=True, exist_ok=True)
    src = SOURCE / "panel.npz"
    info = json.loads((SOURCE / "features.json").read_text())
    if sha(src) != info["panel_sha256"]:
        raise ValueError("Feature panel hash mismatch")
    with np.load(src) as d:
        X, i, valid = d["X"], d["i"], d["valid"]
    assert np.array_equal(i, np.arange(0, (END - START) // TICK, FREQ))
    sigma = np.exp(X[:, :, info["names"].index("volatility")]) / 100.0
    y = np.stack(
        [
            targets(
                i, sigma[:, j], np.load(STUDY / f"{s}USDT.price.npy", mmap_mode="r")
            )
            for j, s in enumerate(["BTC", "ETH"])
        ],
        axis=1,
    )
    use = valid & np.isfinite(y).all(2)
    edges = [
        np.datetime64(f"{year}-{q:02}-01T00:00")
        for year in range(2019, 2027)
        for q in [1, 4, 7, 10]
    ] + [END]

    def fold(index):
        a = edges[index]
        b = edges[min(index + 1, len(edges) - 1)]
        start = int((a - START) // TICK)
        end = int((b - START) // TICK)
        training = use & ((i + max(HORIZONS) * 1440 + 1 + PURGE < start)[:, None])
        calibration = valid & ((i >= start - 180 * 1440) & (i < start))[:, None]
        testing = valid & ((i >= start) & (i < end))[:, None]
        x = X[training]
        med = np.nanmedian(x, axis=0)
        if not np.isfinite(med).all() or len(x) < 1000:
            raise ValueError("insufficient history")

        def make(mask):
            z = X[mask]
            return np.where(np.isfinite(z), z, med)

        model = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=max(48, len(x) // 175),
            max_features=0.60,
            max_depth=8,
            n_jobs=1,
            random_state=SEED + index,
        )
        model.fit(make(training), y[training])
        base = model.predict(make(calibration))
        centre = np.median(base, axis=0)
        scale = np.maximum(0.02, np.std(base, axis=0))
        params = dict(forest=pack(model), median=med, centre=centre, scale=scale)
        path = HOME / (str(a)[:10] + ".npz")
        np.savez_compressed(path, **params)
        pred = np.full(
            ((end - start) // FREQ, 2, len(HORIZONS) * 2), np.nan, dtype="f4"
        )
        if end > start:
            vals = ((model.predict(make(testing)) - centre) / scale).clip(-4, 4)
            probe = predict(X[testing][::16], params)
            np.testing.assert_allclose(probe, vals[::16], atol=1.0e-9)
            pred[testing[start // FREQ : end // FREQ]] = vals
        last = int(i[np.where(training)[0].max()]) + max(HORIZONS) * 1440 + 1
        assert last + PURGE < start
        meta = dict(
            start=str(a),
            end=str(b),
            n_training=len(x),
            latest_label=str(START + last * TICK),
            n_predictions=int(testing.sum()),
            sha256=sha(path),
        )
        print(str(a), len(x), flush=True)
        return meta, pred

    with ThreadPoolExecutor(3) as pool:
        meta, forecasts = zip(*pool.map(fold, range(len(edges))))
    pad = np.full(
        (int((edges[0] - START) // TICK) // FREQ, 2, len(HORIZONS) * 2),
        np.nan,
        dtype="f4",
    )
    data = np.concatenate([pad, *forecasts])
    assert data.shape[:2] == valid.shape
    path = HOME / "scores.npy"
    np.save(path, data)
    entry = dict(
        version=VERSION,
        features=info["names"],
        source=info["panel_sha256"],
        horizons=HORIZONS,
        purge_minutes=PURGE,
        seed=SEED,
        sha256=sha(path),
        models=meta,
    )
    (HOME / "training.json").write_text(json.dumps(entry, indent=2) + "\n")
    return data


def scores():
    path = HOME / "scores.npy"
    if not path.exists() or not (HOME / "training.json").exists():
        return train()
    meta = json.loads((HOME / "training.json").read_text())
    if meta["version"] != VERSION or meta["source"] != sha(SOURCE / "panel.npz"):
        raise ValueError("Inputs or training version changed. Retrain before testing.")
    assert sha(path) == meta["sha256"]
    return np.load(path)


def smooth(x, h):
    v = np.where(np.isfinite(x), x, 0.0)
    s = np.vstack([np.zeros((1, 2)), np.cumsum(v, axis=0, dtype=float)])
    a = np.zeros_like(v, dtype=float)
    a[h - 1 :] = (s[h:] - s[:-h]) / h
    return a


def change(x, h):
    out = np.zeros_like(x)
    out[h:] = x[h:] - x[:-h]
    return out


def make(t):
    estimates = scores()
    assert np.array_equal(t.time, np.arange(START, END, FREQ * TICK))
    assert t.close.shape == estimates.shape[:2]
    r = estimates[:, :, :4]
    floor = estimates[:, :, 4:]
    alpha = {
        "weekly": r[:, :, 2],
        "medium": r[:, :, 1:3].mean(2),
        "long": r[:, :, 2:].mean(2),
        "path": 0.7 * r[:, :, 1:3].mean(2) + 0.3 * floor[:, :, 1:3].mean(2),
        "balance": 0.75 * r.mean(2) + 0.25 * floor.mean(2),
        "downside": floor[:, :, 2:].mean(2),
    }
    p = np.log(np.where(t.close > 0, t.close, np.nan))
    rv = np.sqrt(smooth(change(p, 1) ** 2, 6 * 14)).clip(0.002, 0.06)

    def strength(h):
        return np.clip(change(p, h) / (rv * np.sqrt(h)), -3, 3)

    support = np.nan_to_num((strength(6 * 5) + strength(6 * 20) + strength(6 * 50)) / 3)
    lead = np.nan_to_num(strength(6 * 10))
    healthy = t.valid & np.isfinite(estimates[:, :, 0])
    return alpha, support, lead, healthy


def position(a, enter, leave, healthy, lead, split):
    # A causal latch refuses to trade in a missing bar, holding the last target.
    k = np.arange(1, len(a) + 1)[:, None]
    entry = np.maximum.accumulate(k * ((a > enter) & healthy), axis=0)
    stop = np.maximum.accumulate(k * ((a < leave) & healthy), axis=0)
    live = entry > stop
    both = live.all(1)
    weights = live.astype(float)
    if split == "leader":
        selector = np.maximum.accumulate(
            k * ((np.abs(lead[:, 1] - lead[:, 0]) > 0.45) & both)[:, None], axis=0
        )[:, 0]
        choose = (
            lead[np.maximum(selector - 1, 0), 1] > lead[np.maximum(selector - 1, 0), 0]
        )
        weights[both, 1] = np.where(selector[both] > 0, choose[both], True)
    else:
        weights[both, 1] = split
    weights[both, 0] = 1.0 - weights[both, 1]
    return weights


def preliminary(t):
    alpha, support, lead, healthy = make(t)
    for family, window in product(alpha, [1, 3, 6, 12]):
        a = smooth(alpha[family], window)
        for trend in [0, 0.4, 0.9, 1.6]:
            combined = a + trend * support
            for enter, leave in [
                (0.4, -0.45),
                (0.75, -0.1),
                (0.75, -0.7),
                (1.0, -0.35),
                (1.4, -0.35),
                (1.4, 0.1),
            ]:
                for split in [1.0, 0.5, "leader"]:
                    w = position(combined, enter, leave, healthy, lead, split)
                    cfg = dict(
                        forecast=family,
                        smooth=window,
                        trend=trend,
                        enter=enter,
                        exit=leave,
                        split=split,
                    )
                    yield cfg, w


def regime(t):
    alpha, support, lead, healthy = make(t)
    p = np.log(np.where(t.close > 0, t.close, np.nan))
    index = p.mean(axis=1, keepdims=True).repeat(2, axis=1)
    risk = np.sqrt(smooth(change(p, 1) ** 2, 30) * 6)
    # The indicator is evaluated each day at 00:00 UTC and holds between updates.
    update = np.arange(len(p)) // 6 * 6
    gates = {}
    for look in [30, 60, 90, 120, 180]:
        v = (index - smooth(index, look * 6))[update]
        gates[look] = v
    for family, window, trend, enter, leave in [
        ("downside", 1, 1.6, 0.4, -0.45),
        ("downside", 3, 1.6, 0.4, -0.45),
        ("downside", 1, 0.9, 0.4, -0.45),
        ("medium", 3, 0.9, 1.4, 0.1),
        ("path", 1, 0.9, 1.4, -0.35),
        ("balance", 12, 1.6, 0.75, -0.7),
        ("weekly", 3, 0.9, 1.4, 0.1),
        ("downside", 3, 1.6, 0.75, -0.7),
    ]:
        a = smooth(alpha[family], window) + trend * support
        for split in [1.0, "leader"]:
            w = position(a, enter, leave, healthy, lead, split)
            for length, gate in gates.items():
                for offset in [0.0, 0.07, 0.15]:
                    strong = gate > offset
                    for base in [0.0, 0.25, 0.5]:
                        for limit in ["full", "moderate", "vol"]:
                            if limit == "full":
                                cap = 1.0
                            elif limit == "moderate":
                                cap = 0.8
                            else:
                                cap = np.where(
                                    risk[update] > 0.055,
                                    0.55,
                                    np.where(risk[update] > 0.035, 0.8, 1.0),
                                )
                            size = w * np.where(strong, cap, base)
                            cfg = dict(
                                forecast=family,
                                smooth=window,
                                trend=trend,
                                enter=enter,
                                exit=leave,
                                split=split,
                                market_days=length,
                                threshold=offset,
                                weak=base,
                                cap=limit,
                            )
                            yield cfg, size


def candidates(t):
    yield from preliminary(t)
    yield from regime(t)


def blocks(x, n):
    """Causal trailing highs. Retain the timestamp of each decision."""
    shifts = np.pad(x, ((n - 1, 0), (0, 0)), constant_values=-np.inf)
    return np.fmax.reduce(
        np.lib.stride_tricks.sliding_window_view(shifts, n, axis=0), axis=2
    )


def protection(t):
    """Additional hypotheses after development screening, prior to any later window replay."""
    alpha, support, lead, healthy = make(t)
    p = np.log(np.where(t.close > 0, t.close, np.nan))
    index = p.mean(axis=1, keepdims=True).repeat(2, axis=1)
    update = np.arange(len(p)) // 6 * 6
    trend = (index - smooth(index, 30 * 6))[update]
    strength = (index - smooth(index, 120 * 6))[update]
    risk = np.sqrt(smooth(change(p, 1) ** 2, 6 * 3) * 6)
    a = smooth(alpha["downside"], 3) + 1.6 * support
    b = alpha["path"] + 0.9 * support
    f = position(a, 0.4, -0.45, healthy, lead, 1.0)
    g = position(a, 0.75, -0.7, healthy, lead, "leader")
    z = position(b, 1.4, -0.35, healthy, lead, "leader")
    market = trend > 0
    bull = strength > 0.05
    multipliers = [
        ("defensive", g * market),
        ("expansion", f * np.where(market, 1.0, 0.25)),
        ("recovery", z * np.where(bull, 1.0, 0.40)),
        ("combined", 0.5 * (g * market + z * np.where(bull, 1.0, 0.4))),
        ("asymmetric", np.where(bull, f, g * market)),
        ("persistent", np.where(market, g, np.where(bull, z * 0.50, 0.0))),
        ("hybrid", np.where(bull, 0.5 * (f + g), z * 0.5)),
        ("switch", np.where(bull, g, z * 0.5)),
    ]

    def latch(bad, good):
        k = np.arange(1, len(bad) + 1)[:, None]
        return np.maximum.accumulate(k * bad, axis=0) > np.maximum.accumulate(
            k * good, axis=0
        )

    def safeguards():
        for days in [2, 7, 14, 30]:
            gap = p - blocks(p, days * 6)
            for threshold in [0.055, 0.085, 0.12, 0.16]:
                for ratio in [0.25, 0.65]:
                    yield (
                        dict(protect="draw", days=days, trigger=threshold, reset=ratio),
                        latch(gap < -threshold, gap > -threshold * ratio),
                    )
        for daily in [0.035, 0.05, 0.065, 0.08]:
            for ratio in [0.5, 0.85]:
                yield (
                    dict(protect="vol", trigger=daily, reset=ratio),
                    latch(risk > daily, risk < daily * ratio),
                )
        for h in [6, 12, 24]:
            loss = change(p, h)
            for barrier in [0.04, 0.07, 0.10, 0.13]:
                yield (
                    dict(protect="shock", bars=h, trigger=barrier),
                    latch(loss < -barrier, loss > 0.015),
                )

    for spec, reduce in safeguards():
        for name, w in multipliers:
            for remaining, normal in [
                (0.0, 1.0),
                (0.25, 1.0),
                (0.5, 1.0),
                (0.25, 0.90),
            ]:
                model = dict(rule=name, **spec, remaining=remaining, normal=normal)
                yield model, w * np.where(reduce, remaining, normal)
    # Hypothetical prior bar returns under each unprotected rule. These are indicators
    # only. The simulator independently executes each rule and debits all turnover.
    for name, w in multipliers:
        proxy = np.sum(w[:-1] * np.nan_to_num(change(p, 1)[1:]), axis=1)
        eq = np.r_[0.0, np.cumsum(proxy)][:, None]
        for days in [7, 21, 60, 120]:
            dd = eq - blocks(eq, days * 6)
            for threshold in [0.06, 0.10, 0.14, 0.18]:
                for ratio in [0.30, 0.70]:
                    reduce = latch(dd < -threshold, dd > -threshold * ratio)
                    for remaining in [0.0, 0.25, 0.5]:
                        spec = dict(
                            rule=name,
                            protect="proxy",
                            days=days,
                            trigger=threshold,
                            reset=ratio,
                            remaining=remaining,
                        )
                        yield spec, w * np.where(reduce, remaining, 1.0)

    # Long-horizon relative strength tilt. Reweight only once a day. The cap
    # remains unchanged, and partial rotation is shared across lagging assets.
    draw = p - blocks(p, 30 * 6)
    for length in [30, 60, 90, 120, 180]:
        metric = change(p, length * 6)[update]
        for bias in [0.0, 0.10]:
            stronger = metric[:, 1] > metric[:, 0] + bias
            preference = np.column_stack([~stronger, stronger])
            for share in [0.35, 0.7, 1.0]:
                for style in ["defensive", "combined", "asymmetric"]:
                    base = dict(multipliers)[style]
                    wt = (1.0 - share) * base + share * preference * base.sum(
                        axis=1, keepdims=True
                    )
                    for trigger, remaining in [
                        (0.0, 1.0),
                        (0.085, 0.5),
                        (0.085, 0.25),
                        (0.12, 0.5),
                        (0.12, 0.25),
                        (0.16, 0.25),
                    ]:
                        adj = np.where(
                            latch(draw < -trigger, draw > -trigger * 0.45),
                            remaining,
                            1.0,
                        )
                        yield (
                            dict(
                                protect="relative",
                                rule=style,
                                days=length,
                                tilt=share,
                                offset=bias,
                                trigger=trigger,
                                remaining=remaining,
                            ),
                            wt * adj,
                        )


def verify():
    """Check target construction, temporal separation, and numeric forest exports."""
    import arena

    meta = json.loads((HOME / "training.json").read_text())
    panel = np.load(SOURCE / "panel.npz")
    x = panel["X"]
    values = scores()
    assert len(meta["models"]) == 33
    assert np.isnan(values[: arena.index("2019-01-01")]).all()
    total = 0
    for row in meta["models"]:
        a, b = arena.index(row["start"]), arena.index(row["end"])
        assert np.datetime64(row["latest_label"]) + PURGE * TICK < np.datetime64(
            row["start"]
        )
        path = HOME / (row["start"][:10] + ".npz")
        assert sha(path) == row["sha256"]
        with np.load(path, allow_pickle=False) as packed:
            model = dict(packed)
        valid = panel["valid"][a:b]
        np.testing.assert_array_equal(valid, np.isfinite(values[a:b]).all(axis=2))
        if b > a:
            observed = predict(x[a:b][valid], model).astype("f4")
            np.testing.assert_array_equal(observed, values[a:b][valid])
            total += len(observed)
        else:
            assert np.isfinite(
                predict(x[a - 5 : a].reshape(-1, x.shape[-1]), model)
            ).all()
    # Construct a synthetic decline. Only the one-day horizon should be eligible.
    p = np.full((1500, 4), 100.0)
    p[241, 0] = 98.0
    p[1441, 0] = 101.0
    target = targets(np.array([0]), np.array([0.01]), p)
    cost = np.log(0.9998 * 0.999 / (1.0002 * 1.001))
    np.testing.assert_allclose(
        target[0, [0, 4]], (np.log([1.01, 0.98]) + cost) / (0.01 * np.sqrt(24))
    )
    assert np.isnan(target[0, [1, 2, 3, 5, 6, 7]]).all()
    p[45, 0] = np.nan
    assert np.isnan(targets(np.array([0]), np.array([0.01]), p)).all()
    # Change all underlying prices after a cut and compare earlier targets.
    t0 = arena.Tape()
    t1 = arena.Tape()
    cut = arena.index("2023-11-01")
    t1.close[cut:] *= np.array([2.0, 0.3])
    saved = {}
    for name, generate in [("learning", candidates), ("protection", protection)]:
        leader = json.loads((arena.OUT / name / "selection.json").read_text())[
            "primary"
        ]
        frozen = np.load(arena.OUT / name / "weights.npz")[leader["id"]]
        selected = json.loads(leader["spec"])
        w = next(weights for spec, weights in generate(t1) if spec == selected)
        np.testing.assert_allclose(w[:cut], frozen[:cut], rtol=0, atol=1.0e-14)
        w0 = next(weights for spec, weights in generate(t0) if spec == selected)
        np.testing.assert_allclose(w0, frozen, rtol=0, atol=1.0e-14)
        saved[name] = leader["id"]
    print(
        "Verified",
        total,
        "out-of-sample forecast vectors, 33 models, delayed labels, masks and untouched target prefixes",
        saved,
        flush=True,
    )


if __name__ == "__main__":
    import sys
    from arena import screen

    if "--verify" in sys.argv:
        verify()
    elif "--protection" in sys.argv:
        screen("protection", protection)
    else:
        screen("learning", candidates)
