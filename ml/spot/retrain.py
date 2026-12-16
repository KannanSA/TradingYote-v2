"""Noise sensitivity for the selected 72/168-hour forest. Vary the seed only."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from context import P, DEV, END, F, OUT, stamp, save, digest
from learn import CUTS, panel, masks, standard


def repeat(a, b):
    data = panel()
    train, test = masks(a, b, data)
    x = data["X"][train]
    y = data["y"][train]
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0).clip(1e-4)
    z = standard(x, mu, sd)
    test_x = standard(data["X"][test], mu, sd)
    cal = (
        data["valid"]
        & (data["i"][:, None] >= a - 180 * 1440)
        & (data["i"][:, None] < a)
    )
    cx = standard(data["X"][cal], mu, sd)
    sl = slice(a // (60 * F), b // (60 * F))
    results = []
    for offset in range(1, 9):
        trees = ExtraTreesRegressor(
            n_estimators=72,
            min_samples_leaf=max(60, len(z) // 125),
            max_features=0.55,
            max_depth=7,
            n_jobs=1,
            random_state=P["seed"] + a + offset * 100003,
        ).fit(z, y)
        past = trees.predict(cx)
        scores = (
            (trees.predict(test_x) - np.median(past, 0)) / np.std(past, 0).clip(0.015)
        ).clip(-4, 4)
        block = np.full(((b - a) // (60 * F), 2), np.nan, dtype="f4")
        block[test[sl]] = scores[:, 2:].mean(axis=1)
        results.append(block)
    print(stamp(a), flush=True)
    return np.stack(results)


if __name__ == "__main__":
    panel()
    with ThreadPoolExecutor(9) as pool:
        results = list(pool.map(lambda f: repeat(*f), zip(CUTS, CUTS[1:])))
    score = np.concatenate(results, axis=1)
    assert score.shape == (8, (END - DEV) // (60 * F), 2)
    np.save(OUT / "retrained", score)
    save(
        "retrain.json",
        dict(
            fits=8 * len(results),
            seed_offsets=[i * 100003 for i in range(1, 9)],
            sha256=digest(OUT / "retrained.npy"),
        ),
    )
