"""Quarterly forecasts. Each file contains only arrays and can be loaded without pickle."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import argparse, sys
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from context import HERE, OUT, P, HOLD, END, F, minute, save, stamp, digest, read

KINDS = ["ridge", "forest", "neural", "ensemble"]
CUTS = [
    minute(f"{year}-{month:02}-01")
    for year in range(2020, 2027)
    for month in (1, 4, 7, 10)
] + [END]
PAY = "--payoff" in sys.argv
PREFIX = "payoff-" if PAY else ""
LABEL = (336 if PAY else max(P["horizons"])) * 60 + 1


def standard(x, mu, sd):
    return np.nan_to_num((x - mu) / sd).clip(-5, 5)


def multiply(a, b):
    # Explicit accumulation avoids vendor BLAS differences in small matrices.
    return np.einsum("ij,jk->ik", a, b, optimize=False)


def predict(x, m):
    x = standard(x, m["mu"], m["sd"])
    lin = multiply(x, m["beta"]) + m["offset"]
    trees = m["tree"]
    rows = np.arange(len(x))
    forest = np.zeros_like(lin)
    for tree in trees:
        nodes = np.zeros(len(rows), dtype=int)
        for _ in range(int(m["depth"])):
            a = tree[nodes]
            nodes = np.where(
                a[:, 0] < 0,
                nodes,
                np.where(x[rows, a[:, 2].astype(int)] <= a[:, 3], a[:, 0], a[:, 1]),
            ).astype(int)
        forest += tree[nodes, 4:]
    forest /= len(trees)
    neural = np.zeros_like(lin)
    for j in range(3):
        z = np.tanh(multiply(x, m[f"w{j}"]) + m[f"b{j}"])
        neural += multiply(z, m[f"u{j}"]) + m[f"c{j}"]
    results = np.stack([lin, forest, neural / 3], axis=1)
    assert np.isfinite(results).all()
    return results


@lru_cache(None)
def panel():
    data = dict(np.load(OUT / "panel.npz"))
    if PAY:
        data["y"] = np.load(OUT / "payoffs.npy").clip(-3, 4)
    return data


def masks(a, b, data):
    t = data["i"]
    # The last *exit*, including execution delay, must precede the embargo.
    train = (
        (t[:, None] + LABEL < a - P["embargo_hours"] * 60)
        & data["valid"]
        & np.isfinite(data["y"]).all(2)
    )
    test = (t[:, None] >= a) & (t[:, None] < b) & data["valid"]
    return train, test


def fit(a, b):
    data = panel()
    train, test = masks(a, b, data)
    seed = P["seed"] + a
    x = data["X"][train]
    y = data["y"][train]
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0).clip(1e-4)
    z = standard(x, mu, sd)
    assert np.isfinite(z).all()
    step = len(z)
    m = dict(mu=mu, sd=sd)
    m["offset"] = y.mean(0)
    m["beta"] = np.linalg.solve(
        multiply(z.T, z) + np.eye(z.shape[1]) * step * 0.25,
        multiply(z.T, y - m["offset"]),
    )
    trees = ExtraTreesRegressor(
        n_estimators=72,
        min_samples_leaf=max(60, step // 125),
        max_features=0.55,
        max_depth=7,
        n_jobs=1,
        random_state=seed,
    ).fit(z, y)
    m["depth"] = 7
    size = max(t.tree_.node_count for t in trees.estimators_)
    m["tree"] = np.zeros((len(trees.estimators_), size, 8))
    for j, t in enumerate(trees.estimators_):
        g = t.tree_
        m["tree"][j, : g.node_count] = np.column_stack(
            [
                g.children_left,
                g.children_right,
                g.feature,
                g.threshold,
                g.value[:, :, 0],
            ]
        )
    # A multi-target neural ensemble with independent initialization and local random streams.
    tx = torch.tensor(z, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    check = []
    for j in range(3):
        rng = torch.Generator().manual_seed(seed + j + 1)
        w = nn.Parameter(torch.randn(z.shape[1], 32, generator=rng) * 0.065)
        bias = nn.Parameter(torch.zeros(32))
        u = nn.Parameter(torch.randn(32, 4, generator=rng) * 0.05)
        c = nn.Parameter(torch.zeros(4))
        opt = torch.optim.AdamW([w, bias, u, c], lr=0.003, weight_decay=0.05)
        for _ in range(6):
            for k in torch.randperm(step, generator=rng).split(768):
                x1 = tx[k] * (torch.rand(tx[k].shape, generator=rng) > 0.12) / 0.88
                p = torch.tanh(x1 @ w + bias) @ u + c
                loss = nn.functional.smooth_l1_loss(p, ty[k], beta=0.7)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        for key, v in zip(["w", "b", "u", "c"], [w, bias, u, c]):
            m[key + str(j)] = v.detach().numpy()
        check.append((torch.tanh(tx[:100] @ w + bias) @ u + c).detach().numpy())
    pred = predict(x[:100], m)
    np.testing.assert_allclose(pred[:, 1], trees.predict(z[:100]), atol=1e-6)
    np.testing.assert_allclose(pred[:, 2], np.mean(check, 0), atol=1e-6)
    # Calibration uses only earlier observations. The score is a standardized forecast, not a probability.
    cal = (
        data["valid"]
        & (data["i"][:, None] >= a - 180 * 1440)
        & (data["i"][:, None] < a)
    )
    past = predict(data["X"][cal], m)
    m["center"] = np.median(past, axis=0)
    m["scale"] = np.std(past, axis=0).clip(0.015)
    name = stamp(a)[:10] if a < END else "refit"
    folder = OUT / (PREFIX + "models")
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".npz")
    np.savez_compressed(path, **m)
    latest = int(data["i"][np.where(train)[0].max()] + LABEL)
    meta = dict(
        fold=name,
        start=stamp(a),
        until=stamp(b),
        last_label=stamp(latest),
        examples=int(train.sum()),
        predictions=int(test.sum()),
        sha256=digest(path),
    )
    if a < END:
        score = forecast(data["X"][test], m)
        block = np.full(((b - a) // (60 * F), 2, 4, 4), np.nan, dtype="f4")
        block[test[a // (60 * F) : b // (60 * F)]] = score
        np.save(folder / (name + ".npy"), block)
        meta["predictions_sha256"] = digest(folder / (name + ".npy"))
    print(name, step, int(test.sum()), flush=True)
    return meta


def forecast(x, m):
    values = ((predict(x, m) - m["center"]) / m["scale"]).clip(-4, 4)
    return np.concatenate([values, values.mean(1, keepdims=True)], axis=1)


def run(stage):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    panel()
    if stage == "refit":
        save(PREFIX + "refit.json", fit(END, END))
        return
    if stage == "late":
        assert read("lock.json")["plan_sha256"] == digest(HERE / "plan.json")
    folds = [(a, b) for a, b in zip(CUTS, CUTS[1:]) if (a < HOLD) == (stage == "early")]
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda p: fit(*p), folds))
    save(PREFIX + "training-" + stage + ".json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["early", "late", "refit"])
    parser.add_argument("--payoff", action="store_true")
    run(parser.parse_args().stage)
