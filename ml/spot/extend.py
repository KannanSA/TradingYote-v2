"""Freeze the candidate and reconstruct its earlier forecasts with strict temporal cutoffs."""

from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor
import json
import numpy as np
from context import DEV, END, OUT, HERE, P, F, CASH, stamp, save, digest, read, minute
from learn import panel, masks, standard, LABEL
from frozen import scores
from broker import tapes, replay
from consensus import signal, params, common_scores
from diagnostics import audit
from rules import Inputs
from finalists import trade_rows
from screen import stats
from search import periods, save_csv

LOCK = json.loads((HERE / "frozen.json").read_text())
START = minute(LOCK["backward_test"])


def train(a, b, archive=False):
    data = panel()
    mask, test = masks(a, b, data)
    x = data["X"][mask]
    y = data["y"][mask]
    assert len(y) >= 1000
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0).clip(1e-4)
    z = standard(x, mu, sd)
    cal = (
        data["valid"]
        & (data["i"][:, None] >= a - 180 * 1440)
        & (data["i"][:, None] < a)
    )
    cx = standard(data["X"][cal], mu, sd)
    samples = data["X"][test] if a < END else data["X"][cal][-100:]
    tx = standard(samples, mu, sd)

    def fit(i):
        model = ExtraTreesRegressor(
            n_estimators=72,
            min_samples_leaf=max(60, len(z) // 125),
            max_features=0.55,
            max_depth=7,
            n_jobs=1,
            random_state=P["seed"] + a + i * 100003,
        ).fit(z, y)
        past = model.predict(cx)[:, 2:]
        center = np.median(past, axis=0)
        scale = past.std(axis=0).clip(0.015)
        pred = ((model.predict(tx)[:, 2:] - center) / scale).clip(-4, 4).mean(axis=1)
        if archive:
            size = max(tree.tree_.node_count for tree in model.estimators_)
            arr = np.zeros((len(model.estimators_), size, 6))
            for j, tree in enumerate(model.estimators_):
                g = tree.tree_
                arr[j, : g.node_count] = np.column_stack(
                    [
                        g.children_left,
                        g.children_right,
                        g.feature,
                        g.threshold,
                        g.value[:, 2:, 0],
                    ]
                )
            return pred, {f"f{i}": arr, f"center{i}": center, f"scale{i}": scale}
        return pred, {}

    if archive:
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(fit, range(9)))
    else:
        results = [fit(i) for i in range(9)]
    values = np.stack([r[0] for r in results], axis=1)
    last = int(data["i"][np.where(mask)[0].max()] + LABEL)
    meta = dict(
        begin=stamp(a), end=stamp(b), examples=len(z), last_label=stamp(last), trees=648
    )
    if archive:
        model = dict(mu=mu, sd=sd)
        for _, item in results:
            model.update(item)
        path = OUT / "spot-forest.npz"
        np.savez_compressed(path, **model)
        with np.load(path) as f:
            actual = scores(samples, dict(f))
        np.testing.assert_allclose(values, actual, atol=1e-9)
        meta.update(
            sha256=digest(path),
            freeze_sha256=digest(HERE / "frozen.json"),
            checked=int(values.size),
        )
        save("spot-forest.json", meta)
        print("refit", meta, flush=True)
        return
    block = np.full(((b - a) // (F * 60), 2), np.nan)
    block[test[a // (F * 60) : b // (F * 60)]] = np.median(values, axis=1)
    return block, meta


def main():
    c = LOCK["contract"]
    assert any(
        r["config"] == c and r["id"] == LOCK["strategy_id"]
        for r in read("consensus.json")["results"]
    )
    assert masks(minute("2018-04-01"), START, panel())[0].sum() < 1000
    dates = (
        [minute("2018-07-01"), minute("2018-10-01")]
        + [minute(f"2019-{m:02}-01") for m in [1, 4, 7, 10]]
        + [DEV]
    )
    with ThreadPoolExecutor(6) as pool:
        data = list(pool.map(lambda pair: train(*pair), zip(dates, dates[1:])))
    earlier = np.concatenate([r[0] for r in data])
    np.save(OUT / "earlier", earlier)
    output = dict(training=[r[1] for r in data])
    later = common_scores(Inputs(DEV, END))
    for name, end, v in [
        ("earlier", DEV, earlier),
        ("extended", END, np.concatenate([earlier, later])),
    ]:
        s = signal(v, c)
        px = tapes(START, end)
        d, t = replay(px, s, params(c), detail=True)
        hi, _ = replay(px, s, params(c), stress=True, delay=5)
        audit(t, px, START, d)
        summary = stats(d, START)
        summary["stress"] = hi[-1, 0] / CASH - 1
        output[name] = summary
        dates = periods(START, len(d))[0]
        save_csv(OUT / f"ledgers/{name}-trades.csv", list(trade_rows(t, START)))
        save_csv(
            OUT / f"ledgers/{name}-daily.csv",
            [
                dict(day=str(day), balance=b, high_cost=h)
                for day, b, h in zip(dates, d[:, 0], hi[:, 0])
            ],
        )
        print(
            name,
            {
                k: v
                for k, v in summary.items()
                if k.isnumeric()
                or k in ["equity", "trades", "dd", "net", "cagr", "stress", "halted"]
            },
            flush=True,
        )
    save("extension.json", output)
    train(END, END, True)


if __name__ == "__main__":
    main()
