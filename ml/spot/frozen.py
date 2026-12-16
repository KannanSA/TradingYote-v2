"""Portable features-to-score implementation for the frozen research model. No exchange access."""

import numpy as np


def scores(x, model):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(model["mu"]):
        raise ValueError("Expected rows in the order given in features.json")
    z = np.nan_to_num((x - model["mu"]) / model["sd"]).clip(-5, 5).astype(np.float32)
    outputs = []
    rows = np.arange(len(z))
    for i in range(9):
        forest = model[f"f{i}"]
        pred = np.zeros((len(z), 2))
        for tree in forest:
            nodes = np.zeros(len(z), dtype=np.int32)
            for _ in range(7):
                a = tree[nodes]
                left = z[rows, a[:, 2].astype(int)] <= a[:, 3]
                nodes = np.where(
                    a[:, 0] < 0, nodes, np.where(left, a[:, 0], a[:, 1])
                ).astype(np.int32)
            pred += tree[nodes, 4:]
        raw = (pred / len(forest) - model[f"center{i}"]) / model[f"scale{i}"]
        outputs.append(raw.clip(-4, 4).mean(1))
    return np.stack(outputs, axis=1)


def predict(x, model):
    return np.median(scores(x, model), axis=1)
