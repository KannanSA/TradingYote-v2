"""Separate post-evaluation model weights. Never use them to score old trades."""

import sys
import hashlib
import json
import numpy as np
import torch
from torch import nn
from common import ASSETS, CFG, WORK, END, HOLD, write
from fit import samples, SETUPS, export, Recurrent, Hybrid, Agreement


def refit(model, epochs, x, y, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    model.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(1024):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


def main(setup):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = CFG["seed"] + 2027
    torch.manual_seed(seed)
    name, horizon, freq = SETUPS[setup]
    inputs = samples(name, horizon, END)
    fold = WORK / f"{setup}-2025"
    meta = json.loads((fold / "fit.json").read_text())
    scores = np.load(fold / "scores.npy")
    metrics = []
    training = []
    for col, (index, x, y) in enumerate(inputs):
        usable = np.isfinite(y)
        training.append((x[usable], y[usable]))
        test = (index >= HOLD) & usable
        pred = scores[(index[test] - HOLD) // freq, col]
        label = y[test]
        assert np.isfinite(pred).all()
        for i, net in enumerate(["alpha", "hybrid", "agreement"]):
            prob = np.clip(pred[:, i].astype(float), 1e-7, 1 - 1e-7)
            metrics.append(
                dict(
                    asset=ASSETS[col],
                    net=net,
                    examples=len(label),
                    accuracy=float(((prob > 0.5) == label).mean()),
                    majority=float(max(label.mean(), 1 - label.mean())),
                    bce=float(
                        -(label * np.log(prob) + (1 - label) * np.log1p(-prob)).mean()
                    ),
                )
            )
    x, y = (torch.from_numpy(np.concatenate(v)) for v in zip(*training))
    y = y[:, None]
    a = refit(Recurrent(), meta["alpha"]["epoch"], x, y, seed)
    b = refit(Hybrid(), meta["hybrid"]["epoch"], x, y, seed + 10)
    models = dict(alpha=a, hybrid=b, agreement=Agreement(a, b, meta["weight"]).eval())
    target = WORK / "refit" / setup
    target.mkdir(parents=True, exist_ok=True)
    digests = {}
    probes = x[:: max(1, len(x) // 100)]
    for key, model in models.items():
        file = target / (key + ".onnx")
        export(model, probes, file, key, setup, 2027)
        digests[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    result = dict(
        inputs=name,
        decision_minutes=freq,
        label_minutes=horizon,
        through="2026-12-14",
        training_rows=len(x),
        by_symbol={a: len(t[1]) for a, t in zip(ASSETS, training)},
        sha256=digests,
        evaluation="Metrics below apply only to the pre-2025 weights. Post-test refit has no independent evaluation.",
        frozen_2025_scores=metrics,
    )
    write(f"refit/{setup}/metadata.json", result)
    print(setup, len(x), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
