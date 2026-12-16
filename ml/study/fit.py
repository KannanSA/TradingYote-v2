"""Expanding train, purged validation, frozen next-period forecasts. No live model writes."""

import argparse
import copy
import math
import time
import numpy as np
import onnx
import torch
from torch import nn
from common import ASSETS, CFG, WORK, END, minute, load, write
from train import Recurrent
from challengers import Hybrid, Agreement, save

SETUPS = {
    "minute": ("minute", 5, 15),
    "hour": ("hour", 1440, 60),
    "swing": ("hour", 4320, 60),
}


def samples(dataset, horizon, end):
    result = []
    for asset in ASSETS:
        dataset_file = np.load(WORK / f"{asset}.{dataset}.npz")
        i = dataset_file["i"]
        x = dataset_file["x"][i < end]
        i = i[i < end]
        op = load(asset + ".price")[:end, 0]
        y = np.full(len(i), np.nan, dtype="f4")
        # A decision at i has only seen i-1. Its hypothetical delayed entry is i+1.
        # Discard labels whose path is incomplete or ends outside the training interval.
        bad = np.r_[0, np.cumsum(~np.isfinite(op), dtype=np.int32)]
        k = np.flatnonzero(i + horizon + 1 < end)
        j = i[k]
        k = k[(bad[j + horizon + 2] == bad[j])]
        j = i[k]
        y[k] = (op[j + horizon + 1] > op[j + 1]).astype("f4")
        result.append((i, x, y))
    return result


def split(data, horizon, cutoff):
    valstart = cutoff - 120 * 1440
    parts = []
    for val in [False, True]:
        chunks = []
        for i, x, y in data:
            room = i + horizon + 1 < (cutoff if val else valstart)
            keep = np.isfinite(y) & room & ((i >= valstart) if val else (i < valstart))
            chunks.append((x[keep], y[keep]))
        a, b = [torch.from_numpy(np.concatenate(p)) for p in zip(*chunks)]
        parts.append((a, b[:, None]))
    return parts


def fit_one(net, train, val, seed):
    torch.manual_seed(seed)
    x, y = train
    vx, vy = val
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    loss = nn.BCELoss()
    best, epoch = float("inf"), 0
    for n in range(1, 9):
        net.train()
        for ix in torch.randperm(len(x))[:98304].split(1024):
            opt.zero_grad(set_to_none=True)
            err = loss(net(x[ix]), y[ix])
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            score = loss(net(vx), vy).item()
        if score < best - 1e-5:
            best, epoch = score, n
            params = copy.deepcopy(net.state_dict())
        elif n >= epoch + 2:
            break
    net.load_state_dict(params)
    return net.eval(), {"bce": best, "epoch": epoch}


@torch.no_grad()
def export(model, x, filename, kind, setup, year):
    save(model, x, filename)
    graph = onnx.load(filename)
    props = {
        "dataset": "Binance spot BTCUSDT and ETHUSDT",
        "setup": setup,
        "first_prediction_year": str(year),
        "purpose": "offline research only",
    }
    if kind == "alpha":
        props["yote.rnn.v1"] = " ".join(
            format(float(v), ".9g")
            for v in torch.cat([p.flatten() for p in model.parameters()])
        )
    onnx.helper.set_model_props(graph, props)
    onnx.checker.check_model(graph)
    onnx.save(graph, filename)


def run(setup, year):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.time()
    seed = CFG["seed"] + year
    torch.manual_seed(seed)
    name, horizon, freq = SETUPS[setup]
    begin = minute(str(year) + "-01-01")
    end = END if year == 2025 else minute(str(year + 1) + "-01-01")
    cutoff = begin - 1440
    data = samples(name, horizon, cutoff)
    train, val = split(data, horizon, cutoff)
    a, ae = fit_one(Recurrent(), train, val, seed)
    b, be = fit_one(Hybrid(), train, val, seed + 10)
    weight = 1 / (1 + math.exp(50 * (ae["bce"] - be["bce"])))
    ensemble = Agreement(a, b, weight).eval()
    folder = WORK / f"{setup}-{year}"
    folder.mkdir(exist_ok=True)
    scores = np.full((end // freq - begin // freq, 2, 3), np.nan, dtype="f4")
    meta = dict(
        year=year,
        setup=setup,
        train=len(train[0]),
        validation=len(val[0]),
        decision_minutes=freq,
        lookahead_minutes=horizon,
        cutoff=cutoff,
        alpha=ae,
        hybrid=be,
        weight=weight,
    )
    with torch.no_grad():
        for k, model in [("alpha", a), ("hybrid", b), ("agreement", ensemble)]:
            export(model, val[0], folder / f"{k}.onnx", k, setup, year)
        for asset_id, asset in enumerate(ASSETS):
            f = np.load(WORK / f"{asset}.{name}.npz")
            ii = f["i"]
            idx = (ii >= begin) & (ii < end)
            eligible = (ii[idx] - begin) // freq
            features = torch.from_numpy(f["x"][idx])
            for col, model in enumerate((a, b, ensemble)):
                scores[eligible, asset_id, col] = torch.cat(
                    [model(x) for x in features.split(4096)]
                )[:, 0].numpy()
        grid = torch.linspace(0.01, 0.99, 99)
        thresholds = []
        for model in (a, b, ensemble):
            thresholds.append(torch.quantile(model(val[0])[:, 0], grid).tolist())
    meta["quantiles"] = thresholds
    meta["predictions"] = int(np.isfinite(scores[:, :, 0]).sum())
    np.save(folder / "scores", scores)
    write(f"{setup}-{year}/fit.json", meta)
    print(
        setup,
        year,
        len(train[0]),
        len(val[0]),
        meta["predictions"],
        round(time.time() - start, 1),
        "sec",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("setup", choices=list(SETUPS))
    p.add_argument("year", type=int, choices=range(2020, 2026))
    args = p.parse_args()
    run(args.setup, args.year)
