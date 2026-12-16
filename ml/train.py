"""Train a four-event direction classifier on normalized L2 + signed trades."""

import argparse
import csv
import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


class Features:
    def __init__(self, symbol):
        self.size = 0.5 if symbol == "BTCUSDT" else 10.0
        self.history = deque(maxlen=20)
        self.previous = self.vol = self.flow = self.volume = self.bucket = self.net = (
            0.0
        )

    def update(self, book, flow):
        bid, bq, ask, aq = book[0]
        mid = (bid + ask) / 2
        micro = (bq * ask + aq * bid) / (bq + aq)
        ret = 1e4 * math.log(mid / self.previous) if self.previous else 0.0
        self.previous = mid
        self.vol = 0.94 * self.vol + 0.06 * ret * ret
        self.flow = 0.9 * self.flow + flow
        self.volume = 0.9 * self.volume + abs(flow)
        left = abs(flow)
        while left > 0:
            take = min(self.size - self.bucket, left)
            self.net += math.copysign(take, flow)
            self.bucket += take
            left -= take
            if self.bucket >= self.size - 1e-12:
                self.history.append(abs(self.net) / self.size)
                self.bucket = self.net = 0
        obi = []
        for levels in (1, 5, 10):
            b = sum(row[1] for row in book[:levels])
            a = sum(row[3] for row in book[:levels])
            obi.append((b - a) / (b + a))
        return mid, obi + [
            1e4 * (micro - mid) / mid,
            1e4 * (ask - bid) / mid,
            math.sqrt(self.vol),
            self.flow / (self.volume + 1e-12),
            sum(self.history) / max(len(self.history), 1),
        ]


def rows(path):
    states = {sym: Features(sym) for sym in ("BTCUSDT", "ETHUSDT")}
    previous = 0
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for ts, sym, _, _, qty, *levels in reader:
            if int(ts) < previous or len(levels) != 40:
                raise ValueError("Expected sorted ten-level CSV")
            previous = int(ts)
            book = np.asarray(levels, dtype=float).reshape(10, 4)
            if not (
                np.isfinite(book).all() and (book > 0).all() and abs(float(qty)) <= 1e6
            ):
                raise ValueError("Invalid volume or book")
            yield sym, *states[sym].update(book, float(qty))


class Recurrent(nn.Module):
    """Eight observations, shared weights, explicit recurrence for fixed ONNX shapes."""

    def __init__(self):
        super().__init__()
        self.observation = nn.Linear(8, 12)
        self.memory = nn.Linear(12, 12, bias=False)
        self.out = nn.Linear(12, 1)

    def forward(self, sequence):
        x = self.observation(sequence)
        state = torch.tanh(x[:, 0])
        for i in range(1, 8):
            state = torch.tanh(x[:, i] + self.memory(state))
        return torch.sigmoid(self.out(state))


def datasets(path):
    data = list(rows(path))
    sets = []
    # Purge the last four labels of each split to prevent validation leakage.
    for sample in (data[: int(len(data) * 0.8)], data[int(len(data) * 0.8) :]):
        pairs = []
        for sym in ("BTCUSDT", "ETHUSDT"):
            events = [(m, x) for s, m, x in sample if s == sym]
            for i in range(7, len(events) - 4):
                mid, future = events[i][0], events[i + 4][0]
                if future != mid:
                    pairs.append(
                        ([x for _, x in events[i - 7 : i + 1]], float(future > mid))
                    )
        if not pairs:
            raise ValueError("Need more ticks with price changes")
        x, y = zip(*pairs)
        sets.append(
            (torch.tensor(np.asarray(x), dtype=torch.float32), torch.tensor(y)[:, None])
        )
    return sets


def train(path, dest):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    (x, y), (test, labels) = datasets(path)
    model = Recurrent()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = nn.BCELoss()
    for _ in range(10):
        for batch in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss(model(x[batch]), y[batch]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        accuracy = ((model(test) > 0.5) == labels).float().mean().item()
        print(
            f"train={len(x)} validation={len(test)} direction_accuracy={accuracy:.4f}"
        )
        tmp = dest.with_suffix(".tmp")
        torch.onnx.export(
            model,
            x[:1],
            tmp,
            input_names=["features"],
            output_names=["prob"],
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(str(tmp))
        # Duplicate the small set of weights in a documented order. The engine
        # checks its fixed-shape kernel against ORT before accepting a reload.
        flat = torch.cat([w.detach().flatten() for w in model.parameters()])
        meta = graph.metadata_props.add()
        meta.key = "yote.rnn.v1"
        meta.value = " ".join(format(float(n), ".9g") for n in flat)
        onnx.save(graph, str(tmp))
        onnx.checker.check_model(str(tmp))
        runtime = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
        for sample in test[:32].split(1):
            result = runtime.run(None, {"features": sample.numpy()})[0]
            np.testing.assert_allclose(result, model(sample).numpy(), atol=1e-6)
        os.replace(tmp, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out", type=Path, default=Path("ml/alpha.onnx"))
    args = parser.parse_args()
    train(args.csv, args.out)
