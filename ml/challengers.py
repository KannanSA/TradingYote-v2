"""Research variants based on the earlier Yote, TradingBotK and TradingBotHFT projects."""

import argparse
import copy
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnx
import onnxruntime as ort
from train import Recurrent, datasets


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(8, 16, batch_first=True)
        self.gru = nn.GRU(16, 8, batch_first=True)
        self.drop = nn.Dropout(0.25)
        self.out = nn.Linear(8, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        h, _ = self.gru(self.drop(h))
        return torch.sigmoid(self.out(self.drop(h[:, -1])))


class Agreement(nn.Module):
    """Two validation-weighted directions with disagreement shrinkage."""

    def __init__(self, base, hybrid, w):
        super().__init__()
        self.base = base
        self.hybrid = hybrid
        self.w = w

    def forward(self, x):
        a = self.base(x)
        b = self.hybrid(x)
        p = self.w * a + (1 - self.w) * b
        # Reduce conviction when predictions diverge, without reversing signs.
        return 0.5 + (p - 0.5) * (1 - torch.abs(a - b))


def load_base(file):
    props = {m.key: m.value for m in onnx.load(str(file)).metadata_props}
    flat = torch.tensor(list(map(float, props["yote.rnn.v1"].split())))
    model = Recurrent()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(flat[: p.numel()].view_as(p))
            flat = flat[p.numel() :]
    assert flat.numel() == 0
    return model.eval()


def save(model, example, file):
    tmp = file.with_suffix(".tmp")
    torch.onnx.export(
        model,
        example[:1],
        tmp,
        input_names=["features"],
        output_names=["prob"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(tmp))
    session = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    for x in example[:64].split(1):
        actual = session.run(None, {"features": x.numpy()})[0]
        np.testing.assert_allclose(actual, model(x).numpy(), atol=2e-6)
    os.replace(tmp, file)


def train(path, folder):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    (x, y), (vx, vy) = datasets(path)
    model = Hybrid()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    loss = nn.BCELoss()
    best = float("inf")
    stale = 0
    for epoch in range(20):
        model.train()
        for batch in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss(model(x[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = loss(model(vx), vy).item()
        if score < best - 0.0001:
            best = score
            checkpoint = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale == 2:
                opt.param_groups[0]["lr"] *= 0.5
            if stale >= 4:
                break
    model.load_state_dict(checkpoint)
    base = load_base(folder / "alpha.onnx")
    with torch.no_grad():

        def accuracy(m):
            return ((m(vx) > 0.5) == vy).float().mean().item()

        a, b = accuracy(base), accuracy(model)
        weight = a / (a + b) if a + b else 0.5
        ensemble = Agreement(base, model, weight).eval()
        save(model, vx, folder / "hybrid.onnx")
        save(ensemble, vx, folder / "agreement.onnx")
        print(
            json.dumps(
                dict(
                    epochs=epoch + 1,
                    validation_examples=len(vy),
                    validation_accuracy=dict(
                        majority=max(vy.mean().item(), 1 - vy.mean().item()),
                        alpha=a,
                        hybrid=b,
                        agreement=accuracy(ensemble),
                    ),
                    alpha_weight=weight,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--folder", type=Path, default=Path("ml"))
    args = p.parse_args()
    train(args.csv, args.folder)
