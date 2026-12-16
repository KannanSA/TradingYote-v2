"""Run one bounded local job and package its result. Never update the running model."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def package(service, dest):
    started = time.monotonic()
    with (
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
        ZipFile(dest, "x", compression=ZIP_DEFLATED) as z,
    ):
        notes = [
            "Local simulation. No payments or tokens moved.",
            "Research models trained on synthetic data. Historical tests lost money.",
            "Do not treat estimates as expected returns.",
        ]
        if service == "replay":
            for asset in ("BTCUSDT", "ETHUSDT"):
                args = [
                    "build/backtest",
                    "--symbol",
                    asset,
                    "--ticks",
                    "20000",
                    "--seed",
                    "73",
                ]
                output = subprocess.check_output(args, cwd=ROOT, timeout=30)
                report = json.loads(output)
                z.writestr(asset + ".json", output)
                notes.append(
                    f"{asset} synthetic ticks 20000, seed 73, net PnL {report['pnl']:.5f} USDT"
                )
            detail = "BTC and ETH · 40,000 synthetic ticks"
        elif service == "weights":
            for name in ["alpha", "hybrid", "agreement"]:
                data = (ROOT / "ml" / (name + ".onnx")).read_bytes()
                z.writestr(name + ".onnx", data)
                notes.append(name + ".onnx SHA256 " + hashlib.sha256(data).hexdigest())
            detail = "3 research models · ONNX"
        elif service == "training":
            data = Path(tmp) / "train.csv"
            model = Path(tmp) / "trial.onnx"
            with data.open("wb") as f:
                subprocess.run(
                    ["build/generate", "12000", "17", "both"],
                    cwd=ROOT,
                    stdout=f,
                    check=True,
                    timeout=15,
                )
            out = subprocess.check_output(
                [sys.executable, "ml/train.py", str(data), "--out", str(model)],
                cwd=ROOT,
                timeout=3575,
                text=True,
            )
            z.write(model, "trial.onnx")
            notes.extend(
                [
                    "Recurrent classifier, 12000 synthetic ticks, seed 17.",
                    out.strip(),
                    "SHA256 " + hashlib.sha256(model.read_bytes()).hexdigest(),
                ]
            )
            detail = f"Trial model · {time.monotonic() - started:.2f} seconds"
        else:
            raise ValueError("Unsupported service")
        z.writestr("README.txt", "\n".join(notes) + "\n")
    return {"seconds": time.monotonic() - started, "detail": detail}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("service", choices=["training", "replay", "weights"])
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.service, args.destination)))
