"""Recheck the original strategy using actual pre-2020 minute models at retail costs."""

from concurrent.futures import ThreadPoolExecutor
import subprocess, os, json
from common import ASSETS, ROOT, WORK, write


def evaluate(job):
    asset, model = job
    env = {**os.environ, "YOTE_INFERENCE": "fixed" if model == "alpha" else "ort"}
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "build/backtest",
                "--symbol",
                asset,
                "--minutes",
                WORK / f"{asset}.dev.bars",
                "--model",
                WORK / f"minute-2020/{model}.onnx",
                "--taker-bps",
                "10",
                "--slip-bps",
                "2",
            ],
            env=env,
        )
    )
    result["model"] = model
    write(f"native-{asset}-{model}.json", result)
    summary = {
        k: result[k]
        for k in (
            "model",
            "symbol",
            "pnl",
            "fees",
            "fills",
            "round_trips",
            "max_drawdown",
            "killed",
            "ticks",
            "inventory",
        )
    }
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        write(
            "native.json",
            list(
                pool.map(
                    evaluate,
                    [(a, m) for a in ASSETS for m in ["alpha", "hybrid", "agreement"]],
                )
            ),
        )
