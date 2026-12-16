"""Compare the same frozen strategy across fills, costs and network delays."""

import json
import os
import subprocess
import argparse


def run(source, name, maker, taker, delay, slip, model):
    args = [
        "build/backtest",
        *source,
        "--model",
        f"ml/{model}.onnx",
        "--maker-bps",
        str(maker),
        "--taker-bps",
        str(taker),
        "--network-us",
        str(delay),
        "--slip-bps",
        str(slip),
    ]
    data = json.loads(
        subprocess.check_output(
            args,
            env={
                **os.environ,
                "YOTE_INFERENCE": "fixed" if model == "alpha" else "ort",
            },
        )
    )
    return {
        "model": model,
        "scenario": name,
        "inference_p99_us": data["inference_us"]["p99"],
        "maker_bps": maker,
        "taker_bps": taker,
        "network_us": delay,
        "slippage_bps": slip,
        **{
            k: data[k]
            for k in (
                "ticks",
                "fills",
                "round_trips",
                "pnl",
                "fees",
                "max_drawdown",
                "win_rate",
                "profit_factor",
                "killed",
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    parser.add_argument(
        "--symbol", choices=["BTCUSDT", "ETHUSDT", "both"], default="both"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["alpha", "hybrid", "agreement"],
        default=["alpha", "hybrid", "agreement"],
    )
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    source = ["--symbol", args.symbol, "--seed", str(args.seed)]
    if args.csv:
        source += ["--csv", args.csv]
    scenarios = [
        ("frictionless", 0, 0, 150, 0),
        ("baseline", 1, 3, 150, 0.2),
        ("higher fees", 10, 10, 150, 0.2),
        ("remote", 10, 10, 100000, 1),
    ]
    print(
        json.dumps(
            [run(source, *s, model) for s in scenarios for model in args.models],
            indent=2,
        )
    )
