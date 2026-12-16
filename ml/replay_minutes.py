"""Run each pair as an independent, cash-constrained experiment. No live changes."""

import concurrent.futures
import csv
import json
import os
import subprocess
from pathlib import Path
from datetime import date, timedelta
from history import ROOT, PAIRS

MODELS = ["alpha", "hybrid", "agreement"]


def replay(job):
    symbol, model = job
    cmd = [
        "build/backtest",
        "--symbol",
        symbol,
        "--minutes",
        str(ROOT / (symbol + ".bars")),
        "--model",
        f"ml/{model}.onnx",
        "--taker-bps",
        "3",
        "--slip-bps",
        "0.2",
        "--stop-bps",
        "30",
        "--take-bps",
        "60",
    ]
    env = {**os.environ, "YOTE_INFERENCE": "fixed" if model == "alpha" else "ort"}
    result = json.loads(subprocess.check_output(cmd, env=env))
    result["model"] = model
    assert result["ticks"] == next(
        c["rows"]
        for c in json.loads((ROOT / "coverage.json").read_text())
        if c["symbol"] == symbol
    )
    path = ROOT / f"{symbol}-{model}.json"
    path.write_text(json.dumps(result))
    print(symbol, model, result["ticks"], result["pnl"], result["killed"], flush=True)
    return result


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        results = list(pool.map(replay, [(s, m) for s in PAIRS for m in MODELS]))
    with (ROOT / "equity.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["symbol", "model", "day_utc", "pnl_usdt", "fees_usdt", "round_trips"]
        )
        for r in results:
            for day, pnl, fees, trades in r.pop("daily"):
                writer.writerow(
                    [
                        r["symbol"],
                        r["model"],
                        date(1970, 1, 1) + timedelta(days=day),
                        pnl,
                        fees,
                        trades,
                    ]
                )
            for k in ["tick_to_trade_us", "inference_us"]:
                r[k].pop("bins_us", None)
    tmp = ROOT / "summary.tmp"
    tmp.write_text(json.dumps(results))
    tmp.replace(ROOT / "summary.json")
