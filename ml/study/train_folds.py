import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from common import HERE, WORK


def train(job):
    name, year = job
    with (WORK / f"{name}-{year}.log").open("w") as f:
        subprocess.run(
            [sys.executable, HERE / "fit.py", name, str(year)],
            stdout=f,
            stderr=f,
            check=True,
        )
    print(name, year, "ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "confirm"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "confirm" and not (WORK / "selection.json").exists():
        sys.exit("Select on the development period before running confirmation")
    years = range(2020, 2025) if args.stage == "develop" else [2025]
    jobs = [(name, y) for y in years for name in ["minute", "hour", "swing"]]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(train, jobs))
