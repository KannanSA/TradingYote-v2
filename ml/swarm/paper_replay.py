"""Fee sensitivity on two captured order books. Use historical entry decisions only."""

import csv, json, subprocess, os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/swarm-paper"


def utc(t):
    return datetime.fromtimestamp(t / 1e6, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def audit(source, tape, gate):
    with tape.open() as f:
        times = [int(r["ts_us"]) for r in csv.DictReader(f)]
    assert len(times) > 100 and times == sorted(times)
    records = [json.loads(r) for r in gate.read_text().splitlines() if r]
    assert records and any(
        (r["at"] + 1) * 1e6 <= times[0] < r["until"] * 1e6 for r in records
    )
    for label, model in [
        ("alpha", "alpha"),
        ("hybrid", "hybrid"),
        ("agreement", "agreement"),
    ]:
        for costs, maker, taker, slip in [("paper", 1, 3, 0.2), ("higher", 10, 10, 2)]:
            for filtered in [False, True]:
                cmd = [
                    str(ROOT / "build/backtest"),
                    "--csv",
                    str(tape),
                    "--model",
                    str(ROOT / f"ml/{model}.onnx"),
                    "--maker-bps",
                    str(maker),
                    "--taker-bps",
                    str(taker),
                    "--slip-bps",
                    str(slip),
                ]
                if filtered:
                    cmd += ["--research", str(gate)]
                stats = json.loads(
                    subprocess.check_output(
                        cmd,
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "YOTE_INFERENCE": "fixed" if model == "alpha" else "ort",
                        },
                    )
                )
                assert stats["ticks"] == len(times)
                yield dict(
                    recording=source,
                    first_utc=utc(times[0]),
                    last_utc=utc(times[-1]),
                    model=label,
                    costs=costs,
                    qwen=filtered,
                    pre_fee_marked=stats["pnl"] + stats["fees"],
                    **{
                        k: stats[k]
                        for k in [
                            "ticks",
                            "fills",
                            "round_trips",
                            "fees",
                            "realized",
                            "pnl",
                            "max_drawdown",
                            "vetoed_signals",
                        ]
                    },
                )


def main():
    rows = []
    for source, tape, gate in [
        ("earlier", ROOT / "work/forward.csv", ROOT / "work/signal.jsonl"),
        ("fresh", OUT / "book.csv", OUT / "decisions.jsonl"),
    ]:
        rows.extend(audit(source, tape, gate))
    assert len(rows) == 24
    with (OUT / "comparisons.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["costs"] == "paper" and r["model"] == "alpha":
            print(r)


if __name__ == "__main__":
    main()
