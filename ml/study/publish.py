"""Generate the interactive local report without a running research server."""

from common import WORK, ROOT, HERE, ASSETS
from carry import CONTROL, P, both
from search import save_csv
import csv, json
import numpy as np


def read(name):
    return json.loads((WORK / name).read_text())


def dataset():
    info = {}
    for stage in ["confirm", "develop"]:
        s = read(stage + ".json")
        b = read("carry-" + stage + ".json")
        for name, data in [("funding", b), ("spot", s), ("passive", b["baseline"])]:
            if name == "passive":
                a, z = (
                    (P["confirmation"], P["end"])
                    if stage == "confirm"
                    else (P["development"], P["confirmation"])
                )
                _, normal, _, _, high = both(CONTROL, a, z)
            else:
                rows = list(
                    csv.DictReader(
                        (
                            WORK
                            / (
                                ("carry-" if name == "funding" else "")
                                + stage
                                + "-daily.csv"
                            )
                        ).open()
                    )
                )
                normal = np.array([float(r["equity"]) for r in rows])
                high = np.array(
                    [
                        float(r["stressed" if name == "funding" else "stress_equity"])
                        for r in rows
                    ]
                )
            start = (
                "2025-01-01"
                if stage == "confirm"
                else ("2020-01-01" if name == "spot" else "2021-01-01")
            )
            info[name + stage] = dict(
                first=start,
                equity=[p.round(6).tolist() for p in [normal, high]],
                fees=data["fees"],
                slip=data["slippage"],
                trades=data["trades"],
                fund=data.get("funding", 0),
                btc=data["btc"],
                eth=data["eth"],
            )
    info["nets"] = []
    for family, label in [
        ("minute", "5 min"),
        ("hour", "24 hours"),
        ("swing", "72 hours"),
    ]:
        study = read(f"refit/{family}/metadata.json")
        for a in ASSETS:
            select = [r for r in study["frozen_2025_scores"] if r["asset"] == a]
            info["nets"].append(
                [
                    a[:3],
                    label,
                    select[0]["examples"],
                    select[0]["majority"],
                    *[s["accuracy"] for s in select],
                ]
            )
    return info


if __name__ == "__main__":
    values = dataset()
    text = (
        (HERE / "report.html")
        .read_text()
        .replace(
            "/*DATA*/null", json.dumps(values, separators=(",", ":"), allow_nan=False)
        )
    )
    target = ROOT / "dashboard/public/study.html"
    target.write_text(text)
    block = []
    for region in ["confirm", "develop"]:
        for key in ["funding", "passive", "spot"]:
            case = values[key + region]
            for kind, seq in zip(["base", "stress"], case["equity"]):
                d = np.datetime64(case["first"]) + np.arange(len(seq))
                block.extend(
                    dict(
                        strategy=key,
                        period=region,
                        cost=kind,
                        date=str(day),
                        balance_usdt=v,
                    )
                    for day, v in zip(d, seq)
                )
    save_csv(WORK / "daily-comparison.csv", block)
