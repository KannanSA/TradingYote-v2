"""Independently reconstruct cash flows, check settlement signs and measure leg delay risk."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import numpy as np
from common import ASSETS, WORK, minute, load, write
from futures import FIRST, H, get
from carry import P, CONTROL, both, hour
from search import save_csv


def read(file):
    return json.loads((WORK / file).read_text())


def ms(iso):
    return int(np.datetime64(iso.rstrip("Z"), "ms").astype("i8"))


def audit(rows):
    archive = {a: read(f"{a}-funding.json") for a in ASSETS}

    def check(record):
        s = record["symbol"]
        spot = load(s + ".price")
        marks = load(s + "-markPriceKlines")
        q = float(record["qty"])
        start, end = (ms(record[key]) for key in ["entry", "exit"])
        assert np.isclose(round(q * 1000), q * 1000)
        fsum = 0.0
        for r in archive[s]:
            if start < r["fundingTime"] < end:
                mark = float(
                    r["markPrice"] or marks[(r["fundingTime"] - FIRST) // H, 0]
                )
                fsum += q * mark * float(r["fundingRate"])
        np.testing.assert_allclose(fsum, float(record["funding"]), atol=1e-9)
        price = []
        proofs = []
        for t in [start, end]:
            d, proof = get(s, "klines", t, t + 6 * 60000, 6, interval="1m")
            assert len(d) == 6 and all(r[0] == t + i * 60000 for i, r in enumerate(d))
            proofs.append(proof)
            first = minute(P["start"]) + (t - FIRST) // 60000
            price.append(
                (spot[first : first + 6, 0], np.array([float(r[1]) for r in d]))
            )
        vals = {}
        for lag in [0, 1, 5]:
            for leg in [0, 1]:
                so, fo = (
                    price[0][0][lag if leg == 0 else 0],
                    price[0][1][lag if leg == 1 else 0],
                )
                sc, fc = (
                    price[1][0][lag if leg == 0 else 0],
                    price[1][1][lag if leg == 1 else 0],
                )
                fees = q * (
                    (so * 1.0002 + sc * 0.9998) * 0.001
                    + (fo * 0.9998 + fc * 1.0002) * 0.0005
                )
                net = (
                    q * (sc * 0.9998 - so * 1.0002 + fo * 0.9998 - fc * 1.0002)
                    + fsum
                    - fees
                )
                if lag == 0:
                    np.testing.assert_allclose(
                        [net, fees],
                        [float(record["net"]), float(record["fee"])],
                        atol=1e-8,
                    )
                vals[("spot" if leg == 0 else "perp") + str(lag)] = net
        return dict(
            entry=record["entry"], exit=record["exit"], symbol=s, **vals
        ), proofs

    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(check, rows))
    return list(zip(*result))


def main():
    cfg = json.loads(read("carry-lock.json")["winner"]["config"])
    proof = []
    output = {}
    for variant, period in [
        ("carry", "develop"),
        ("carry", "confirm"),
        ("simple", "develop"),
        ("simple", "confirm"),
    ]:
        stage = period if variant == "carry" else f"simple-{period}"
        with (WORK / f"{variant}-{period}-trades.csv").open() as f:
            rows = list(csv.DictReader(f))
        ledgers, proofs = audit(rows)
        proof.extend(m for pair in proofs for m in pair)
        save_csv(WORK / f"delay-{stage}.csv", ledgers)
        output[stage] = {
            k: float(sum(r[k] for r in ledgers))
            for k in ["spot0", "spot1", "spot5", "perp1", "perp5"]
        }
        report = read(f"carry-{period}.json")
        check = report if variant == "carry" else report["baseline"]
        np.testing.assert_allclose(output[stage]["spot0"], check["pnl"], atol=1e-8)
        assert len(rows) == check["trades"]
    unique = {r["url"]: r for r in proof}
    write("futures-minute-manifest.json", list(unique.values()))
    for name, rule in [("filtered", cfg), ("continuous", CONTROL)]:
        r, path, trades, _, stress = both(rule, P["development"], P["end"])
        idx = (hour(P["confirmation"]) - hour(P["development"])) // 24 - 1
        r.update(
            late=float(path[-1] / path[idx] - 1),
            late_stress=float(stress[-1] / stress[idx] - 1),
        )
        output[name] = r
        save_csv(WORK / f"continuous-{name}.csv", trades)
    base = read("carry-confirm.json")
    output["pnl_without_funding"] = base["pnl"] - base["funding"]
    output["pnl_half_funding"] = base["pnl"] - 0.5 * base["funding"]
    output["breakeven_retained"] = -output["pnl_without_funding"] / base["funding"]
    output["n_reconstructed"] = len(proof) // 2
    write("audit.json", output)
    print(output)


if __name__ == "__main__":
    main()
