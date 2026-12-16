"""Download public USD-M hourly perpetual and mark candles, plus settlement history."""

import concurrent.futures
import hashlib
import json
import time
from datetime import date
import urllib.request
import urllib.parse
import numpy as np
from common import WORK, HERE, ASSETS, write

P = json.loads((HERE / "carry_protocol.json").read_text())
H = 3600_000


def stamp(day):
    return (date.fromisoformat(day) - date(1970, 1, 1)).days * 24 * H


FIRST = stamp(P["start"])
LAST = stamp(P["end"])
SIZE = (LAST - FIRST) // H
CACHE = WORK / "derivatives"
CACHE.mkdir(exist_ok=True)


def get(sym, kind, start, end, n=1000, interval="1h"):
    url = (
        "https://fapi.binance.com/fapi/v1/"
        + kind
        + "?"
        + urllib.parse.urlencode(
            dict(
                symbol=sym,
                startTime=start,
                endTime=end - 1,
                limit=n,
                **({} if kind == "fundingRate" else {"interval": interval}),
            )
        )
    )
    if interval != "1h":
        (CACHE / interval).mkdir(exist_ok=True)
    path = (
        CACHE / interval if interval != "1h" else CACHE
    ) / f"{sym}-{kind}-{start}-{end}.json"
    for retry in range(5):
        if path.exists():
            raw = path.read_bytes()
        else:
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    raw = response.read()
                if not isinstance(json.loads(raw), list):
                    raise ValueError(url)
                path.write_bytes(raw)
                time.sleep(0.35)
            except urllib.error.HTTPError as e:
                if e.code in [429, 418]:
                    time.sleep(min(120, int(e.headers.get("Retry-After", "65"))))
                elif e.code < 500:
                    raise
                continue
            except (ValueError, OSError):
                time.sleep(2**retry)
                continue
        return json.loads(raw), dict(url=url, sha256=hashlib.sha256(raw).hexdigest())
    raise RuntimeError(url)


def download(job):
    sym, kind = job
    values = np.full((SIZE, 4), np.nan)
    history = []
    manifest = []
    for start in range(FIRST, LAST, H * (24 * 120 if kind == "fundingRate" else 1000)):
        end = min(LAST, start + H * (24 * 120 if kind == "fundingRate" else 1000))
        rows, proof = get(sym, kind, start, end)
        manifest.append(proof)
        if kind == "fundingRate":
            if len(rows) >= 1000:
                raise ValueError("Unpaginated settlement data")
            history.extend(rows)
            continue
        for row in rows:
            ms = int(row[0])
            assert start <= ms < end and ms % H == 0 and int(row[6]) == ms + H - 1
            i = (ms - FIRST) // H
            assert np.isnan(values[i, 0])
            if kind == "klines" and float(row[5]) == 0:
                continue
            o, h, l, c = map(float, row[1:5])
            assert 0 < l <= o <= h and l <= c <= h
            values[i] = o, h, l, c
    if kind == "fundingRate":
        seen = [int(r["fundingTime"]) for r in history]
        assert np.all(np.diff(seen) > 0)
        write(f"{sym}-funding.json", history)
        print(
            sym,
            kind,
            len(history),
            "max interval hours",
            np.max(np.diff(seen)) / H,
            flush=True,
        )
    else:
        print(sym, kind, "missing", np.isnan(values[:, 0]).sum(), flush=True)
        np.save(WORK / f"{sym}-{kind}", values)
    return manifest


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        manifests = pool.map(
            download,
            [
                (s, k)
                for s in ASSETS
                for k in ["fundingRate", "klines", "markPriceKlines"]
            ],
        )
        write("derivatives_manifest.json", [m for group in manifests for m in group])
