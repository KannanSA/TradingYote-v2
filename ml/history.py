"""Download and checksum Binance Spot one-minute files. All boundaries are UTC."""

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("data/1m")
CACHE = ROOT / "cache"
API = "https://api.binance.com/api/v3/"
ARCHIVE = "https://data.binance.vision/data/spot/"
PAIRS = ["BTCUSDT", "ETHUSDT"]
MIN = 60000


def fetch(url, optional=False):
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=35) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if optional and e.code == 404:
                return None
            if e.code in (418, 429):
                time.sleep(max(1, int(e.headers.get("Retry-After", "60"))))
            elif e.code < 500:
                raise
        except (OSError, TimeoutError):
            pass
        time.sleep(2**i)
    raise RuntimeError(f"Failed request {url}")


def klines(symbol, ts, end, limit=1000):
    q = urllib.parse.urlencode(
        dict(symbol=symbol, interval="1m", startTime=ts, endTime=end - 1, limit=limit)
    )
    data = json.loads(fetch(API + "klines?" + q))
    if not isinstance(data, list):
        raise ValueError(data)
    return data


def epoch(day):
    return (day - dt.date(1970, 1, 1)).days * 86400000


def utc(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)


def get_archive(task):
    symbol, stamp = task
    period = "monthly" if len(stamp) == 7 else "daily"
    filename = f"{symbol}-1m-{stamp}.zip"
    url = f"{ARCHIVE}{period}/klines/{symbol}/1m/{filename}"
    dest = CACHE / filename
    expected = fetch(url + ".CHECKSUM", optional=True)
    if expected is None:
        return None
    checksum = expected.decode().split()[0]
    if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != checksum:
        body = fetch(url)
        if hashlib.sha256(body).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch {filename}")
        temp = dest.with_suffix(".part")
        temp.write_bytes(body)
        temp.replace(dest)
    with ZipFile(dest) as z:
        if z.namelist() != [filename[:-4] + ".csv"]:
            raise ValueError(filename)
    return {"file": filename, "sha256": checksum, "url": url}


def download(cutoff):
    CACHE.mkdir(parents=True, exist_ok=True)
    starts = {s: int(klines(s, 0, cutoff, 1)[0][0]) for s in PAIRS}
    print("First candles", starts, "end exclusive", utc(cutoff), flush=True)
    tasks = []
    for s in PAIRS:
        d = utc(starts[s]).date().replace(day=1)
        while epoch(d) < cutoff:
            nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
            if epoch(nxt) <= cutoff:
                tasks.append((s, d.isoformat()[:7]))
            else:
                while epoch(d) + 86400000 <= cutoff:
                    tasks.append((s, d.isoformat()))
                    d += dt.timedelta(days=1)
            d = nxt
    manifest = []
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for idx, r in enumerate(pool.map(get_archive, tasks)):
            if r:
                manifest.append(r)
            else:
                print("Missing archive, will query REST", tasks[idx])
            if not (idx + 1) % 20:
                print(f"{idx + 1}/{len(tasks)} archive checks", flush=True)
    details = dict(starts=starts, cutoff=cutoff, archives=manifest)
    (ROOT / "archives.json").write_text(json.dumps(details, indent=2))
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", help="Exclusive UTC minute, e.g. 2026-12-15T17:28")
    args = parser.parse_args()
    cutoff = json.loads(fetch(API + "time"))["serverTime"] // MIN * MIN
    if args.until:
        stop = dt.datetime.fromisoformat(args.until).replace(tzinfo=dt.timezone.utc)
        cutoff = min(cutoff, int(stop.timestamp()) // 60 * MIN)
    download(cutoff)
