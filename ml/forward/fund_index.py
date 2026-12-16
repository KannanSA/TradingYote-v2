"""Secondary published hedge-fund benchmark. Deliberately isolated from signals."""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import math
import re
import urllib.request

from .archive import write
from .fast_paper import OUT

SOURCE = "https://portal.barclayhedge.com/cgi-bin/indices/displayHfIndex.cgi?indexCat=Barclay-Hedge-Fund-Indices&indexName=Barclay-Hedge-Fund-Index&xcode=X304TBH6"


def parse_table(page):
    if "Barclay Hedge Fund Index" not in page:
        raise ValueError("Unexpected index")
    table = page.split('id="indexTable"', 1)[-1].split("</table>", 1)[0]
    results = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.DOTALL | re.IGNORECASE):
        cols = [
            html.unescape(re.sub("<[^>]*>", "", v)).strip()
            for v in re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL | re.IGNORECASE)
        ]
        if (
            len(cols) != 14
            or not cols[0].isdigit()
            or not all(re.fullmatch(r"[-+]?\d+(\.\d+)?%", x) for x in cols[1:])
        ):
            continue
        returns = [float(x[:-1]) / 100 for x in cols[1:]]
        if abs(math.prod(1 + x for x in returns[:-1]) - 1 - returns[-1]) > 0.0015:
            raise ValueError("Monthly/yearly index check failed")
        results[cols[0]] = returns[-1]
    if not results:
        raise ValueError("No complete verified annual index figures")
    return results


def fx(year, saved=None):
    t = int(dt.datetime(year, 12, 31, tzinfo=dt.UTC).timestamp())
    url = f"https://www.bitstamp.net/api/v2/ohlc/usdtusd/?step=86400&limit=1&start={t}"
    if saved:
        doc = json.loads(saved.read_text())
        if doc["url"] != url:
            raise ValueError("Wrong year")
        d = doc["result"]["data"]
    else:
        with urllib.request.urlopen(url, timeout=15) as r:
            d = json.load(r)["data"]
    q = d["ohlc"][0]
    if (
        int(q["timestamp"]) != t
        or d["pair"] != "USDT/USD"
        or not 0 < float(q["low"]) <= float(q["close"]) <= float(q["high"])
    ):
        raise ValueError("Invalid exchange rate")
    return {"url": url, "close": float(q["close"])}


def initial():
    page = (OUT / "benchmark.html").read_bytes()
    index = parse_table(page.decode())
    years = list(range(2022, 2026))
    usd = {str(y): fx(y, OUT / f"fx{y}.json") for y in range(2021, 2026)}
    values = {str(y): index[str(y)] for y in years}
    doc = {
        "source": SOURCE,
        "name": "Barclay Hedge Fund Index",
        "retrieved": "2026-12-15",
        "page_sha256": hashlib.sha256(page).hexdigest(),
        "years": values,
        "fx": usd,
        "total": math.prod(1 + r for r in values.values()) - 1,
        "forward": {},
    }
    write(OUT / "industry.json", doc, once=True)
    print(values, doc["total"])


def update(now):
    # Once per month after a complete prospective calendar year. Ignore
    # provisional cells, and never replace already captured fiscal years.
    first = 2027
    if now.year <= first:
        return
    doc = json.loads((OUT / "industry.json").read_text())
    month = now.isoformat()[:7]
    if doc.get("asof") == month:
        return
    with urllib.request.urlopen(SOURCE, timeout=15) as r:
        index = parse_table(r.read().decode())
    for y in range(first, now.year):
        if str(y) not in doc["forward"] and str(y) in index:
            for i in (y - 1, y):
                if str(i) not in doc["fx"]:
                    doc["fx"][str(i)] = fx(i)
            doc["forward"][str(y)] = {
                "net": index[str(y)],
                "retrieved": now.isoformat(),
            }
    doc["asof"] = month
    write(OUT / "industry.json", doc)


def dollars(levels, fxrates):
    return {
        str(y): levels[str(y)]
        * fxrates[str(y)]["close"]
        / (levels[str(y - 1)] * fxrates[str(y - 1)]["close"])
        - 1
        for y in range(2022, 2026)
    }


if __name__ == "__main__":
    initial()
