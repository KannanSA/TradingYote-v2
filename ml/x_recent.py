"""Optional single X API query. Never scheduled by the paper bot. May incur X fees."""

import argparse
import getpass
import http.client
import json
import os
import sys
from urllib.parse import urlencode
from agent import WORK


def recent(token):
    params = urlencode(
        {
            "query": "(bitcoin OR ethereum OR $BTC OR $ETH) lang:en -is:retweet -is:reply",
            "tweet.fields": "created_at",
            "max_results": 10,
        }
    )
    c = http.client.HTTPSConnection("api.x.com", timeout=12)
    try:
        c.request(
            "GET",
            "/2/tweets/search/recent?" + params,
            headers={"Authorization": "Bearer " + token},
        )
        reply = c.getresponse()
        if reply.status != 200:
            raise ValueError("X search failed")
        payload = json.loads(reply.read(500_000))
        return [
            {k: r[k] for k in ("text", "created_at", "id")}
            for r in payload.get("data", [])[:10]
        ]
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-paid-query", action="store_true")
    args = p.parse_args()
    if not args.allow_paid_query or not sys.stdin.isatty():
        sys.exit(
            "Disabled. Requires a local terminal and --allow-paid-query. X can charge for results."
        )
    os.umask(0o077)
    try:
        rows = recent(
            getpass.getpass("X developer bearer token (hidden, one request only) ")
        )
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
        sys.exit("Search failed. No changes to the local import.")
    WORK.mkdir(exist_ok=True)
    if rows:
        with (WORK / "x-posts.jsonl").open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(
        "Imported",
        len(rows),
        "posts. The next agent cycle will check freshness and duplicates.",
    )
