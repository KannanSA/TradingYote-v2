"""Share the historical C++ fill model and immutable, validated spot snapshots."""

from pathlib import Path
import os, sys, json, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
from common import ASSETS as ASSETS, WORK as WORK, load as load
from common import ROOT, DEV, HOLD, END, CFG, START, minute

OUT = Path(os.environ.get("YOTE_SPOT", ROOT / "work/spot"))
OUT.mkdir(parents=True, exist_ok=True)
P = json.loads((HERE / "plan.json").read_text())
assert [DEV, HOLD, END] == [minute(P[x]) for x in ("from", "late", "until")]
assert P["costs_bps"] == [
    [CFG[k + "fee_bps"], CFG[k + "slip_bps"]] for k in ("", "stress_")
]
F = P["freq_hours"]
CASH = CFG["cash"]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, data):
    dest = OUT / name
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)


def read(name):
    return json.loads((OUT / name).read_text())


def stamp(t):
    return str(np.datetime64(START, "m") + int(t)) + "Z"
