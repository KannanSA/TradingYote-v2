"""All cutoffs are exclusive UTC boundaries."""

from pathlib import Path
import json
import sys
import os
from datetime import date
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
CFG = json.loads((HERE / "protocol.json").read_text())
DATA = Path(os.environ.get("YOTE_BARS", ROOT / "data/1m"))
WORK = Path(os.environ.get("YOTE_STUDY", ROOT / "work/study"))
WORK.mkdir(exist_ok=True, parents=True)
START = date.fromisoformat(CFG["start"])
ASSETS = ("BTCUSDT", "ETHUSDT")


def minute(day):
    return (date.fromisoformat(day) - START).days * 1440


DEV, HOLD, END = (minute(CFG[k]) for k in ("dev", "hold", "end"))
M0 = (START - date(1970, 1, 1)).days * 1440


def load(key):
    return np.load(WORK / (key + ".npy"), mmap_mode="r")


def write(name, data):
    path = WORK / name
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
