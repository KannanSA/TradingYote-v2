"""One local clocked forward simulation. No private endpoints or order routing."""

import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback

from .archive import ROOT, STATE, write
from .trial import Trial, initialize

stopping = threading.Event()
status_file = STATE / "status.json"


lab_path = STATE / "lab/latest.json"


def lab_snapshot(path=lab_path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Nightly:
    """One separate low-priority historical replay per new UTC date."""

    def __init__(self):
        self.job = None
        self.retry = 0

    def schedule(self):
        if self.job and self.job.poll() is None:
            return
        now = time.time()
        day = dt.datetime.fromtimestamp(now, dt.UTC)
        if now < self.retry or (day.hour == 0 and day.minute < 10):
            return
        paths = [lab_path, STATE / "rolling/latest.json"]
        if (STATE / "recovery/lock.json").exists():
            paths.extend(
                STATE / "recovery" / p
                for p in ["latest.json", "reserve/latest.json", "breadth/latest.json"]
            )
        if (STATE / "fast/lock.json").exists():
            paths.extend(
                [STATE / "fast/latest.json", STATE / "fast/annual/latest.json"]
            )
        if (STATE / "fast/vol/lock.json").exists():
            paths.extend(
                [
                    STATE / "fast/vol/latest.json",
                    STATE / "fast/uncapped/latest.json",
                    STATE / "fast/annual_vol/latest.json",
                ]
            )
        if all(
            (lab_snapshot(p) or {}).get("through") == str(day.date()) for p in paths
        ):
            return
        self.retry = now + 3600
        try:
            with (STATE / "nightly.log").open("ab") as log:
                print("Launching nightly lab", day.isoformat(), flush=True)
                self.job = subprocess.Popen(
                    [sys.executable, "-W", "error", "-m", "ml.forward.daily"],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
        except OSError:
            traceback.print_exc()


def publish(t, status, error=""):
    data = t.summary() if t else json.loads(status_file.read_text())
    history = STATE / "history.json"
    data.update(
        status=status,
        error=error,
        heartbeat=int(time.time()),
        history=json.loads(history.read_text()) if history.exists() else None,
        recovery=lab_snapshot(STATE / "recovery/latest.json"),
        reserve=lab_snapshot(STATE / "recovery/reserve/latest.json"),
        breadth=lab_snapshot(STATE / "recovery/breadth/latest.json"),
        shadow=lab_snapshot(STATE / "recovery/forward.json"),
        fast=lab_snapshot(STATE / "fast/paper.json"),
        aggressive=lab_snapshot(STATE / "fast/latest.json"),
        annualRisk=lab_snapshot(STATE / "fast/annual/latest.json"),
        volOnly=lab_snapshot(STATE / "fast/uncapped/latest.json"),
        annualVol=lab_snapshot(STATE / "fast/annual_vol/latest.json"),
        volHist=lab_snapshot(STATE / "fast/vol/latest.json"),
        fixedPaper=lab_snapshot(STATE / "fast/fixed/paper.json"),
        volPaper=lab_snapshot(STATE / "fast/vol/paper.json"),
        industry=lab_snapshot(STATE / "fast/industry.json"),
        lab=lab_snapshot(),
        rolling=lab_snapshot(STATE / "rolling/latest.json"),
    )
    write(status_file, data)
    web = ROOT / "dashboard/out"
    if web.is_dir():
        write(web / "forward-data.js", data)
    return data


class Companion:
    """Read-only candle consumer. Keep its failure independent of the control."""

    def __init__(self):
        self.shadow = None

    def sync(self, trial):
        path = STATE / "recovery"
        if not (path / "lock.json").exists():
            return
        try:
            if self.shadow is None:
                from .shadow import Shadow

                self.shadow = Shadow(trial)
            data = self.shadow.sync(trial)
        except Exception as exc:  # noqa: BLE001 - isolate research without altering the control
            traceback.print_exc()
            self.shadow = None
            data = {"error": str(exc)[:140]}
        write(path / "forward.json", data)


class FastMonitor:
    """Each batch independently replays immutable, closed market observations."""

    def __init__(self, kind=""):
        self.paper = None
        self.kind = kind

    def sync(self, trial):
        directory = STATE / "fast"
        if self.kind:
            directory = directory / self.kind
        if not (directory / "lock.json").is_file():
            return
        try:
            from .fast_paper import Paper
            from .frozen_watch import Watch
            from .progress import snapshot
            from .vol_target import VolPaper

            if self.paper is None:
                self.paper = {"vol": VolPaper, "fixed": Watch, "": Paper}[self.kind](
                    trial
                )
            self.paper.sync(trial)
            data = snapshot(self.paper)
        except Exception as exc:  # noqa: BLE001 - isolate monitoring failures
            traceback.print_exc()
            self.paper = None
            data = {"error": str(exc)[:150]}
        write(directory / "paper.json", data)


def loop():
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    trial = None
    errors = 0
    nightly = Nightly()
    recovery = Companion()
    fast = FastMonitor()
    vol = FastMonitor("vol")
    watch = FastMonitor("fixed")
    while not stopping.is_set():
        try:
            if trial is None:
                trial = Trial()
            trial.tick()
            if trial.seq:
                write(
                    STATE / "checkpoint.json", {"events": trial.seq, "seal": trial.head}
                )
            recovery.sync(trial)
            fast.sync(trial)
            vol.sync(trial)
            watch.sync(trial)
            result = publish(trial, "passed" if trial.passed else "watching")
            if errors or trial.seq <= 3 or trial.minute % 60 == 0:
                print(
                    result["through"],
                    result["status"],
                    trial.seq,
                    trial.head[:12],
                    flush=True,
                )
            if trial.passed:
                return
            errors = 0
            delay = max(5, 63 - time.time() % 60)
        except Exception as exc:  # noqa: BLE001 - fail closed and retry the same journal.
            errors += 1
            if errors <= 3 or errors % 60 == 0:
                traceback.print_exc()
            if trial or status_file.exists():
                publish(trial, "error", str(exc)[:180])
            if trial:
                trial.db.close()
                trial = None
            delay = min(240, 10 * 2 ** min(errors, 5))
        nightly.schedule()
        stopping.wait(delay)
    if trial or status_file.exists():
        publish(trial, "paused")


def main():
    with (STATE / "writer.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("An active writer already owns the journal.")
        (STATE / "worker.pid").write_text(str(os.getpid()))
        try:
            if sys.argv[1:] == ["initialize"]:
                initialize()
                t = Trial()
                t.tick()
                data = publish(t, "watching")
                print(data["signal"])
            else:
                loop()
        finally:
            (STATE / "worker.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
