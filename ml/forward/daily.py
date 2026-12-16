"""Local diagnostic cycle. Primary trial never reads scores from these jobs."""

import datetime as dt

from . import (
    annual_risk,
    annual_vol,
    breadth,
    fast_history,
    fund_index,
    recovery_lab,
    reserve,
    rolling,
    vol_control,
    vol_history,
)
from .archive import STATE


def run():
    rolling.run()
    if (STATE / "fast/lock.json").exists():
        fast_history.run()
        annual_risk.run()
        if (STATE / "fast/vol/lock.json").exists():
            vol_history.run()
            vol_control.run()
            annual_vol.run()
    if (STATE / "recovery/lock.json").exists():
        recovery_lab.run()
        reserve.run()
        breadth.run()
    if (STATE / "fast/industry.json").exists():
        fund_index.update(dt.datetime.now(dt.UTC).date())


if __name__ == "__main__":
    run()
