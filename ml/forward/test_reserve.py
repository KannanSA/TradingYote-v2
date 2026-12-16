"""Reserve-only tests with imaginary prices. Keep all market data out."""

import numpy as np

from .book import CASH
from .reentry import MIN_ORDER
from .reserve import TICKET, Reserved, budget


def test():
    flat = np.full((120, 2), 100.0)
    bars = np.full((40, 4, 2), 100.0)
    ok = np.ones(len(bars), bool)
    assert TICKET * 0.92 >= MIN_ORDER
    for mode in ("base", "stress"):
        a = Reserved()
        a.peak = CASH / 0.76
        w, reason = budget(a, [0.5, 0.5], flat, False)
        assert reason == "reserve"
        a.trade(bars, ok, 0, 5, w, reason, mode)
        assert a.cash > 0.75 * a.peak
        assert a.entries == a.reserve_entries == 1 and not a.blocked
        assert 0 < TICKET - 0.01 <= (a.qty * 100).sum() <= TICKET + 0.01
        w, reason = budget(a, [0.0, 0.0], flat, False)
        a.trade(bars, ok, 1440, 1445, w, reason, mode)
        assert a.fills == 2 and not a.qty.any() and a.end < CASH
        assert a.dd >= 0.24 and a.peak == CASH / 0.76
        w, reason = budget(a, [0.0, 1.0], flat, False)
        a.trade(bars, ok, 2880, 2885, w, reason, mode)
        assert a.entries == 2 and a.reserve_entries == 2 and a.qty[1] > 0
        limited = Reserved()
        limited.peak = limited.end / 0.751
        w, reason = budget(limited, [0.5, 0.5], flat, False)
        limited.trade(bars, ok, 0, 5, w, reason, mode)
        assert (
            reason == "risk_minimum" and limited.insufficient == 1 and not limited.fills
        )
        limited.dd = 0.25
        assert budget(limited, [1.0, 0.0], flat, True)[1] == "breach"
        # An unsellable position uses up some of the reserve even when
        # marked equity could cover the minimum. No implicit sale of dust.
        dust = Reserved()
        dust.peak = CASH / 0.76
        dust.cash -= 4
        dust.qty[0] = 0.04
        w, reason = budget(dust, [0.0, 1.0], flat, True)
        dust.trade(bars, ok, 0, 5, w, reason, mode)
        assert dust.insufficient == 1 and not dust.fills and dust.qty[0] == 0.04
    print(
        "Full-loss reserve, sale, switch, residual balance and hard-failure tests passed."
    )


if __name__ == "__main__":
    test()
