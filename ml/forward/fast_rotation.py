"""Four-hour spot rotation using fixed 30-day and 90-day momentum."""

import numpy as np

_FAST = 30 * 6
_SLOW = 90 * 6
_SWITCH = np.log1p(0.05)


def targets(close: np.ndarray, origin: int) -> np.ndarray:
    """Compute BTC and ETH targets after each completed four-hour close.

    Momentum is the mean of the two log returns. Keep a positive leader
    until its challenger has a 5% relative advantage in geometric growth.
    If the leader loses positive momentum, take the stronger positive
    asset immediately. Hold cash if neither qualifies. BTC wins opening
    ties. Only relative bar offsets matter, so the UTC origin is unused.
    """
    prices = np.asarray(close, dtype=np.float64)
    if prices.ndim != 2 or prices.shape[1] != 2:
        raise ValueError("Expected a four-hour BTC and ETH close matrix")
    weights = np.zeros(prices.shape, dtype=np.float64)
    if len(prices) <= _SLOW:
        return weights

    # A gap clears the incumbent. Resume only after a fully observed window.
    valid = np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
    missing = np.r_[0, np.cumsum(~valid)]
    ready = missing[_SLOW + 1 :] == missing[: -_SLOW - 1]
    logs = np.log(np.where(valid[:, None], prices, 1.0))
    scores = logs[_SLOW:] - 0.5 * (logs[_SLOW - _FAST : -_FAST] + logs[:-_SLOW])
    best = np.argmax(scores, axis=1)
    incumbent = None
    for j, winner in enumerate(best):
        if not ready[j] or scores[j, winner] <= 0:
            incumbent = None
            continue
        if (
            incumbent is None
            or scores[j, incumbent] <= 0
            or scores[j, winner] - scores[j, incumbent] >= _SWITCH
        ):
            incumbent = winner
        weights[j + _SLOW, incumbent] = 1.0
    return weights


if __name__ == "__main__":
    check = np.testing.assert_array_equal
    p = np.full((_SLOW + 6, 2), 100.0)
    p[_SLOW:] = [
        [110, 105],  # Open BTC.
        [110, 112],  # ETH's small advantage leaves BTC in place.
        [110, 120],  # Switch to ETH.
        [101, 99],  # ETH loses momentum. BTC still qualifies.
        [98, 97],  # Hold cash.
        [112, 112],  # Opening tie.
    ]
    w = targets(p, 0)
    check(w[:_SLOW], 0)
    check(w[_SLOW:], [[1, 0], [1, 0], [0, 1], [1, 0], [0, 0], [1, 0]])
    rng = np.random.default_rng(4321)
    p = np.exp(rng.normal(0, 0.015, (20_000, 2)).cumsum(axis=0))
    p[900, 0] = np.nan
    w = targets(p, 123)
    assert w.flags.c_contiguous and w.shape == p.shape
    assert (w >= 0).all() and (w.sum(axis=1) <= 1).all()
    check(w[900 : 900 + _SLOW + 1], 0)
    for n in (0, 1, _SLOW, _SLOW + 1, 899, 901, 2300, 9017, 19999):
        check(w[:n], targets(p[:n], 123))
    print("Synthetic rotation, warmup, gap and prefix tests passed.")
