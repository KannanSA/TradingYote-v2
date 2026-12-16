"""Long-only 20/50 EMA crossover on completed four-hour spot closes."""

import numpy as np

FAST_BARS = 20
SLOW_BARS = 50
EXIT_GAP = 0.005


def targets(close: np.ndarray, origin: int) -> np.ndarray:
    """Compute BTC and ETH target weights after each four-hour close.

    The first close seeds both EMAs. After 50 bars, enter or re-enter as soon
    as the fast EMA exceeds the slow EMA. Stay invested until the fast EMA
    falls at least 0.5% below the slow EMA. Split all capital equally among
    active assets, leaving it in cash if neither qualifies. The EMA clock is
    relative to the first bar, so changing the UTC origin alone has no effect.
    """
    if isinstance(origin, (bool, np.bool_)) or not isinstance(
        origin, (int, np.integer)
    ):
        raise TypeError("origin must be an integer UTC four-hour ordinal")
    prices = np.asarray(close, dtype=np.float64)
    if prices.ndim != 2 or prices.shape[1] != 2:
        raise ValueError("expected two columns of BTC and ETH four-hour closes")
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("four-hour closes must be finite and positive")

    n = len(prices)
    weights = np.zeros((n, 2), dtype=np.float64)
    if n < SLOW_BARS:
        return weights

    fast_alpha = 2.0 / (FAST_BARS + 1)
    slow_alpha = 2.0 / (SLOW_BARS + 1)
    for asset in range(2):
        fast = slow = float(prices[0, asset])
        active = False
        for i in range(1, n):
            price = float(prices[i, asset])
            fast += fast_alpha * (price - fast)
            slow += slow_alpha * (price - slow)
            if i + 1 < SLOW_BARS:
                continue
            if fast > slow:
                active = True
            elif fast <= slow * (1.0 - EXIT_GAP):
                active = False
            weights[i, asset] = active
    weights *= np.where(weights.sum(axis=1, keepdims=True) == 2, 0.5, 1.0)
    return weights


if __name__ == "__main__":
    check = np.testing.assert_array_equal
    flat = np.full((100, 2), 100.0)
    check(targets(flat, 0), np.zeros_like(flat))
    check(targets(flat[:0], 0), np.empty((0, 2)))
    rise = np.arange(100.0, 200.0)
    mixed = np.column_stack((rise, rise[::-1]))
    w = targets(mixed, 10)
    check(w[: SLOW_BARS - 1], np.zeros((SLOW_BARS - 1, 2)))
    check(w[SLOW_BARS - 1 :], np.tile([1.0, 0.0], (51, 1)))
    check(targets(np.column_stack((rise, rise)), 10)[-1], [0.5, 0.5])

    # A rapid reversal exits. A fresh bullish crossover restores exposure.
    series = np.r_[rise, np.full(80, 110.0), np.full(80, 195.0)]
    path = np.column_stack((series, np.full(len(series), 1.0)))
    result = targets(path, 100)
    check(result[99], [1.0, 0.0])
    check(result[179], [0.0, 0.0])
    check(result[-1], [1.0, 0.0])
    assert np.count_nonzero(np.diff(result[:, 0])) == 3

    # Small alternating moves around a plateau should not churn the position.
    plateau = np.r_[rise, np.tile([199.2, 198.8], 200)]
    steady = targets(np.column_stack((plateau, np.ones(len(plateau)))), 0)
    assert np.all(steady[99:, 0] == 1)

    rng = np.random.default_rng(53)
    random_path = 100.0 * np.exp(rng.normal(0, 0.02, (20000, 2)).cumsum(axis=0))
    long_run = targets(random_path, 5000)
    assert long_run.flags.c_contiguous and long_run.dtype == np.float64
    assert np.all(np.isin(long_run.sum(axis=1), [0.0, 1.0]))
    assert np.all(long_run >= 0)
    for end in (0, 1, 49, 50, 51, 200, 1247, 9599, 19999):
        check(targets(random_path[:end], 5000), long_run[:end])
    check(targets(random_path, 7), long_run)
    print("Synthetic crossover, re-entry, stability and prefix checks passed.")
