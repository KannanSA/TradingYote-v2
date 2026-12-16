"""Fixed time-series momentum votes on completed UTC daily closes."""

import numpy as np

HORIZONS = (30, 90, 180, 365)
WARMUP = 400


def forecast(close: np.ndarray, day: int) -> np.ndarray:
    """Return BTC and ETH targets at the start of the exclusive UTC day.

    Each asset has half the budget. Each lookback gets an equal share of that
    half, invested only if the asset rose over its own lookback. Ties stay in
    cash. The last row represents the close of day - 1.
    """
    if isinstance(day, (bool, np.bool_)) or not isinstance(day, (int, np.integer)):
        raise TypeError("day must be an integer UTC day ordinal")
    prices = np.asarray(close, dtype=np.float64)
    if prices.ndim != 2 or prices.shape[1] != 2:
        raise ValueError("expected two columns of BTC and ETH daily closes")
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("daily closes must be finite and positive")
    if len(prices) < WARMUP:
        return np.zeros(2, dtype=np.float64)
    past = prices[-1 - np.asarray(HORIZONS)]
    return 0.5 * (prices[-1] > past).mean(axis=0)


if __name__ == "__main__":
    rise = np.arange(1.0, WARMUP + 1)
    mixed = np.column_stack((rise, rise[::-1]))
    check = np.testing.assert_array_equal
    check(forecast(mixed[:-1], 19999), [0.0, 0.0])
    check(forecast(mixed, 20000), [0.5, 0.0])
    check(forecast(mixed[:, ::-1], 20000), [0.0, 0.5])
    check(forecast(np.column_stack((rise, rise)), 20000), [0.5, 0.5])
    flat = np.ones_like(mixed)
    check(forecast(flat, 20000), [0.0, 0.0])
    flat[-31, 0] = 0.9
    flat[[-91, -181, -366], 1] = 0.9
    check(forecast(flat, 20000), [0.125, 0.375])
    check(forecast(flat * [50000, 2000], 20000), [0.125, 0.375])
    print("Synthetic trend checks passed.")
