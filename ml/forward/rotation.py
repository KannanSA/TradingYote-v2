"""Fixed 12-minus-1 month dual momentum on completed UTC daily closes."""

import numpy as np


def forecast(close: np.ndarray, day: int) -> np.ndarray:
    """Return target BTC and ETH weights for the start of UTC day `day`.

    Rows end on day - 1. Rank both assets by the gain from 365 to 30
    calendar days before that final close. Hold cash unless the highest
    gain exceeds zero. Split equally on an exact positive tie.
    """
    prices = np.asarray(close, dtype=float)
    if prices.ndim != 2 or prices.shape[1] != 2:
        raise ValueError("Expected a daily matrix with BTC and ETH columns")
    if len(prices) < 400:
        return np.zeros(2)
    # Ignore the latest 30 daily returns. Calendar offsets are relative
    # to the final completed close, independent of the calendar year.
    endpoints = prices[[-366, -31]]
    if not np.all(np.isfinite(endpoints) & (endpoints > 0)):
        raise ValueError("Momentum endpoints must be finite positive closes")
    ratios = endpoints[1] / endpoints[0]
    leaders = (ratios == ratios.max()) & (ratios > 1.0)
    return leaders.astype(float) / max(1, int(leaders.sum()))


if __name__ == "__main__":
    prices = np.full((400, 2), 100.0)
    check = np.testing.assert_array_equal
    check(forecast(prices, 400), [0.0, 0.0])
    prices[-31] = [110.0, 120.0]
    check(forecast(prices[1:], 400), [0.0, 0.0])
    check(forecast(prices, 400), [0.0, 1.0])
    prices[-30:] = [200.0, 50.0]
    check(forecast(prices, 400), [0.0, 1.0])
    prices[-366] = [90.0, 100.0]
    check(forecast(prices, 400), [1.0, 0.0])
    prices[-31] = [99.0, 110.0]
    check(forecast(prices, 400), [0.5, 0.5])
    prices[-31] = [89.0, 99.0]
    check(forecast(prices, 400), [0.0, 0.0])
    print("Synthetic dual momentum checks passed.")
