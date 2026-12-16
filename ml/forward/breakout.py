"""Fixed daily 20/10 closing-price channel breakout for BTC and ETH."""

import numpy as np

ENTRY_DAYS = 20
EXIT_DAYS = 10
WARMUP = ENTRY_DAYS + 1


def forecast(close: np.ndarray, day: int) -> np.ndarray:
    """Return targets for day using only daily closes through day - 1.

    Each asset starts in cash. A close above its preceding 20 closes enters
    or re-enters. A close below its preceding 10 closes exits. All other
    closes, including ties, retain the prior decision. Split the budget
    equally among active assets and hold cash when neither is active.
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

    # Each test close follows the last observation in its channel.
    prior = np.lib.stride_tricks.sliding_window_view(prices[:-1], ENTRY_DAYS, axis=0)
    observed = prices[ENTRY_DAYS:]
    enters = observed > prior.max(axis=-1)
    exits = observed < prior[:, :, -EXIT_DAYS:].min(axis=-1)

    # The latest event fully determines exposure, even after a long quiet period.
    sequence = np.arange(1, len(observed) + 1)[:, None]
    active = (sequence * enters).max(axis=0) > (sequence * exits).max(axis=0)
    return active.astype(np.float64) / max(1, int(active.sum()))


if __name__ == "__main__":
    check = np.testing.assert_array_equal
    btc = [100.0] * 20 + [110, 100, 90] + [95] * 20 + [96]
    prices = np.column_stack((btc, np.full(len(btc), 100.0)))
    check(forecast(prices[:20], 20020), [0, 0])
    check(forecast(prices[:21], 20021), [1, 0])
    check(forecast(prices[:22], 20022), [1, 0])  # Tie at the exit boundary.
    check(forecast(prices[:23], 20023), [0, 0])
    check(forecast(prices[:-1], 20043), [0, 0])
    check(forecast(prices, 20044), [1, 0])  # Recovery clears a fresh channel.
    check(forecast(prices[:, ::-1], 20044), [0, 1])
    check(forecast(np.column_stack((btc, btc)), 20044), [0.5, 0.5])

    # Compare every prefix with an independent forward-only event loop.
    rng = np.random.default_rng(42)
    path = 100.0 + rng.integers(-2, 3, (120, 2)).cumsum(axis=0)
    active = np.zeros(2, dtype=bool)
    expected = []
    for i, price in enumerate(path):
        if i >= ENTRY_DAYS:
            active[price > path[i - ENTRY_DAYS : i].max(axis=0)] = True
            active[price < path[i - EXIT_DAYS : i].min(axis=0)] = False
        expected.append(active.astype(float) / max(1, int(active.sum())))
    for i in rng.permutation(len(path)):
        check(forecast(path[: i + 1], 20001 + i), expected[i])
    print("Synthetic breakout, recovery and causal prefix checks passed.")
