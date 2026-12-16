"""Fixed daily Extra Trees vote for an expanding BTC/ETH spot simulation.

The input ends immediately before the UTC midnight identified by day. No
portfolio-level volatility scaling, drawdown control, or order execution here.
"""

from __future__ import annotations

import hashlib
import operator

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

_WARMUP = 450
_PERIOD = 28
_LAGS = (3, 7, 21, 63, 126)
_HORIZON = 14
_SMOOTH = 5
# One cached fit. No reference to the caller's mutable price array is retained.
_cache: tuple[tuple[int, int, bytes], ExtraTreesRegressor] | None = None


def _features(log_price: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A row for each decision date and each asset, with its peer as context."""
    moves = [log_price[t] - log_price[t - n] for n in _LAGS]
    relative = [r - r[:, ::-1] for r in moves[2:4]]
    # Recent trend acceleration, comparing weekly rates on two horizons.
    acceleration = moves[1] - moves[2] / 3
    return np.stack([*moves, *relative, acceleration], axis=2).reshape(-1, 8)


def _model(close: np.ndarray, day: int) -> ExtraTreesRegressor:
    global _cache
    # Refits are on UTC days divisible by 28, independent of invocation order.
    boundary = day - day % _PERIOD
    origin = day - len(close)
    cut = boundary - origin
    # At the refit skip the most recent close and one additional day for
    # embargo. Even the final training target ends before the embargo.
    training = close[: cut - 2]
    key = (origin, boundary, hashlib.sha256(training).digest())
    previous = _cache
    if previous is not None and previous[0] == key:
        return previous[1]

    p = np.log(training)
    # A vote following close t earns a target from t+1 through t+15.
    t = np.arange(max(_LAGS), len(p) - 1 - _HORIZON)
    x = _features(p, t)
    y = (p[t + 1 + _HORIZON] - p[t + 1]).ravel()
    tree = ExtraTreesRegressor(
        n_estimators=32,
        max_depth=5,
        max_features=0.5,
        min_samples_leaf=36,
        random_state=1947,
        n_jobs=1,
    ).fit(x, y)
    _cache = (key, tree)
    return tree


def forecast(close: np.ndarray, day: int) -> np.ndarray:
    """Return BTC and ETH target weights for the exclusive UTC day boundary.

    A positive five-day mean forecast admits an asset. Split capital equally
    between admitted assets, or hold cash if neither has a positive forecast.
    """
    day = operator.index(day)
    x = np.ascontiguousarray(close, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Expected finite positive daily BTC and ETH closing prices")
    if len(x) - day % _PERIOD < _WARMUP:
        return np.zeros(2, dtype=float)

    tree = _model(x, day)
    # Score the five most recent feature rows using only the currently
    # available model. They generate one vote for the present decision.
    tail = np.log(x[-(max(_LAGS) + _SMOOTH) :])
    samples = _features(tail, np.arange(max(_LAGS), len(tail)))
    edge = tree.predict(samples).reshape(_SMOOTH, 2).mean(axis=0)
    weights = (edge > 0).astype(float)
    return weights / max(1.0, weights.sum())


if __name__ == "__main__":
    from time import perf_counter

    prices = np.exp(np.random.default_rng(19).normal(0, 0.025, (3200, 2)).cumsum(0))
    day0 = 16800
    assert not forecast(prices[:449], day0 + 449).any()
    sample = prices[:560].copy()
    expected = forecast(sample, day0 + 560)
    first_fit = _cache
    assert first_fit is not None
    forecast(prices[:561], day0 + 561)
    assert _cache is first_fit
    sample[220, 0] *= 1.22
    revised = forecast(sample, day0 + 560)
    assert _cache is not first_fit
    np.testing.assert_array_equal(forecast(prices[:560], day0 + 560), expected)
    np.testing.assert_array_equal(forecast(sample, day0 + 560), revised)
    start = perf_counter()
    w = np.array([forecast(prices[:n], day0 + n) for n in range(500, 3200)])
    assert w.shape == (2700, 2) and (w >= 0).all() and (w.sum(axis=1) <= 1).all()
    print(f"Synthetic replay passed, 2700 decisions in {perf_counter() - start:.2f}s")
