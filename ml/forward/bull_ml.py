"""Fixed expanding-window vote on positive 28-day returns after assumed costs.

A single pooled L2 logistic regression shares coefficients between BTC and ETH.
Only complete daily closes available by the supplied UTC boundary are accepted.
"""

from __future__ import annotations

import hashlib
import operator

import numpy as np
from sklearn.linear_model import LogisticRegression

_WARMUP = 450
_PERIOD = 28
_HORIZON = 28
_LAGS = (7, 28, 84)
_FEE = 0.001
_SLIP = 0.0002
# Round-trip log gain needed to cover the assumed fee and slippage on each side.
_HURDLE = np.log((1 + _FEE) * (1 + _SLIP) / ((1 - _FEE) * (1 - _SLIP)))
# Downweight the overlapping windows and the two concurrent asset observations.
_C = 1.0 / (2 * _HORIZON)
_cache: tuple[tuple[int, int, bytes], np.ndarray, float] | None = None


def _features(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    moves = [p[t] - p[t - h] for h in _LAGS]
    relative = moves[1] - moves[1][:, ::-1]
    return np.stack([*moves, relative], axis=-1).reshape(-1, 4)


def _labels(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    # Observe features through close t. Measure from the following close.
    return (p[t + 1 + _HORIZON] - p[t + 1] > _HURDLE).ravel()


def _fit(close: np.ndarray, day: int) -> tuple[np.ndarray, float]:
    global _cache
    boundary = day - day % _PERIOD
    origin = day - len(close)
    # Withhold the last close and an extra full day for embargo at each refit.
    history = close[: boundary - origin - 2]
    key = (origin, boundary, hashlib.sha256(history).digest())
    previous = _cache
    if previous is not None and previous[0] == key:
        return previous[1], previous[2]

    p = np.log(history)
    t = np.arange(max(_LAGS), len(p) - 1 - _HORIZON)
    x = _features(p, t)
    y = _labels(p, t)
    if np.all(y == y[0]):
        # Logistic fitting requires two classes. Use constant smoothed log odds
        # until a refit has seen both outcomes.
        coef = np.zeros(x.shape[1])
        bias = float(np.log((1 + y.sum()) / (1 + (~y).sum())))
    else:
        centre = x.mean(axis=0)
        scale = x.std(axis=0).clip(min=1e-8)
        model = LogisticRegression(
            C=_C, penalty="l2", solver="liblinear", max_iter=200, random_state=1947
        ).fit((x - centre) / scale, y)
        # Fold training-only standardisation into the cached coefficient vector.
        coef = model.coef_[0] / scale
        bias = float(model.intercept_[0] - np.sum(centre * coef))
    _cache = (key, coef, bias)
    return coef, bias


def forecast(close: np.ndarray, day: int) -> np.ndarray:
    """Equal shares for assets with probability strictly above 50%, else cash.

    The integer day counts UTC days since the epoch, exclusive of the input.
    Refits occur at boundaries divisible by 28 after at least 450 closes.
    """
    day = operator.index(day)
    x = np.ascontiguousarray(close, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Expected finite positive daily BTC and ETH closing prices")
    if len(x) - day % _PERIOD < _WARMUP:
        return np.zeros(2)
    coef, bias = _fit(x, day)
    tail = np.log(x[-(max(_LAGS) + 1) :])
    features = _features(tail, np.array([max(_LAGS)]))
    # A positive logit is equivalent to a probability strictly above one half.
    vote = (np.sum(features * coef, axis=1) + bias > 0).astype(float)
    return vote / max(1.0, vote.sum())


if __name__ == "__main__":
    start = 16800
    # Distinguish gross gains below and above round-trip costs.
    example = np.zeros((30, 2))
    example[-1] = [0.001, 0.004]
    np.testing.assert_array_equal(_labels(example, np.array([0])), [False, True])

    trend = np.exp(np.arange(560)[:, None] * np.array([[0.001, 0.001]]))
    assert not forecast(trend[:449], start + 449).any()
    np.testing.assert_array_equal(forecast(trend, start + 560), [0.5, 0.5])
    np.testing.assert_array_equal(forecast(1 / trend, start + 560), [0.0, 0.0])

    prices = np.exp(np.random.default_rng(9).normal(0, 0.02, (600, 2)).cumsum(axis=0))
    initial = forecast(prices[:560], start + 560)
    original = _cache
    assert original is not None
    revised = prices.copy()
    revised[558:560] *= 1.1
    forecast(revised[:587], start + 587)
    assert _cache is original
    revised[200, 0] *= 1.2
    forecast(revised[:587], start + 587)
    assert _cache is not original
    np.testing.assert_array_equal(forecast(prices[:560], start + 560), initial)
    prior = _cache
    output = forecast(prices[:588], start + 588)
    assert _cache is not prior and output.shape == (2,)
    assert (output >= 0).all() and output.sum() <= 1
    print("Synthetic logistic vote checks passed")
