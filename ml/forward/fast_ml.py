"""One fixed long-only, four-hour ridge classifier for BTC and ETH trends.

The input begins at the four-hour UTC ordinal 'origin'. Row i is the target
after observing close i. Only the caller can act on that target.
"""

from __future__ import annotations

import operator

import numpy as np

_DAY = 6
_LAGS = (3 * _DAY, 14 * _DAY, 56 * _DAY)
_HORIZON = 14 * _DAY
_EMBARGO = _DAY
_REFIT = 28 * _DAY
_WARMUP = 365 * _DAY
_WINDOW = 3 * 365 * _DAY
_SMOOTH = _DAY
_BAND = 0.05

# Fixed weak trend prior, with a neutral intercept. Count one year of
# overlapping two-asset labels as the prior sample size.
_PRIOR = np.array([0.0, 1 / 12, 1 / 12, 1 / 12])
_RIDGE = 2 * 365 * _DAY


def _features(p: np.ndarray) -> np.ndarray:
    """Three dimensionless momentum signals per asset, plus an intercept."""
    x = np.zeros((len(p), 2, 4))
    x[:, :, 0] = 1.0
    variance = np.vstack((np.zeros((1, 2)), np.cumsum(np.diff(p, axis=0) ** 2, axis=0)))
    for j, lag in enumerate(_LAGS, 1):
        scale = np.sqrt(np.maximum(variance[lag:] - variance[:-lag], 1e-16))
        x[lag:, :, j] = np.clip((p[lag:] - p[:-lag]) / scale, -3.0, 3.0)
    return x


def _fit(p: np.ndarray, x: np.ndarray, boundary: int) -> np.ndarray:
    """Fit a shared linear decision score to +/-1 targets on matured history."""
    # A label for close t starts at t+1 and ends at t+1+H. The most
    # recent such endpoint is at least a complete day before the refit.
    end = boundary - _EMBARGO - _HORIZON
    start = max(max(_LAGS), end - _WINDOW)
    rows = x[start:end].reshape(-1, 4)
    entry = p[start + 1 : end + 1]
    exit_ = p[start + 1 + _HORIZON : end + 1 + _HORIZON]
    target = np.where(exit_ > entry, 1.0, -1.0).ravel()
    gram = np.einsum("ni,nj->ij", rows, rows, optimize=False)
    rhs = np.einsum("ni,n->i", rows, target, optimize=False)
    return np.linalg.solve(gram + _RIDGE * np.eye(4), rhs + _RIDGE * _PRIOR)


def targets(close: np.ndarray, origin: int) -> np.ndarray:
    """Vote in on a positive margin, hold through noise, and split equally."""
    origin = operator.index(origin)
    prices = np.asarray(close, dtype=np.float64)
    if (
        prices.ndim != 2
        or prices.shape[1] != 2
        or not np.isfinite(prices).all()
        or np.any(prices <= 0)
    ):
        raise ValueError("Expected finite, positive four-hour BTC and ETH closes")
    n = len(prices)
    first = _WARMUP - 1
    first += (-(origin + first)) % _REFIT
    if n <= first:
        return np.zeros_like(prices)
    p = np.log(prices)
    x = _features(p)
    score = np.zeros_like(p)
    for boundary in range(first, n, _REFIT):
        model = _fit(p, x, boundary)
        block = slice(boundary, boundary + _REFIT)
        score[block] = np.einsum("tki,i->tk", x[block], model, optimize=False)

    # Six fully predicted bars per signal. Each subsequent change requires
    # clearing the opposite side of the band, reducing flips near zero.
    total = np.vstack((np.zeros((1, 2)), np.cumsum(score, axis=0)))
    mean = np.zeros_like(score)
    mean[_SMOOTH - 1 :] = (total[_SMOOTH:] - total[:-_SMOOTH]) / _SMOOTH
    mean[: first + _SMOOTH - 1] = 0.0
    t = np.arange(1, n + 1)[:, None]
    enter = np.maximum.accumulate(np.where(mean > _BAND, t, 0), axis=0)
    leave = np.maximum.accumulate(np.where(mean < -_BAND, t, 0), axis=0)
    active = (enter > leave).astype(float)
    return active / np.maximum(1, active.sum(axis=1, keepdims=True))


if __name__ == "__main__":
    from time import perf_counter

    origin = 103257
    prices = np.exp(
        np.random.default_rng(837).normal(0, 0.012, (20000, 2)).cumsum(axis=0)
    )
    start_time = perf_counter()
    w = targets(prices, origin)
    elapsed = perf_counter() - start_time
    assert w.shape == prices.shape and not w[:_WARMUP].any()
    assert (w >= 0).all() and (w.sum(axis=1) <= 1).all()
    np.testing.assert_array_equal(w, targets(prices.copy(), origin))
    for stop in (0, _WARMUP, 2679, 8041, 19377):
        np.testing.assert_array_equal(w[:stop], targets(prices[:stop], origin))
    # Moving every observation inside the embargo must leave the fit unchanged.
    p = np.log(prices)
    changed = p.copy()
    changed[5001 - _EMBARGO :] += 1.0
    np.testing.assert_array_equal(
        _fit(p, _features(p), 5000), _fit(changed, _features(changed), 5000)
    )
    trend = np.exp(np.arange(3000)[:, None] * np.array([[0.001, -0.001]]))
    np.testing.assert_array_equal(targets(trend, origin)[-1], [1.0, 0.0])
    print(f"Synthetic causal checks passed. 20,000 bars in {elapsed:.3f}s.")
