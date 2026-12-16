"""Fixed annual review of a paired forward simulation.

Each review uses the committed account history through its own checkpoint.
The launch stub affects total gain and drawdown, but contributes no full
daily observation to inference, quarter comparisons or decision coverage.
"""

from __future__ import annotations

import operator

import numpy as np

_DRAWS = 20_000
_BLOCK = 28
_SEED = 42701
_YEAR = 365
_QUARTERS = (91, 91, 91, 92)


def _lower_bounds(excess: np.ndarray, order: int) -> np.ndarray:
    """One-sided percentile bounds for the paired daily mean log excess.

    Resample common calendar blocks for both arms. Wrap around the end of
    observed history and truncate the last block so each draw has exactly
    the original number of days. Prefix sums avoid building resampled paths.
    """
    n = len(excess)
    whole, tail = divmod(n, _BLOCK)
    wrapped = np.concatenate((excess, excess[: _BLOCK - 1]), axis=0)
    prefix = np.vstack((np.zeros((1, 2)), np.cumsum(wrapped, axis=0)))
    sums = prefix[_BLOCK:] - prefix[:-_BLOCK]
    rng = np.random.default_rng(_SEED)
    sample = np.empty((_DRAWS, 2))
    for offset in range(0, _DRAWS, 256):
        out = sample[offset : offset + 256]
        starts = rng.integers(0, n, size=(len(out), whole + int(tail > 0)))
        out[:] = sums[starts[:, :whole]].sum(axis=1)
        if tail:
            last = starts[:, whole]
            out += prefix[last + tail] - prefix[last]
    sample.partition(order - 1, axis=0)
    return sample[order - 1] / n


def review(equity: np.ndarray, dd: np.ndarray, missed: int) -> dict | None:
    """Review at 365-full-day anniversaries. Axes are time, cost arm, account.

    Arm order is base, stress. Account order is strategy, hold. Row zero
    is opening capital, row one is the end of the partial launch day.
    """
    days = len(equity) - 2
    if days <= 0 or days % _YEAR:
        return None
    e = np.asarray(equity, dtype=np.float64)
    d = np.asarray(dd, dtype=np.float64)
    missed = operator.index(missed)
    if e.shape != (days + 2, 2, 2) or d.shape != (2, 2):
        raise ValueError(
            "Expected paired account paths and drawdowns for both cost arms"
        )
    if not np.isfinite(e).all() or np.any(e <= 0):
        raise ValueError("All account values must be finite and strictly positive")
    if not np.isfinite(d).all() or np.any(d < 0) or np.any(d > 1):
        raise ValueError("Drawdowns must be nonnegative fractions through one")
    if not 0 <= missed <= days:
        raise ValueError("Missed decisions must count full days only")

    year = days // _YEAR
    # Allocate the 5% error budget over two cost arms and all future reviews.
    # The conservative order statistic never interpolates into an unresolved tail.
    alpha = 0.05 / (2 * year * (year + 1))
    order = int(np.floor((_DRAWS + 1) * alpha))
    lower = None
    if order >= 1:
        changes = np.diff(np.log(e[1:]), axis=0)
        lower = _lower_bounds(changes[:, :, 0] - changes[:, :, 1], order)

    endpoints = 1 + np.r_[0, np.cumsum(np.tile(_QUARTERS, year))]
    quarters = e[endpoints[1:]] / e[endpoints[:-1]] - 1
    wins = np.sum(quarters[:, :, 0] > quarters[:, :, 1], axis=0)
    including = e[-1] / e[0] - 1
    excluding = e[-1] / e[1] - 1
    # Preserve the finer-grained drawdown supplied by the simulator. Also
    # guard against an understated value at a recorded account observation.
    daily_dd = (1 - e / np.maximum.accumulate(e, axis=0)).max(axis=0)
    worst = np.maximum(d, daily_dd)
    covered = 20 * missed <= days
    out = {
        "year": year,
        "full_days": days,
        "missed": missed,
        "coverage": 1 - missed / days,
        "coverage_ok": covered,
        "quarters": 4 * year,
        "alpha": alpha,
        "block_days": _BLOCK,
        "draws": _DRAWS,
        "seed": _SEED,
        "lower_order": order,
        "resolved": order >= 1,
    }
    for j, arm in enumerate(("base", "stress")):
        bound = None if lower is None else float(lower[j])
        gain = including[j, 0] > max(0.0, including[j, 1])
        gain_full_days = excluding[j, 0] > max(0.0, excluding[j, 1])
        out[arm] = {
            "net": float(including[j, 0]),
            "hold_net": float(including[j, 1]),
            "net_ex_stub": float(excluding[j, 0]),
            "hold_net_ex_stub": float(excluding[j, 1]),
            "max_dd": float(worst[j, 0]),
            "hold_max_dd": float(worst[j, 1]),
            "quarter_wins": int(wins[j]),
            "mean_log_excess_lower": bound,
            "passed": bool(
                gain
                and gain_full_days
                and worst[j, 0] < 0.25
                and wins[j] >= 3 * year
                and bound is not None
                and bound > 0
            ),
        }
    out["passed"] = covered and out["base"]["passed"] and out["stress"]["passed"]
    return out


if __name__ == "__main__":
    import json

    def synthetic(days):
        accounts = np.full((days + 2, 2, 2), 641.25)
        accounts[2:, :, 0] *= np.exp(np.arange(1, days + 1)[:, None] * 0.0005)
        return accounts

    x = synthetic(365)
    d = np.zeros((2, 2))
    assert review(x[:-1], d, 0) is None and review(x[:2], d, 0) is None
    result = review(x, d, 18)
    assert result["passed"] and result["base"]["quarter_wins"] == 4
    assert np.isclose(result["stress"]["mean_log_excess_lower"], 0.0005)
    json.dumps(result, allow_nan=False)
    assert not review(x, d, 19)["passed"]
    assert not review(x, np.array([[0, 0], [0.25, 0]]), 0)["passed"]
    for level in (0.80, 1.20):
        altered = x.copy()
        if level < 1:
            altered[1:, 1, 0] *= level
        else:
            altered[1:, 1, 0] = level * 641.25
        assert not review(altered, d, 0)["passed"]
    for ties in (1, 2):
        altered = x.copy()
        altered[1 : 2 + 91 * ties, 0, 0] = 641.25
        sample = review(altered, d, 0)
        assert sample["base"]["quarter_wins"] == 4 - ties
        assert sample["passed"] == (ties == 1)
    # Three isolated positive jumps can leave a zero lower bound despite
    # a positive overall return and three quarterly wins.
    sparse = x.copy()
    jumps = np.zeros(365)
    jumps[[1, 92, 183]] = 0.01
    sparse[2:, 1, 0] = 641.25 * np.exp(jumps.cumsum())
    weak = review(sparse, d, 0)
    assert weak["stress"]["quarter_wins"] == 3
    assert weak["stress"]["mean_log_excess_lower"] <= 0 and not weak["passed"]
    assert review(synthetic(730), d, 0)["year"] == 2
    unresolved = review(synthetic(22 * 365), d, 0)
    assert not unresolved["passed"] and not unresolved["resolved"]
    print("Synthetic forward review checks passed")
