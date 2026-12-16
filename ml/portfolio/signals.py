"""Strictly causal multi-sleeve 4-hour spot signal engine for BTCUSDT & ETHUSDT.

Pure NumPy implementation that works identically on historical multi-year arrays
(loaded from ``work/study/*.summary.npz``) and live 4-hour Binance kline buffers.

Causality contract:
- Every output row ``target[t]`` depends strictly on completed bar indices ``<= t``.
- Rolling breakout channels use strictly prior windows ``[t - W, t - 1]``.
- When simulating bar ``t`` open execution, shift targets by 1 bar via
  ``align_for_replay(target)`` so bar ``t`` trades on information from bars ``<= t - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SYMBOLS: tuple[str, str] = ("BTCUSDT", "ETHUSDT")
SYMBOL_TO_KEY: dict[str, str] = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}

BARS_PER_DAY: int = 6
BARS_PER_YEAR: int = 365 * BARS_PER_DAY  # 2190
WARMUP_BARS: int = 540  # 90 days of 4h bars
BAR_MS: int = 4 * 3600 * 1000  # 14,400,000 ms
START_MS: int = 1502928000000  # 2017-08-17T00:00:00Z

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(os.environ.get("YOTE_STUDY", ROOT / "work/study"))


@dataclass(frozen=True)
class ProfileSpec:
    """Named risk profile controlling vol targeting, exposure caps, and DD guardrails."""

    name: str
    label: str
    description: str
    target_vol: float  # Annualized portfolio target volatility (decimal, e.g. 0.24 = 24%)
    max_gross: float  # Maximum total directional spot weight (<= 1.0)
    max_single_asset: float  # Maximum single-asset spot weight
    sleeve_weights: tuple[float, float, float]  # (trend, rotation, rebound)
    crash_vol_ratio: float  # Fast/slow vol ratio threshold for crash brake
    dd_soft: float  # Running drawdown where linear de-risking starts
    dd_hard: float  # Running drawdown where floor scale is reached
    dd_floor: float  # Minimum scale factor under hard drawdown
    rebalance_deadband: float  # Minimum per-asset or L1 weight change to trade

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "target_vol": self.target_vol,
            "max_gross": self.max_gross,
            "max_single_asset": self.max_single_asset,
            "sleeve_weights": list(self.sleeve_weights),
            "crash_vol_ratio": self.crash_vol_ratio,
            "dd_soft": self.dd_soft,
            "dd_hard": self.dd_hard,
            "dd_floor": self.dd_floor,
            "rebalance_deadband": self.rebalance_deadband,
        }


PROFILES: dict[str, ProfileSpec] = {
    "conservative": ProfileSpec(
        name="conservative",
        label="Conservative",
        description="Capital-preservation profile: 16% vol target, 65% max spot gross, tight DD brake.",
        target_vol=0.16,
        max_gross=0.65,
        max_single_asset=0.45,
        sleeve_weights=(0.50, 0.35, 0.15),
        crash_vol_ratio=2.0,
        dd_soft=0.08,
        dd_hard=0.16,
        dd_floor=0.40,
        rebalance_deadband=0.05,
    ),
    "balanced": ProfileSpec(
        name="balanced",
        label="Balanced",
        description="Core risk-adjusted profile: 24% vol target, 85% max spot gross, smooth DD control.",
        target_vol=0.24,
        max_gross=0.85,
        max_single_asset=0.60,
        sleeve_weights=(0.50, 0.35, 0.15),
        crash_vol_ratio=2.2,
        dd_soft=0.12,
        dd_hard=0.22,
        dd_floor=0.45,
        rebalance_deadband=0.04,
    ),
    "growth": ProfileSpec(
        name="growth",
        label="Growth",
        description="Higher-conviction profile: 34% vol target, 100% max spot gross, wider DD tolerance.",
        target_vol=0.34,
        max_gross=1.00,
        max_single_asset=0.75,
        sleeve_weights=(0.50, 0.35, 0.15),
        crash_vol_ratio=2.5,
        dd_soft=0.15,
        dd_hard=0.26,
        dd_floor=0.50,
        rebalance_deadband=0.04,
    ),
}


def get_profile(profile: str | ProfileSpec) -> ProfileSpec:
    if isinstance(profile, ProfileSpec):
        return profile
    key = str(profile).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {tuple(PROFILES)}")
    return PROFILES[key]


@dataclass(frozen=True)
class MarketBars:
    """Canonical unshifted 4-hour OHLCV + taker-buy bars for (BTCUSDT, ETHUSDT)."""

    open: np.ndarray  # (T, 2) float64
    high: np.ndarray  # (T, 2) float64
    low: np.ndarray  # (T, 2) float64
    close: np.ndarray  # (T, 2) float64
    volume: np.ndarray  # (T, 2) float64
    taker_buy: np.ndarray  # (T, 2) float64
    valid: np.ndarray  # (T, 2) bool
    open_time_ms: np.ndarray  # (T,) int64

    @property
    def n_bars(self) -> int:
        return int(self.close.shape[0])


def load_bars_from_summary(data_dir: Path | str | None = None) -> MarketBars:
    """Load canonical unshifted 4h bars directly from ``work/study/*.summary.npz``."""
    base = Path(data_dir) if data_dir is not None else STUDY_DIR
    records: list[dict[str, np.ndarray]] = []
    for sym in SYMBOLS:
        path = base / f"{sym}.summary.npz"
        with np.load(path) as z:
            records.append({k: z[k].reshape(-1, 4) for k in z.files})

    n = records[0]["c"].shape[0]
    if records[1]["c"].shape[0] != n:
        raise ValueError("BTCUSDT and ETHUSDT summary lengths do not match")

    open_ = np.column_stack([r["o"][:, 0] for r in records]).astype(np.float64)
    high = np.column_stack([r["h"].max(axis=1) for r in records]).astype(np.float64)
    low = np.column_stack([r["l"].min(axis=1) for r in records]).astype(np.float64)
    close = np.column_stack([r["c"][:, 3] for r in records]).astype(np.float64)
    volume = np.column_stack([r["vol"].sum(axis=1) for r in records]).astype(np.float64)
    taker_buy = np.column_stack([r["buy"].sum(axis=1) for r in records]).astype(np.float64)
    ok = np.column_stack([r["ok"].all(axis=1) for r in records])

    finite = (
        np.isfinite(open_)
        & np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(close)
        & np.isfinite(volume)
        & np.isfinite(taker_buy)
    )
    valid = ok & finite & (low > 0.0) & (close > 0.0) & (volume > 0.0)
    open_time_ms = START_MS + np.arange(n, dtype=np.int64) * BAR_MS

    return MarketBars(
        open=np.where(valid, open_, np.nan),
        high=np.where(valid, high, np.nan),
        low=np.where(valid, low, np.nan),
        close=np.where(valid, close, np.nan),
        volume=np.where(valid, volume, np.nan),
        taker_buy=np.where(valid, taker_buy, np.nan),
        valid=valid,
        open_time_ms=open_time_ms,
    )


def load_bars_from_klines(
    btc_klines: list[list[Any]],
    eth_klines: list[list[Any]],
    now_ms: int | None = None,
) -> MarketBars:
    """Parse Binance ``GET /api/v3/klines?interval=4h`` arrays into aligned ``MarketBars``.

    Drops any incomplete live bar whose ``close_time_ms >= now_ms``.
    """
    cutoff = int(time.time() * 1000) if now_ms is None else int(now_ms)

    def _parse(rows: list[list[Any]]) -> dict[int, tuple[float, float, float, float, float, float]]:
        out: dict[int, tuple[float, float, float, float, float, float]] = {}
        for k in rows:
            open_ms = int(k[0])
            close_ms = int(k[6])
            if close_ms >= cutoff:
                continue
            o, h, l, c, v, tb = (
                float(k[1]),
                float(k[2]),
                float(k[3]),
                float(k[4]),
                float(k[5]),
                float(k[9]),
            )
            bucket = (open_ms // BAR_MS) * BAR_MS
            if all(np.isfinite(x) for x in (o, h, l, c, v, tb)) and l > 0.0 and c > 0.0 and v > 0.0:
                out[bucket] = (o, h, l, c, v, tb)
        return out

    parsed = [_parse(btc_klines), _parse(eth_klines)]
    all_ts = sorted(set(parsed[0].keys()) | set(parsed[1].keys()))
    if not all_ts:
        empty_f = np.empty((0, 2), dtype=np.float64)
        empty_b = np.empty((0, 2), dtype=bool)
        return MarketBars(
            open=empty_f,
            high=empty_f,
            low=empty_f,
            close=empty_f,
            volume=empty_f,
            taker_buy=empty_f,
            valid=empty_b,
            open_time_ms=np.empty((0,), dtype=np.int64),
        )

    grid = np.arange(all_ts[0], all_ts[-1] + BAR_MS, BAR_MS, dtype=np.int64)
    n = len(grid)
    open_ = np.full((n, 2), np.nan, dtype=np.float64)
    high = np.full((n, 2), np.nan, dtype=np.float64)
    low = np.full((n, 2), np.nan, dtype=np.float64)
    close = np.full((n, 2), np.nan, dtype=np.float64)
    volume = np.full((n, 2), np.nan, dtype=np.float64)
    taker_buy = np.full((n, 2), np.nan, dtype=np.float64)
    valid = np.zeros((n, 2), dtype=bool)

    idx_map = {int(ts): i for i, ts in enumerate(grid)}
    for j in (0, 1):
        for ts, (o, h, l, c, v, tb) in parsed[j].items():
            i = idx_map[ts]
            open_[i, j] = o
            high[i, j] = h
            low[i, j] = l
            close[i, j] = c
            volume[i, j] = v
            taker_buy[i, j] = tb
            valid[i, j] = True

    return MarketBars(
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        taker_buy=taker_buy,
        valid=valid,
        open_time_ms=grid,
    )


def align_for_replay(target_after_close: np.ndarray) -> np.ndarray:
    """Shift post-close target weights by 1 bar for bar-open execution replay.

    ``w_exec[0] = 0`` and ``w_exec[t] = target_after_close[t - 1]`` for ``t >= 1``.
    """
    arr = np.asarray(target_after_close, dtype=np.float64)
    out = np.zeros_like(arr)
    if len(arr) > 1:
        out[1:] = arr[:-1]
    return out


# ---------------------------------------------------------------------------
# Strictly Causal Mathematical Primitives
# ---------------------------------------------------------------------------


def ffill_2d(x: np.ndarray) -> np.ndarray:
    """Strictly causal forward fill along axis 0 for 2D arrays."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    n, m = x.shape
    if n == 0:
        return x[:, 0] if squeeze else x.copy()
    idx = np.where(np.isfinite(x), np.arange(n)[:, None], -1)
    k = np.maximum.accumulate(idx, axis=0)
    out = np.where(k >= 0, x[np.maximum(k, 0), np.arange(m)], np.nan)
    return out[:, 0] if squeeze else out


def causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """NaN-safe strictly causal EMA (alpha = 2 / (span + 1)).

    Initializes at the first finite observation and freezes state across NaNs.
    Supports both 1D ``(T,)`` and 2D ``(T, C)`` inputs.
    """
    arr = np.asarray(x, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    n, c = arr.shape
    out = np.full((n, c), np.nan, dtype=np.float64)
    if n == 0:
        return out[:, 0] if squeeze else out

    alpha = 2.0 / (float(span) + 1.0)
    one_minus = 1.0 - alpha

    for j in range(c):
        col = arr[:, j]
        res = out[:, j]
        state = np.nan
        started = False
        for t in range(n):
            val = col[t]
            if np.isfinite(val):
                if not started:
                    state = val
                    started = True
                else:
                    state = alpha * val + one_minus * state
            if started:
                res[t] = state

    return out[:, 0] if squeeze else out


def causal_latch(enter: np.ndarray, exit_cond: np.ndarray) -> np.ndarray:
    """Strictly causal hysteretic latch (0/1). Exit overrides entry on ties; starts at 0."""
    ent = np.asarray(enter, dtype=bool)
    ext = np.asarray(exit_cond, dtype=bool)
    squeeze = ent.ndim == 1
    if squeeze:
        ent = ent[:, None]
        ext = ext[:, None]
    n, c = ent.shape
    out = np.zeros((n, c), dtype=np.float64)
    if n == 0:
        return out[:, 0] if squeeze else out

    for j in range(c):
        state = 0.0
        for t in range(n):
            if t == 0 or ext[t, j]:
                state = 0.0
            elif ent[t, j]:
                state = 1.0
            out[t, j] = state

    return out[:, 0] if squeeze else out


def prior_rolling_extrema(
    x: np.ndarray, window: int, *, mode: str = "max", min_periods: int | None = None
) -> np.ndarray:
    """Compute strictly prior rolling max or min over ``[t - window, t - 1]``.

    Bar ``t`` is NEVER included in the extrema at index ``t``.
    Returns ``NaN`` when fewer than ``min_periods`` finite observations exist in the window.
    """
    arr = np.asarray(x, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    n, c = arr.shape
    out = np.full((n, c), np.nan, dtype=np.float64)
    if n == 0 or window <= 0:
        return out[:, 0] if squeeze else out

    req = min_periods if min_periods is not None else max(6, min(window, window // 3))

    # Shift strictly by 1 bar so index t sees [t-window .. t-1]
    prev = np.full((n, c), np.nan, dtype=np.float64)
    if n > 1:
        prev[1:] = arr[:-1]

    finite = np.isfinite(prev)
    pad_val = -np.inf if mode == "max" else np.inf
    clean = np.where(finite, prev, pad_val)

    # Pad top with (window - 1) sentinel rows
    padded = np.vstack([np.full((window - 1, c), pad_val, dtype=np.float64), clean])
    win_view = sliding_window_view(padded, window_shape=window, axis=0)  # (n, c, window)
    ext = win_view.max(axis=2) if mode == "max" else win_view.min(axis=2)

    # Count finite observations in each window causally via cumsum
    cs = np.vstack([np.zeros((1, c), dtype=np.int64), np.cumsum(finite.astype(np.int64), axis=0)])
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - window + 1)
    counts = cs[idx + 1] - cs[lo]

    out = np.where(counts >= req, ext, np.nan)
    return out[:, 0] if squeeze else out


def _asymmetric_smooth(raw: np.ndarray, recovery_span: int = 18) -> np.ndarray:
    """Drop immediately on crash shock; recover smoothly with EMA to prevent whipsaw."""
    n = len(raw)
    out = np.ones(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (float(recovery_span) + 1.0)
    state = 1.0
    for t in range(n):
        v = float(raw[t]) if np.isfinite(raw[t]) else 1.0
        if v < state:
            state = v
        else:
            state = alpha * v + (1.0 - alpha) * state
        out[t] = state
    return out


# ---------------------------------------------------------------------------
# Main Multi-Sleeve Signal Engine
# ---------------------------------------------------------------------------


def compute_signals(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    buy_volume: np.ndarray,
    valid: np.ndarray,
    profile: str | ProfileSpec = "balanced",
    *,
    return_details: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute strictly causal 4-hour spot target weights for ``[BTCUSDT, ETHUSDT]``.

    Parameters
    ----------
    close, high, low, volume, buy_volume : np.ndarray
        Arrays of shape ``(N, 2)`` (col 0 = BTCUSDT, col 1 = ETHUSDT), unshifted.
    valid : np.ndarray
        Boolean validity mask of shape ``(N, 2)``.
    profile : str | ProfileSpec
        One of ``"conservative"``, ``"balanced"``, ``"growth"``, or a ``ProfileSpec``.
    return_details : bool
        If True, attaches per-bar auxiliary series (``sleeve_trend``,
        ``sleeve_rotation``, ``sleeve_rebound``, ``vol_scalar``, ``crash_scalar``,
        ``realized_vol_ann``) under ``diagnostics["series"]``.

    Returns
    -------
    weights : np.ndarray
        Target post-close spot weights of shape ``(N, 2)``, non-negative,
        with ``weights.sum(axis=1) <= profile.max_gross <= 1.0``.
    diagnostics : dict[str, Any]
        Latest-bar regime and per-sleeve diagnostics formatted for UI & live bot.
    """
    spec = get_profile(profile)

    c_arr = np.asarray(close, dtype=np.float64)
    h_arr = np.asarray(high, dtype=np.float64)
    l_arr = np.asarray(low, dtype=np.float64)
    v_arr = np.asarray(volume, dtype=np.float64)
    b_arr = np.asarray(buy_volume, dtype=np.float64)
    val_arr = np.asarray(valid, dtype=bool)

    if c_arr.ndim != 2 or c_arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) close array, got {c_arr.shape}")
    n = c_arr.shape[0]
    for name, arr in (
        ("high", h_arr),
        ("low", l_arr),
        ("volume", v_arr),
        ("buy_volume", b_arr),
        ("valid", val_arr),
    ):
        if arr.shape != (n, 2):
            raise ValueError(f"Array {name!r} shape {arr.shape} != {(n, 2)}")

    if n == 0:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, _empty_diagnostics(spec)

    # 1. Causal log prices, returns, and order-flow imbalance
    good_close = val_arr & np.isfinite(c_arr) & (c_arr > 0.0)
    c_clean = np.where(good_close, c_arr, np.nan)
    c_ff = ffill_2d(c_clean)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(np.isfinite(c_ff) & (c_ff > 0.0), np.log(c_ff), np.nan)

    r = np.zeros((n, 2), dtype=np.float64)
    if n > 1:
        both_ok = good_close[1:] & good_close[:-1] & np.isfinite(p[1:]) & np.isfinite(p[:-1])
        r[1:] = np.where(both_ok, p[1:] - p[:-1], 0.0)
        # Guard against impossible extreme corrupted ticks
        r = np.clip(r, -0.60, 0.60)

    # Market equal-weight log price & return
    m = 0.5 * (p[:, 0] + p[:, 1])
    rm = 0.5 * (r[:, 0] + r[:, 1])

    # Order-flow imbalance f in [-1, 1]
    good_flow = val_arr & np.isfinite(v_arr) & np.isfinite(b_arr) & (v_arr > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        flow = np.where(good_flow, np.clip(2.0 * b_arr / v_arr - 1.0, -1.0, 1.0), np.nan)

    # 2. Dual-horizon conservative causal covariance & volatility (7d fast, 21d slow)
    r00 = r[:, 0] * r[:, 0]
    r11 = r[:, 1] * r[:, 1]
    r01 = r[:, 0] * r[:, 1]

    s00_f = causal_ema(r00, 42)
    s11_f = causal_ema(r11, 42)
    s01_f = causal_ema(r01, 42)

    s00_s = causal_ema(r00, 126)
    s11_s = causal_ema(r11, 126)
    s01_s = causal_ema(r01, 126)

    sig_fast = np.column_stack(
        [np.sqrt(np.maximum(s00_f, 0.0) * BARS_PER_YEAR), np.sqrt(np.maximum(s11_f, 0.0) * BARS_PER_YEAR)]
    )
    sig_slow = np.column_stack(
        [np.sqrt(np.maximum(s00_s, 0.0) * BARS_PER_YEAR), np.sqrt(np.maximum(s11_s, 0.0) * BARS_PER_YEAR)]
    )
    sigma_ann = np.maximum(np.maximum(np.nan_to_num(sig_fast, nan=0.15), np.nan_to_num(sig_slow, nan=0.15)), 0.15)
    sigma_day = sigma_ann / np.sqrt(365.0)
    sigma_day_m = 0.5 * (sigma_day[:, 0] + sigma_day[:, 1])

    # -----------------------------------------------------------------------
    # Sleeve 1: Multi-Horizon Trend Breakout (Medium Donchian + Slow Donchian + Dual EMA)
    # -----------------------------------------------------------------------
    u_med = prior_rolling_extrema(p, 120, mode="max", min_periods=40)
    l_med = prior_rolling_extrema(p, 60, mode="min", min_periods=24)
    d_med = causal_latch(
        np.isfinite(p) & np.isfinite(u_med) & (p > u_med),
        np.isfinite(p) & np.isfinite(l_med) & (p < l_med),
    )

    u_slow = prior_rolling_extrema(p, 270, mode="max", min_periods=90)
    l_slow = prior_rolling_extrema(p, 120, mode="min", min_periods=40)
    d_slow = causal_latch(
        np.isfinite(p) & np.isfinite(u_slow) & (p > u_slow),
        np.isfinite(p) & np.isfinite(l_slow) & (p < l_slow),
    )

    ema_72 = causal_ema(p, 72)
    ema_288 = causal_ema(p, 288)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_ema = (ema_72 - ema_288) / (sigma_day * np.sqrt(18.0))
    e_trend = causal_latch(
        np.isfinite(z_ema) & (z_ema > 0.25),
        np.isfinite(z_ema) & (z_ema < -0.25),
    )

    conviction_trend = (d_med + d_slow + e_trend) / 3.0
    u1_raw = 0.75 * conviction_trend
    u1_sum = np.maximum(1.0, u1_raw.sum(axis=1, keepdims=True))
    u1 = u1_raw / u1_sum

    # -----------------------------------------------------------------------
    # Sleeve 2: Relative-Strength & Order-Flow Rotation
    # -----------------------------------------------------------------------
    q = p[:, 1] - p[:, 0]  # log(ETH / BTC)
    dq = np.zeros(n, dtype=np.float64)
    if n > 1:
        q_ok = np.isfinite(q[1:]) & np.isfinite(q[:-1])
        dq[1:] = np.where(q_ok, q[1:] - q[:-1], 0.0)
        dq = np.clip(dq, -0.50, 0.50)

    sig_day_q = np.maximum(np.sqrt(np.maximum(causal_ema(dq * dq, 126), 0.0) * BARS_PER_DAY), 0.008)
    ema_q_14 = causal_ema(q, 14)
    ema_q_84 = causal_ema(q, 84)
    ema_q_30 = causal_ema(q, 30)
    ema_q_180 = causal_ema(q, 180)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_ratio_14 = (ema_q_14 - ema_q_84) / (sig_day_q * np.sqrt(5.0))
        z_ratio_30 = (ema_q_30 - ema_q_180) / (sig_day_q * np.sqrt(10.0))
    z_ratio = np.nan_to_num(0.5 * z_ratio_14 + 0.5 * z_ratio_30, nan=0.0)

    df_asset = causal_ema(flow, 30) - causal_ema(flow, 360)
    df_diff = np.nan_to_num(df_asset[:, 1] - df_asset[:, 0], nan=0.0)
    sig_f = np.maximum(np.sqrt(np.maximum(causal_ema(df_diff * df_diff, 360), 0.0)), 0.015)
    z_flow = np.clip(df_diff / sig_f, -3.0, 3.0)

    leader_raw = 0.70 * z_ratio + 0.30 * z_flow
    leader_smooth = np.nan_to_num(causal_ema(leader_raw, 12), nan=0.0)
    theta_eth = 0.50 + 0.35 * np.tanh(leader_smooth / 1.25)  # bounded in [0.15, 0.85]
    theta_btc = 1.0 - theta_eth
    theta = np.column_stack([theta_btc, theta_eth])

    # Market participation gate (21d vol-normalized impulse)
    ema_m_21 = causal_ema(m, 21)
    ema_m_126 = causal_ema(m, 126)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp_mkt = (ema_m_21 - ema_m_126) / (sigma_day_m * np.sqrt(7.0))

    ema_p_21 = causal_ema(p, 21)
    ema_p_126 = causal_ema(p, 126)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp_asset = (ema_p_21 - ema_p_126) / (sigma_day * np.sqrt(7.0))
    imp_top = np.nanmax(np.where(np.isfinite(imp_asset), imp_asset, -np.inf), axis=1)

    g_mkt = causal_latch(
        np.isfinite(imp_mkt) & (imp_mkt > 0.25),
        np.isfinite(imp_mkt) & (imp_mkt < -0.25),
    )
    g_top = causal_latch(
        np.isfinite(imp_top) & (imp_top > 0.60),
        np.isfinite(imp_top) & (imp_top < 0.0),
    )

    u2 = np.zeros((n, 2), dtype=np.float64)
    # Full participation when market gate is active
    full_mask = g_mkt > 0.5
    u2[full_mask] = theta[full_mask]
    # Selective leader participation when only one asset leads strongly
    sel_mask = (~full_mask) & (g_top > 0.5)
    if np.any(sel_mask):
        pos_imp = np.where(np.isfinite(imp_asset), imp_asset > 0.15, False)
        sel_w = np.where(pos_imp, theta * 0.60, 0.0)
        u2[sel_mask] = sel_w[sel_mask]

    # -----------------------------------------------------------------------
    # Sleeve 3: Uptrend Pullback Rebound (Mean-reversion strictly inside macro uptrend)
    # -----------------------------------------------------------------------
    ema_60 = causal_ema(p, 60)
    ema_144 = causal_ema(p, 144)
    ema_540 = causal_ema(p, 540)
    flow_fast = np.nan_to_num(causal_ema(flow, 6), nan=0.0)

    macro_up = (
        np.isfinite(p)
        & np.isfinite(ema_144)
        & np.isfinite(ema_540)
        & (ema_144 > ema_540)
        & (p > ema_540)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z_pb = (p - ema_60) / (sigma_day * np.sqrt(5.0))

    # Enter on a controlled pullback (-1.0 to -3.5 sigma) with non-capitulating order flow
    rb_enter = macro_up & np.isfinite(z_pb) & (z_pb < -1.0) & (z_pb > -3.5) & (flow_fast > -0.15)
    rb_exit = (~macro_up) | (~np.isfinite(z_pb)) | (z_pb > 0.25) | (z_pb < -4.0)
    rb_state = causal_latch(rb_enter, rb_exit)

    u3_raw = 0.65 * rb_state
    u3_sum = np.maximum(1.0, u3_raw.sum(axis=1, keepdims=True))
    u3 = u3_raw / u3_sum

    # -----------------------------------------------------------------------
    # Blend Sleeves + Crash Shock Brake + Continuous Portfolio Vol Targeting
    # -----------------------------------------------------------------------
    w1, w2, w3 = spec.sleeve_weights
    u_blend = w1 * u1 + w2 * u2 + w3 * u3

    # Fast 3-day crash shock & vol-spike brake
    r_3d = np.zeros(n, dtype=np.float64)
    if n > 18:
        m_ok = np.isfinite(m[18:]) & np.isfinite(m[:-18])
        r_3d[18:] = np.where(m_ok, m[18:] - m[:-18], 0.0)
    z_shock = r_3d / np.maximum(sigma_day_m * np.sqrt(3.0), 1e-6)

    vol_m_fast = np.sqrt(np.maximum(causal_ema(rm * rm, 18), 0.0) * BARS_PER_YEAR)
    vol_m_slow = np.maximum(np.sqrt(np.maximum(causal_ema(rm * rm, 180), 0.0) * BARS_PER_YEAR), 0.15)
    vol_ratio = np.nan_to_num(vol_m_fast / vol_m_slow, nan=1.0)

    # Linear shock penalty: 1.0 above -2.2 sigma -> 0.25 at -4.0 sigma
    shock_pen = np.clip(1.0 - ((-2.2 - z_shock) / 1.8) * 0.75, 0.25, 1.0)
    shock_pen = np.where(z_shock < -2.2, shock_pen, 1.0)

    # Vol-spike penalty only during negative 3d momentum
    spike_excess = np.maximum(0.0, vol_ratio - spec.crash_vol_ratio)
    spike_pen = np.where(r_3d < 0.0, np.clip(1.0 - spike_excess * 0.65, 0.35, 1.0), 1.0)

    crash_raw = np.minimum(shock_pen, spike_pen)
    crash_scalar = _asymmetric_smooth(crash_raw, recovery_span=18)

    # Full 2x2 causal covariance ex-ante portfolio volatility targeting
    u0 = u_blend[:, 0]
    u1_c = u_blend[:, 1]
    var_fast = np.maximum(
        u0 * u0 * np.nan_to_num(s00_f, nan=0.0)
        + u1_c * u1_c * np.nan_to_num(s11_f, nan=0.0)
        + 2.0 * u0 * u1_c * np.nan_to_num(s01_f, nan=0.0),
        0.0,
    )
    var_slow = np.maximum(
        u0 * u0 * np.nan_to_num(s00_s, nan=0.0)
        + u1_c * u1_c * np.nan_to_num(s11_s, nan=0.0)
        + 2.0 * u0 * u1_c * np.nan_to_num(s01_s, nan=0.0),
        0.0,
    )
    port_vol_ann = np.sqrt(np.maximum(var_fast, var_slow) * BARS_PER_YEAR)

    vol_scalar = np.ones(n, dtype=np.float64)
    active_vol = port_vol_ann > 1e-8
    vol_scalar[active_vol] = np.minimum(1.0, spec.target_vol / port_vol_ann[active_vol])

    # Apply vol targeting and crash brake
    weights = u_blend * (vol_scalar * crash_scalar)[:, None]

    # Enforce per-asset cap and gross cap <= max_gross <= 1.0
    weights = np.clip(weights, 0.0, spec.max_single_asset)
    gross = weights.sum(axis=1, keepdims=True)
    cap = min(1.0, spec.max_gross)
    scale_cap = np.where(gross > cap, cap / np.maximum(gross, 1e-12), 1.0)
    weights = weights * scale_cap

    # Constant warmup guard independent of buffer length (strict truncation invariance)
    min_warm = 42
    if n > min_warm:
        weights[:min_warm] = 0.0
    else:
        weights[:] = 0.0

    # Freeze target across isolated invalid bars rather than churning to zero
    for t in range(1, n):
        for j in (0, 1):
            if not good_close[t, j]:
                weights[t, j] = weights[t - 1, j]

    weights = np.where(np.isfinite(weights), np.clip(weights, 0.0, spec.max_single_asset), 0.0)
    gross_final = weights.sum(axis=1, keepdims=True)
    weights = np.where(gross_final > cap, weights * (cap / np.maximum(gross_final, 1e-12)), weights)

    # Market realized annualized vol for diagnostics
    mkt_vol_ann = 0.5 * (sigma_ann[:, 0] + sigma_ann[:, 1])

    diagnostics = _build_diagnostics(
        spec=spec,
        n=n,
        weights=weights,
        u_blend=u_blend,
        u1=u1,
        u2=u2,
        u3=u3,
        conviction_trend=conviction_trend,
        imp_asset=imp_asset,
        imp_mkt=imp_mkt,
        leader_smooth=leader_smooth,
        rb_state=rb_state,
        z_pb=z_pb,
        mkt_vol_ann=mkt_vol_ann,
        port_vol_ann=port_vol_ann,
        vol_scalar=vol_scalar,
        crash_scalar=crash_scalar,
        z_shock=z_shock,
        close_px=np.exp(p),
        donchian_hi=u_med,
    )

    if return_details:
        diagnostics["series"] = {
            "sleeve_trend": u1,
            "sleeve_rotation": u2,
            "sleeve_rebound": u3,
            "u_blend": u_blend,
            "vol_scalar": vol_scalar,
            "crash_scalar": crash_scalar,
            "realized_vol_ann": mkt_vol_ann,
            "port_vol_ann": port_vol_ann,
        }

    return weights, diagnostics


def compute_signals_from_bars(
    bars: MarketBars,
    profile: str | ProfileSpec = "balanced",
    *,
    return_details: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convenience wrapper accepting a ``MarketBars`` container."""
    return compute_signals(
        close=bars.close,
        high=bars.high,
        low=bars.low,
        volume=bars.volume,
        buy_volume=bars.taker_buy,
        valid=bars.valid,
        profile=profile,
        return_details=return_details,
    )


def _finite(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if np.isfinite(f) else default


def _empty_diagnostics(spec: ProfileSpec) -> dict[str, Any]:
    return {
        "profile": spec.name,
        "bars_count": 0,
        "warmup_complete": False,
        "target_btc": 0.0,
        "target_eth": 0.0,
        "raw_btc": 0.0,
        "raw_eth": 0.0,
        "regime": {
            "label": "insufficient_data",
            "trend_score": 0.0,
            "vol_annualized": 0.0,
            "vol_regime": "unknown",
            "vol_scalar": 1.0,
            "crash_scalar": 1.0,
        },
        "sleeves": {
            "trend": {
                "name": "Multi-Horizon Trend",
                "btc_signal": 0.0,
                "eth_signal": 0.0,
                "target_btc_w": 0.0,
                "target_eth_w": 0.0,
                "status": "flat",
                "reason": "Waiting for completed 4h bars",
            },
            "momentum_rotation": {
                "name": "BTC/ETH Momentum Rotation",
                "btc_signal": 0.0,
                "eth_signal": 0.0,
                "leader": "NEUTRAL",
                "target_btc_w": 0.0,
                "target_eth_w": 0.0,
                "status": "flat",
                "reason": "Waiting for completed 4h bars",
            },
            "rebound": {
                "name": "Uptrend Pullback Rebound",
                "btc_signal": 0.0,
                "eth_signal": 0.0,
                "target_btc_w": 0.0,
                "target_eth_w": 0.0,
                "status": "standby",
                "reason": "Waiting for completed 4h bars",
            },
            "risk_overlay": {
                "name": "Vol Target & Crash Brake",
                "target_vol_pct": round(spec.target_vol * 100.0, 2),
                "realized_vol_pct": 0.0,
                "vol_scalar": 1.0,
                "crash_scalar": 1.0,
                "gross_cap": spec.max_gross,
                "status": "idle",
                "reason": "Insufficient bar history",
            },
        },
    }


def _build_diagnostics(
    *,
    spec: ProfileSpec,
    n: int,
    weights: np.ndarray,
    u_blend: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    conviction_trend: np.ndarray,
    imp_asset: np.ndarray,
    imp_mkt: np.ndarray,
    leader_smooth: np.ndarray,
    rb_state: np.ndarray,
    z_pb: np.ndarray,
    mkt_vol_ann: np.ndarray,
    port_vol_ann: np.ndarray,
    vol_scalar: np.ndarray,
    crash_scalar: np.ndarray,
    z_shock: np.ndarray,
    close_px: np.ndarray | None = None,
    donchian_hi: np.ndarray | None = None,
) -> dict[str, Any]:
    i = n - 1
    w1, w2, w3 = spec.sleeve_weights
    tot_scale = _finite(vol_scalar[i] * crash_scalar[i], 1.0)

    trend_btc = _finite(conviction_trend[i, 0])
    trend_eth = _finite(conviction_trend[i, 1])
    trend_score = 0.5 * (trend_btc + trend_eth)

    vol_ann = _finite(mkt_vol_ann[i], 0.0)
    if vol_ann >= 0.80:
        vol_regime = "extreme"
    elif vol_ann >= 0.55:
        vol_regime = "elevated"
    elif vol_ann <= 0.30:
        vol_regime = "low"
    else:
        vol_regime = "normal"

    c_sc = _finite(crash_scalar[i], 1.0)
    v_sc = _finite(vol_scalar[i], 1.0)
    im = _finite(imp_mkt[i], 0.0)

    if c_sc < 0.75:
        regime_label = "crash_defense"
    elif trend_score >= 0.60 and im >= 0.0:
        regime_label = "bull_trending"
    elif trend_score >= 0.25:
        regime_label = "mixed_transitional"
    elif im < -0.50:
        regime_label = "bear_defensive"
    else:
        regime_label = "range_chop"

    # Sleeve 1 diagnostics (+ exact causal 20d Donchian breakout triggers)
    s1_btc_w = round(_finite(w1 * u1[i, 0] * tot_scale), 4)
    s1_eth_w = round(_finite(w1 * u1[i, 1] * tot_scale), 4)
    btc_trig = (
        float(np.exp(donchian_hi[i, 0]))
        if donchian_hi is not None and np.isfinite(donchian_hi[i, 0])
        else None
    )
    eth_trig = (
        float(np.exp(donchian_hi[i, 1]))
        if donchian_hi is not None and np.isfinite(donchian_hi[i, 1])
        else None
    )
    btc_px_now = (
        float(close_px[i, 0])
        if close_px is not None and np.isfinite(close_px[i, 0]) and close_px[i, 0] > 0
        else None
    )
    eth_px_now = (
        float(close_px[i, 1])
        if close_px is not None and np.isfinite(close_px[i, 1]) and close_px[i, 1] > 0
        else None
    )
    if s1_btc_w + s1_eth_w > 0.01:
        s1_status = "long"
        s1_reason = f"Trend conviction BTC {trend_btc:.2f} / ETH {trend_eth:.2f}"
    else:
        s1_status = "flat"
        if btc_trig and eth_trig and btc_px_now and eth_px_now:
            b_gap = ((btc_trig / btc_px_now) - 1.0) * 100.0
            e_gap = ((eth_trig / eth_px_now) - 1.0) * 100.0
            s1_reason = (
                f"20d breakout triggers: BTC > ${btc_trig:,.0f} ({b_gap:+.1f}%), "
                f"ETH > ${eth_trig:,.0f} ({e_gap:+.1f}%)"
            )
        else:
            s1_reason = "No confirmed Donchian or Dual-EMA uptrend; holding cash"

    # Sleeve 2 diagnostics
    s2_btc_w = round(_finite(w2 * u2[i, 0] * tot_scale), 4)
    s2_eth_w = round(_finite(w2 * u2[i, 1] * tot_scale), 4)
    ls = _finite(leader_smooth[i], 0.0)
    leader = "ETH" if ls > 0.15 else ("BTC" if ls < -0.15 else "BALANCED")
    imp_b = _finite(imp_asset[i, 0], 0.0)
    imp_e = _finite(imp_asset[i, 1], 0.0)
    if s2_btc_w + s2_eth_w > 0.01:
        s2_status = f"overweight_{leader.lower()}" if leader != "BALANCED" else "balanced"
        s2_reason = f"Participation active (mkt imp {im:+.2f}); {leader} leads (spread+flow {ls:+.2f})"
    else:
        s2_status = "flat"
        s2_reason = f"Market impulse {im:+.2f} below participation gate"

    # Sleeve 3 diagnostics
    s3_btc_w = round(_finite(w3 * u3[i, 0] * tot_scale), 4)
    s3_eth_w = round(_finite(w3 * u3[i, 1] * tot_scale), 4)
    rb_b = _finite(rb_state[i, 0], 0.0)
    rb_e = _finite(rb_state[i, 1], 0.0)
    zpb_b = _finite(z_pb[i, 0], 0.0)
    zpb_e = _finite(z_pb[i, 1], 0.0)
    if s3_btc_w + s3_eth_w > 0.01:
        s3_status = "active"
        s3_reason = f"Uptrend pullback active (z BTC {zpb_b:+.2f}, ETH {zpb_e:+.2f})"
    else:
        s3_status = "standby"
        s3_reason = f"No qualified uptrend pullback (z BTC {zpb_b:+.2f}, ETH {zpb_e:+.2f})"

    # Risk overlay diagnostics
    zs = _finite(z_shock[i], 0.0)
    gross_now = _finite(weights[i, 0]) + _finite(weights[i, 1])
    if c_sc < 0.95:
        ro_status = "crash_brake"
        ro_reason = f"Crash brake active (3d shock {zs:+.2f}σ, scale {c_sc:.2f})"
    elif gross_now < 0.01:
        est_scale = min(1.0, spec.target_vol / max(vol_ann, 1e-6))
        ro_status = "standby"
        ro_reason = (
            f"Flat in cash · mkt vol {vol_ann * 100:.1f}% "
            f"(would scale {est_scale:.2f}x for {spec.target_vol * 100:.0f}% target)"
        )
    elif v_sc < 0.95:
        ro_status = "vol_scaled"
        ro_reason = (
            f"Vol scaled to {spec.target_vol * 100:.0f}% target "
            f"(ex-ante {_finite(port_vol_ann[i]) * 100:.1f}%, scalar {v_sc:.2f})"
        )
    else:
        ro_status = "nominal"
        ro_reason = (
            f"Within {spec.target_vol * 100:.0f}% vol target "
            f"(ex-ante {_finite(port_vol_ann[i]) * 100:.1f}%, mkt vol {vol_ann * 100:.1f}%)"
        )

    return {
        "profile": spec.name,
        "bars_count": n,
        "warmup_complete": n >= WARMUP_BARS,
        "target_btc": round(_finite(weights[i, 0]), 6),
        "target_eth": round(_finite(weights[i, 1]), 6),
        "raw_btc": round(_finite(u_blend[i, 0]), 6),
        "raw_eth": round(_finite(u_blend[i, 1]), 6),
        "regime": {
            "label": regime_label,
            "trend_score": round(trend_score, 4),
            "vol_annualized": round(vol_ann, 4),
            "vol_regime": vol_regime,
            "vol_scalar": round(v_sc, 4),
            "crash_scalar": round(c_sc, 4),
        },
        "sleeves": {
            "trend": {
                "name": "Multi-Horizon Trend",
                "btc_signal": round(trend_btc, 4),
                "eth_signal": round(trend_eth, 4),
                "target_btc_w": s1_btc_w,
                "target_eth_w": s1_eth_w,
                "btc_trigger_price": round(btc_trig, 2) if btc_trig is not None else None,
                "eth_trigger_price": round(eth_trig, 2) if eth_trig is not None else None,
                "status": s1_status,
                "reason": s1_reason,
            },
            "momentum_rotation": {
                "name": "BTC/ETH Momentum Rotation",
                "btc_signal": round(float(np.clip(imp_b / 2.0, -1.0, 1.0)), 4),
                "eth_signal": round(float(np.clip(imp_e / 2.0, -1.0, 1.0)), 4),
                "leader": leader,
                "target_btc_w": s2_btc_w,
                "target_eth_w": s2_eth_w,
                "status": s2_status,
                "reason": s2_reason,
            },
            "rebound": {
                "name": "Uptrend Pullback Rebound",
                "btc_signal": round(rb_b, 4),
                "eth_signal": round(rb_e, 4),
                "target_btc_w": s3_btc_w,
                "target_eth_w": s3_eth_w,
                "status": s3_status,
                "reason": s3_reason,
            },
            "risk_overlay": {
                "name": "Vol Target & Crash Brake",
                "target_vol_pct": round(spec.target_vol * 100.0, 2),
                "realized_vol_pct": round(vol_ann * 100.0, 2),
                "vol_scalar": round(v_sc, 4),
                "crash_scalar": round(c_sc, 4),
                "gross_cap": spec.max_gross,
                "status": ro_status,
                "reason": ro_reason,
            },
        },
    }
