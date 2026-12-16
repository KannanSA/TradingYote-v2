"""Delta-neutral funding-rate carry sleeve engine for BTCUSDT & ETHUSDT.

Mechanics match ``ml/study/carry.py`` capital accounting:
- Zero leverage, separate collateral: each 1.00 USDT of carry budget deploys
  ``allocation_per_leg = 0.40`` to long spot and ``0.40`` notional to short
  USD-M perpetual (0.80x gross leg notional <= 1.0x, net directional delta = 0.0),
  retaining ``0.60`` (net of open fees) as unencumbered isolated margin collateral.
- Compliance gate: ``allow_carry`` defaults to ``False`` (UK FCA retail
  crypto-derivative ban) and requires explicit opt-in everywhere.
- Strict causality: every signal at timestamp ``t`` uses ONLY funding settlements
  strictly before ``t`` (``bucket_ms < t``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Literal
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

SYMBOLS: tuple[str, str] = ("BTCUSDT", "ETHUSDT")
EIGHT_HOURS_MS: int = 8 * 3600 * 1000  # 28,800,000 ms
SETTLEMENTS_PER_DAY: int = 3
SETTLEMENTS_PER_YEAR: int = 3 * 365  # 1095
STUDY_FIRST_MS: int = 1601510400000  # 2020-10-01T00:00:00Z
HOUR_MS: int = 3600 * 1000

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(os.environ.get("YOTE_STUDY", ROOT / "work/study"))


class FeedStatus(str, Enum):
    LIVE = "live"
    HISTORICAL = "historical"
    CACHED_FALLBACK = "cached_fallback"
    OFFLINE = "offline"


class CarryAction(str, Enum):
    DISABLED = "disabled"
    HOLD_CASH = "hold_cash"
    ENTER = "enter"
    HOLD_POSITION = "hold_position"
    RESIZE_DOWN = "resize_down"
    EXIT_FUNDING = "exit_funding"
    EXIT_MARGIN = "exit_margin"
    EXIT_TENOR = "exit_tenor"
    EXIT_COMPLIANCE = "exit_compliance"
    EXIT_KILL_SWITCH = "exit_kill_switch"


@dataclass(frozen=True)
class CarryConfig:
    """Configuration for the delta-neutral funding-rate carry sleeve."""

    # Compliance gate (MUST default False for UK FCA / spot-only safety)
    allow_carry: bool = False
    jurisdiction_notice: str = (
        "Delta-neutral carry uses USD-M perpetual futures. "
        "Disabled by default (UK FCA bans retail crypto derivatives). "
        "Paper/simulation only; opt in explicitly to enable."
    )

    # Signal & hysteresis thresholds (grounded in carry-lock.json winner)
    signal_mode: Literal["30d_60d_7d", "dual_14d_60d", "60d", "14d"] = "30d_60d_7d"
    entry_mean_bps: float = 0.50  # bps per 8h settlement (~5.48% leg APR)
    exit_mean_bps: float = -0.25  # bps per 8h settlement
    tenor_days: int = 180
    min_hold_days_for_cost_hurdle: int = 30

    # Capital & margin accounting (zero leverage, matching ml/study/carry.py)
    allocation_per_leg: float = 0.40  # 0.40 long spot + 0.40 short perp = 0.80 gross, 0.60 margin
    max_carry_capital_weight: float = 0.85  # Max fraction of portfolio equity in carry sleeve
    max_single_asset_carry_capital_weight: float = 0.60
    reclaim_deadband_weight: float = 0.12  # Avoid churning carry for small spot drifts (38-60 bps RT cost)
    min_add_weight: float = 0.12  # Only add to carry when idle cash excess >= 12% of equity
    min_trade_cooldown_bars: int = 42  # 7-day cooldown between discretionary carry adds
    min_carry_capital_usdt: float = 125.0  # 50 USDT min notional / 0.40 per leg
    weighting: Literal["equal", "yield_proportional"] = "equal"

    # Margin safety thresholds
    margin_exit_ratio: float = 0.35
    margin_breach_ratio: float = 0.02

    # Fee & slippage assumptions (bps)
    spot_fee_bps: float = 10.0
    perp_fee_bps: float = 5.0
    slip_bps: float = 2.0

    @property
    def round_trip_cost_bps(self) -> float:
        """Total round-trip fee + slippage in bps per leg notional."""
        return 2.0 * (self.spot_fee_bps + self.perp_fee_bps + 2.0 * self.slip_bps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_carry": self.allow_carry,
            "jurisdiction_notice": self.jurisdiction_notice,
            "signal_mode": self.signal_mode,
            "entry_mean_bps": self.entry_mean_bps,
            "exit_mean_bps": self.exit_mean_bps,
            "tenor_days": self.tenor_days,
            "min_hold_days_for_cost_hurdle": self.min_hold_days_for_cost_hurdle,
            "allocation_per_leg": self.allocation_per_leg,
            "max_carry_capital_weight": self.max_carry_capital_weight,
            "max_single_asset_carry_capital_weight": self.max_single_asset_carry_capital_weight,
            "reclaim_deadband_weight": self.reclaim_deadband_weight,
            "min_carry_capital_usdt": self.min_carry_capital_usdt,
            "weighting": self.weighting,
            "margin_exit_ratio": self.margin_exit_ratio,
            "margin_breach_ratio": self.margin_breach_ratio,
            "spot_fee_bps": self.spot_fee_bps,
            "perp_fee_bps": self.perp_fee_bps,
            "slip_bps": self.slip_bps,
            "round_trip_cost_bps": self.round_trip_cost_bps,
        }


@dataclass(frozen=True)
class FundingSettlement:
    """Single normalized 8-hour Binance USD-M funding settlement."""

    symbol: str
    bucket_ms: int  # Normalized to exact 8h UTC boundary
    funding_time_ms: int  # Raw settlement timestamp
    funding_rate: float  # Decimal rate per 8h (e.g. 0.0001 = 1 bps)
    mark_price: float | None = None


@dataclass(frozen=True)
class AlignedFunding:
    """Historical funding settlements causally aligned onto a 4-hour bar grid."""

    open_time_ms: np.ndarray  # (T,) int64
    settlement_rate: np.ndarray  # (T, 2) float64 — rate settling at bar open (earned by prior positions)
    has_settlement: np.ndarray  # (T, 2) bool
    trailing_7d_bps: np.ndarray  # (T, 2) float64 — strictly prior settlements (< open_time_ms[t])
    trailing_14d_bps: np.ndarray  # (T, 2) float64
    trailing_30d_bps: np.ndarray  # (T, 2) float64
    trailing_60d_bps: np.ndarray  # (T, 2) float64
    valid_funding: np.ndarray  # (T, 2) bool — enough prior settlements to evaluate signal
    settlement_mark: np.ndarray  # (T, 2) float64 — mark price at settlement (NaN if unavailable)


def normalize_bucket_ms(funding_time_ms: int) -> int:
    """Snap settlement timestamp (which can have <1s jitter) to its exact 8h UTC boundary."""
    return (int(funding_time_ms) // EIGHT_HOURS_MS) * EIGHT_HOURS_MS


def load_historical_funding(
    symbol: str,
    data_dir: Path | str | None = None,
    *,
    backfill_mark: bool = False,
) -> list[FundingSettlement]:
    """Load and normalize historical funding settlements from ``work/study/{symbol}-funding.json``."""
    if symbol not in SYMBOLS:
        raise ValueError(f"Unsupported funding symbol: {symbol!r}")
    base = Path(data_dir) if data_dir is not None else STUDY_DIR
    path = base / f"{symbol}-funding.json"
    if not path.exists():
        return []

    raw = json.loads(path.read_text())
    mark_arr: np.ndarray | None = None
    if backfill_mark:
        mark_path = base / f"{symbol}-markPriceKlines.npy"
        if mark_path.exists():
            mark_arr = np.load(mark_path, mmap_mode="r")

    by_bucket: dict[int, FundingSettlement] = {}
    for row in raw:
        ts = int(row["fundingTime"])
        bucket = normalize_bucket_ms(ts)
        rate = float(row["fundingRate"])
        if not math.isfinite(rate):
            continue
        mp_raw = row.get("markPrice", "")
        mark_price: float | None = None
        if mp_raw not in ("", None):
            try:
                val = float(mp_raw)
                if math.isfinite(val) and val > 0.0:
                    mark_price = val
            except (TypeError, ValueError):
                mark_price = None
        if mark_price is None and mark_arr is not None:
            idx = (bucket - STUDY_FIRST_MS) // HOUR_MS
            if 0 <= idx < len(mark_arr):
                val = float(mark_arr[idx, 0])
                if math.isfinite(val) and val > 0.0:
                    mark_price = val
        by_bucket[bucket] = FundingSettlement(
            symbol=symbol,
            bucket_ms=bucket,
            funding_time_ms=ts,
            funding_rate=rate,
            mark_price=mark_price,
        )

    return [by_bucket[k] for k in sorted(by_bucket)]


def load_all_historical_funding(
    data_dir: Path | str | None = None,
    *,
    backfill_mark: bool = False,
) -> dict[str, list[FundingSettlement]]:
    """Load historical funding settlements for both BTCUSDT and ETHUSDT."""
    return {
        sym: load_historical_funding(sym, data_dir=data_dir, backfill_mark=backfill_mark)
        for sym in SYMBOLS
    }


def merge_settlements(
    base: list[FundingSettlement],
    updates: list[FundingSettlement],
) -> list[FundingSettlement]:
    """Merge and deduplicate funding settlements by normalized 8h bucket, ascending."""
    merged: dict[int, FundingSettlement] = {s.bucket_ms: s for s in base}
    for s in updates:
        merged[s.bucket_ms] = s
    return [merged[k] for k in sorted(merged)]


def align_funding_to_4h(
    open_time_ms: np.ndarray,
    settlements_by_symbol: dict[str, list[FundingSettlement]],
) -> AlignedFunding:
    """Strictly causally align 8-hour funding settlements onto a 4-hour bar timestamp grid.

    Causality rules:
    - ``settlement_rate[t, j]`` holds the settlement occurring AT ``open_time_ms[t]``
      (earned strictly by positions already open before bar ``t`` begins).
    - ``trailing_{7,14,30,60}d_bps[t, j]`` uses ONLY settlements with
      ``bucket_ms < open_time_ms[t]`` (strictly prior to bar ``t`` open!).
    """
    grid = np.asarray(open_time_ms, dtype=np.int64)
    n = len(grid)

    settlement_rate = np.zeros((n, 2), dtype=np.float64)
    has_settlement = np.zeros((n, 2), dtype=bool)
    settlement_mark = np.full((n, 2), np.nan, dtype=np.float64)
    t7 = np.full((n, 2), np.nan, dtype=np.float64)
    t14 = np.full((n, 2), np.nan, dtype=np.float64)
    t30 = np.full((n, 2), np.nan, dtype=np.float64)
    t60 = np.full((n, 2), np.nan, dtype=np.float64)
    valid = np.zeros((n, 2), dtype=bool)

    if n == 0:
        return AlignedFunding(
            open_time_ms=grid,
            settlement_rate=settlement_rate,
            has_settlement=has_settlement,
            trailing_7d_bps=t7,
            trailing_14d_bps=t14,
            trailing_30d_bps=t30,
            trailing_60d_bps=t60,
            valid_funding=valid,
            settlement_mark=settlement_mark,
        )

    for j, sym in enumerate(SYMBOLS):
        items = sorted(
            (s for s in settlements_by_symbol.get(sym, []) if math.isfinite(s.funding_rate)),
            key=lambda s: s.bucket_ms,
        )
        if not items:
            continue

        buckets = np.array([s.bucket_ms for s in items], dtype=np.int64)
        rates = np.array([s.funding_rate for s in items], dtype=np.float64)
        marks = np.array(
            [s.mark_price if s.mark_price is not None else np.nan for s in items],
            dtype=np.float64,
        )

        # Map exact settlement buckets onto the 4h grid
        pos = np.searchsorted(grid, buckets)
        in_range = (pos >= 0) & (pos < n)
        matched = in_range & (grid[np.minimum(pos, n - 1)] == buckets)
        if np.any(matched):
            g_idx = pos[matched]
            settlement_rate[g_idx, j] = rates[matched]
            has_settlement[g_idx, j] = True
            settlement_mark[g_idx, j] = marks[matched]

        # Strictly prior settlement count for each 4h bar: buckets < grid[t]
        # searchsorted(buckets, grid, side="left") gives count of elements strictly < grid[t]
        k = np.searchsorted(buckets, grid, side="left")
        cs = np.r_[0.0, np.cumsum(rates)]

        for w_days, target in ((7, t7), (14, t14), (30, t30), (60, t60)):
            w_n = w_days * SETTLEMENTS_PER_DAY
            ok = k >= w_n
            if np.any(ok):
                k_ok = k[ok]
                target[ok, j] = (cs[k_ok] - cs[k_ok - w_n]) * 1e4 / float(w_n)

        # Valid once at least 30 days (90 settlements) exist strictly prior to bar t
        valid[:, j] = k >= (30 * SETTLEMENTS_PER_DAY)

    return AlignedFunding(
        open_time_ms=grid,
        settlement_rate=settlement_rate,
        has_settlement=has_settlement,
        trailing_7d_bps=t7,
        trailing_14d_bps=t14,
        trailing_30d_bps=t30,
        trailing_60d_bps=t60,
        valid_funding=valid,
        settlement_mark=settlement_mark,
    )


def compute_funding_metrics(
    settlements: list[FundingSettlement],
    as_of_ms: int,
    config: CarryConfig | None = None,
    *,
    predicted_next_rate: float | None = None,
    next_funding_time_ms: int | None = None,
) -> dict[str, Any]:
    """Compute strictly causal trailing funding metrics using ``bucket_ms <= as_of_ms``."""
    cfg = config or CarryConfig()
    prior = sorted(
        (s for s in settlements if s.bucket_ms <= as_of_ms and math.isfinite(s.funding_rate)),
        key=lambda s: s.bucket_ms,
    )
    rates = np.array([s.funding_rate for s in prior], dtype=np.float64)

    metrics: dict[str, Any] = {
        "as_of_ms": int(as_of_ms),
        "settlements_available": int(len(rates)),
        "last_settlement_ms": int(prior[-1].bucket_ms) if prior else None,
        "last_rate_bps": round(float(rates[-1] * 1e4), 4) if len(rates) else None,
        "predicted_next_bps": (
            round(float(predicted_next_rate * 1e4), 4)
            if predicted_next_rate is not None and math.isfinite(predicted_next_rate)
            else None
        ),
        "next_funding_time_ms": (
            int(next_funding_time_ms)
            if next_funding_time_ms is not None
            else int(((as_of_ms // EIGHT_HOURS_MS) + 1) * EIGHT_HOURS_MS)
        ),
    }

    for w_days in (7, 14, 30, 60):
        w_n = w_days * SETTLEMENTS_PER_DAY
        if len(rates) >= w_n:
            window = rates[-w_n:]
            mean_r = float(np.mean(window))
            mean_bps = mean_r * 1e4
            apr_leg = mean_r * SETTLEMENTS_PER_YEAR
            apr_cap = apr_leg * cfg.allocation_per_leg
            pos_ratio = float(np.mean(window > 0.0))
            metrics[f"mean_bps_{w_days}d"] = round(mean_bps, 4)
            metrics[f"apr_leg_{w_days}d"] = round(apr_leg, 6)
            metrics[f"apr_capital_{w_days}d"] = round(apr_cap, 6)
            metrics[f"positive_ratio_{w_days}d"] = round(pos_ratio, 4)
        else:
            metrics[f"mean_bps_{w_days}d"] = None
            metrics[f"apr_leg_{w_days}d"] = None
            metrics[f"apr_capital_{w_days}d"] = None
            metrics[f"positive_ratio_{w_days}d"] = None

    return metrics


def _signal_passes_entry(
    m7: float, m14: float, m30: float, m60: float, cfg: CarryConfig
) -> bool:
    """Evaluate causal entry gate including round-trip cost hurdle."""
    # Cost hurdle check: expected funding over min_hold_days must beat round-trip cost
    effective_entry = max(
        cfg.entry_mean_bps,
        cfg.round_trip_cost_bps / max(1.0, float(cfg.min_hold_days_for_cost_hurdle * SETTLEMENTS_PER_DAY)),
    )
    if cfg.signal_mode == "30d_60d_7d":
        long_ok = (math.isfinite(m60) and m60 >= effective_entry) or (
            not math.isfinite(m60) and math.isfinite(m30) and m30 >= effective_entry
        )
        med_ok = math.isfinite(m30) and m30 >= cfg.entry_mean_bps
        short_ok = math.isfinite(m7) and m7 > cfg.exit_mean_bps
        return bool(long_ok and med_ok and short_ok)
    if cfg.signal_mode == "dual_14d_60d":
        return bool(
            math.isfinite(m60)
            and math.isfinite(m14)
            and m60 >= effective_entry
            and m14 >= cfg.entry_mean_bps
        )
    if cfg.signal_mode == "60d":
        return bool(math.isfinite(m60) and m60 >= effective_entry)
    if cfg.signal_mode == "14d":
        return bool(math.isfinite(m14) and m14 >= effective_entry)
    return False


def _signal_triggers_exit(
    m7: float, m14: float, m30: float, m60: float, cfg: CarryConfig
) -> bool:
    """Evaluate causal funding-flip exit gate."""
    if cfg.signal_mode == "30d_60d_7d":
        return bool(
            (math.isfinite(m7) and m7 < cfg.exit_mean_bps)
            or (math.isfinite(m60) and m60 < cfg.exit_mean_bps)
        )
    if cfg.signal_mode == "dual_14d_60d":
        return bool(
            (math.isfinite(m14) and m14 < cfg.exit_mean_bps)
            or (math.isfinite(m60) and m60 < cfg.exit_mean_bps)
        )
    if cfg.signal_mode == "60d":
        return bool(math.isfinite(m60) and m60 < cfg.exit_mean_bps)
    if cfg.signal_mode == "14d":
        return bool(math.isfinite(m14) and m14 < cfg.exit_mean_bps)
    return True


def allocate_carry_weights(
    spot_weights: np.ndarray,
    aligned_funding: AlignedFunding,
    config: CarryConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal per-asset carry CAPITAL weights ``(T, 2)`` over a 4h timeline.

    Important accounting convention:
    - Returned ``carry_capital_w[t, j]`` is the fraction of total portfolio equity
      allocated to asset ``j``'s delta-neutral carry sub-account at bar ``t`` open.
    - Total portfolio allocation satisfies:
      ``spot_weights[t].sum() + carry_capital_w[t].sum() <= 1.0`` (zero leverage!).
    - Inside each asset's carry sub-account of capital ``C = equity * carry_capital_w[t, j]``:
      * Long spot leg notional = ``config.allocation_per_leg * C`` (default ``0.40 * C``)
      * Short perp leg notional = ``config.allocation_per_leg * C`` (default ``0.40 * C``)
      * Isolated margin reserve = ``(1 - config.allocation_per_leg) * C`` (default ``0.60 * C``)
      * Net directional delta = ``0.0``

    Returns
    -------
    carry_capital_w : np.ndarray
        Shape ``(T, 2)`` carry capital weights per asset.
    active_state : np.ndarray
        Shape ``(T, 2)`` bool mask indicating whether carry is active on asset ``j``.
    """
    cfg = config or CarryConfig()
    sw = np.asarray(spot_weights, dtype=np.float64)
    n = sw.shape[0]
    carry_w = np.zeros((n, 2), dtype=np.float64)
    active_mask = np.zeros((n, 2), dtype=bool)

    if n == 0 or not cfg.allow_carry:
        return carry_w, active_mask

    t7 = aligned_funding.trailing_7d_bps
    t14 = aligned_funding.trailing_14d_bps
    t30 = aligned_funding.trailing_30d_bps
    t60 = aligned_funding.trailing_60d_bps
    valid_f = aligned_funding.valid_funding
    grid_ms = aligned_funding.open_time_ms
    tenor_bars = cfg.tenor_days * 6

    is_open = [False, False]
    entry_bar = [0, 0]
    prev_w = np.zeros(2, dtype=np.float64)

    for t in range(n):
        idle_w = max(0.0, 1.0 - float(sw[t, 0] + sw[t, 1]))
        budget_w = min(idle_w, cfg.max_carry_capital_weight)
        # Do not open/close on an exact 8h settlement boundary bar unless forced by spot cash reclaim
        is_settlement_bar = (int(grid_ms[t]) % EIGHT_HOURS_MS) == 0

        desired_open = [is_open[0], is_open[1]]
        for j in (0, 1):
            if not valid_f[t, j]:
                desired_open[j] = False
                continue
            m7 = float(t7[t, j])
            m14 = float(t14[t, j])
            m30 = float(t30[t, j])
            m60 = float(t60[t, j])

            if is_open[j]:
                tenor_hit = (t - entry_bar[j]) >= tenor_bars
                if _signal_triggers_exit(m7, m14, m30, m60, cfg) or (tenor_hit and not is_settlement_bar):
                    desired_open[j] = False
            else:
                if (not is_settlement_bar) and _signal_passes_entry(m7, m14, m30, m60, cfg):
                    desired_open[j] = True

        # Split available carry budget across eligible assets
        target = np.zeros(2, dtype=np.float64)
        elig = [j for j in (0, 1) if desired_open[j]]
        if elig and budget_w >= 0.05:
            if len(elig) == 1:
                j0 = elig[0]
                target[j0] = min(budget_w, cfg.max_single_asset_carry_capital_weight)
            else:
                if cfg.weighting == "yield_proportional":
                    y0 = max(0.0, float(t30[t, 0]) if math.isfinite(t30[t, 0]) else 0.0)
                    y1 = max(0.0, float(t30[t, 1]) if math.isfinite(t30[t, 1]) else 0.0)
                    ysum = y0 + y1
                    f0 = float(np.clip(y0 / ysum, 0.25, 0.75)) if ysum > 1e-9 else 0.5
                else:
                    f0 = 0.5
                f1 = 1.0 - f0
                target[0] = min(budget_w * f0, cfg.max_single_asset_carry_capital_weight)
                target[1] = min(budget_w * f1, cfg.max_single_asset_carry_capital_weight)
                rem = budget_w - float(target.sum())
                if rem > 1e-9:
                    # Redistribute any capped excess to the uncapped asset
                    for j in (0, 1):
                        room = cfg.max_single_asset_carry_capital_weight - target[j]
                        if room > 1e-9:
                            add = min(rem, room)
                            target[j] += add
                            rem -= add

        # Reclaim / deadband stabilization to avoid fee churn on minor spot weight drifts
        new_w = target.copy()
        for j in (0, 1):
            if is_open[j] and target[j] > 0.0:
                if abs(target[j] - prev_w[j]) < cfg.reclaim_deadband_weight:
                    new_w[j] = prev_w[j]

        # Enforce zero-leverage invariant: spot_gross + carry_capital <= 1.0
        tot_carry = float(new_w.sum())
        if tot_carry > idle_w + 1e-12:
            scale = idle_w / max(tot_carry, 1e-12)
            new_w *= scale

        # Clean dust allocations below 2% equity
        new_w = np.where(new_w < 0.02, 0.0, new_w)

        for j in (0, 1):
            was_open = is_open[j]
            now_open = new_w[j] > 0.0
            if now_open and not was_open:
                entry_bar[j] = t
            is_open[j] = now_open

        carry_w[t] = new_w
        active_mask[t, 0] = is_open[0]
        active_mask[t, 1] = is_open[1]
        prev_w = new_w

    return carry_w, active_mask


def allocate_carry_step(
    *,
    spot_gross_weight: float,
    equity_usdt: float,
    metrics_by_symbol: dict[str, dict[str, Any]],
    current_carry_weights: dict[str, float] | None = None,
    config: CarryConfig | None = None,
    killed: bool = False,
) -> dict[str, Any]:
    """Single-step live/paper carry allocator with full action & UI diagnostics."""
    cfg = config or CarryConfig()
    curr = current_carry_weights or {"BTCUSDT": 0.0, "ETHUSDT": 0.0}

    if killed:
        return {
            "target_carry_weights": {"BTCUSDT": 0.0, "ETHUSDT": 0.0},
            "total_carry_weight": 0.0,
            "actions": {
                sym: (CarryAction.EXIT_KILL_SWITCH.value if curr.get(sym, 0.0) > 0 else CarryAction.DISABLED.value)
                for sym in SYMBOLS
            },
            "status": "killed",
            "reason": "Kill switch engaged; flattening carry positions",
            "btc_funding_8h_bps": _safe_metric(metrics_by_symbol, "BTCUSDT", "mean_bps_7d"),
            "eth_funding_8h_bps": _safe_metric(metrics_by_symbol, "ETHUSDT", "mean_bps_7d"),
            "annualized_yield_pct": 0.0,
        }

    if not cfg.allow_carry:
        return {
            "target_carry_weights": {"BTCUSDT": 0.0, "ETHUSDT": 0.0},
            "total_carry_weight": 0.0,
            "actions": {
                sym: (CarryAction.EXIT_COMPLIANCE.value if curr.get(sym, 0.0) > 0 else CarryAction.DISABLED.value)
                for sym in SYMBOLS
            },
            "status": "disabled",
            "reason": "Carry disabled (spot-only compliance mode)",
            "btc_funding_8h_bps": _safe_metric(metrics_by_symbol, "BTCUSDT", "mean_bps_7d"),
            "eth_funding_8h_bps": _safe_metric(metrics_by_symbol, "ETHUSDT", "mean_bps_7d"),
            "annualized_yield_pct": 0.0,
        }

    idle_w = max(0.0, 1.0 - float(spot_gross_weight))
    budget_w = min(idle_w, cfg.max_carry_capital_weight)
    budget_usdt = budget_w * float(equity_usdt)

    eligible: list[str] = []
    actions: dict[str, str] = {}

    for sym in SYMBOLS:
        m = metrics_by_symbol.get(sym, {})
        m7 = float(m["mean_bps_7d"]) if m.get("mean_bps_7d") is not None else float("nan")
        m14 = float(m["mean_bps_14d"]) if m.get("mean_bps_14d") is not None else float("nan")
        m30 = float(m["mean_bps_30d"]) if m.get("mean_bps_30d") is not None else float("nan")
        m60 = float(m["mean_bps_60d"]) if m.get("mean_bps_60d") is not None else float("nan")
        avail = int(m.get("settlements_available", 0) or 0)
        was_open = float(curr.get(sym, 0.0)) > 0.0

        if was_open:
            if _signal_triggers_exit(m7, m14, m30, m60, cfg):
                actions[sym] = CarryAction.EXIT_FUNDING.value
            else:
                eligible.append(sym)
                actions[sym] = CarryAction.HOLD_POSITION.value
        else:
            if (
                avail >= 30 * SETTLEMENTS_PER_DAY
                and _signal_passes_entry(m7, m14, m30, m60, cfg)
                and budget_usdt >= cfg.min_carry_capital_usdt
            ):
                eligible.append(sym)
                actions[sym] = CarryAction.ENTER.value
            else:
                actions[sym] = CarryAction.HOLD_CASH.value

    target = {"BTCUSDT": 0.0, "ETHUSDT": 0.0}
    if eligible and budget_usdt >= cfg.min_carry_capital_usdt:
        if len(eligible) == 1:
            sym = eligible[0]
            target[sym] = min(budget_w, cfg.max_single_asset_carry_capital_weight)
        elif 0.5 * budget_usdt >= cfg.min_carry_capital_usdt:
            half = min(0.5 * budget_w, cfg.max_single_asset_carry_capital_weight)
            target["BTCUSDT"] = half
            target["ETHUSDT"] = half
        else:
            best = max(
                eligible,
                key=lambda s: _safe_metric(metrics_by_symbol, s, "mean_bps_30d"),
            )
            target[best] = min(budget_w, cfg.max_single_asset_carry_capital_weight)

    # Deadband check against existing carry weights
    for sym in SYMBOLS:
        old_w = float(curr.get(sym, 0.0))
        if old_w > 0.0 and target[sym] > 0.0:
            if abs(target[sym] - old_w) < cfg.reclaim_deadband_weight:
                target[sym] = old_w
            elif target[sym] < old_w:
                actions[sym] = CarryAction.RESIZE_DOWN.value

    tot_w = target["BTCUSDT"] + target["ETHUSDT"]
    if tot_w > idle_w + 1e-12:
        scale = idle_w / max(tot_w, 1e-12)
        target["BTCUSDT"] *= scale
        target["ETHUSDT"] *= scale
        tot_w = target["BTCUSDT"] + target["ETHUSDT"]

    btc_bps = _safe_metric(metrics_by_symbol, "BTCUSDT", "mean_bps_7d")
    eth_bps = _safe_metric(metrics_by_symbol, "ETHUSDT", "mean_bps_7d")
    if tot_w > 0.0:
        w_bps = (
            target["BTCUSDT"] * btc_bps + target["ETHUSDT"] * eth_bps
        ) / max(tot_w, 1e-12)
        ann_yield_pct = w_bps * 1e-4 * SETTLEMENTS_PER_YEAR * cfg.allocation_per_leg * 100.0
        status = "active"
        reason = f"Deploying {tot_w * 100:.1f}% idle cash into delta-neutral carry ({ann_yield_pct:.1f}% capital APR)"
    else:
        ann_yield_pct = 0.0
        status = "standby"
        reason = f"Idle cash held in USDT (7d funding BTC {btc_bps:+.2f} / ETH {eth_bps:+.2f} bps/8h)"

    return {
        "target_carry_weights": {k: round(v, 6) for k, v in target.items()},
        "total_carry_weight": round(tot_w, 6),
        "actions": actions,
        "status": status,
        "reason": reason,
        "btc_funding_8h_bps": round(btc_bps, 4),
        "eth_funding_8h_bps": round(eth_bps, 4),
        "annualized_yield_pct": round(ann_yield_pct, 2),
    }


def _safe_metric(metrics_by_symbol: dict[str, dict[str, Any]], sym: str, key: str) -> float:
    val = metrics_by_symbol.get(sym, {}).get(key, 0.0)
    try:
        f = float(val)
        return f if math.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# Live Binance Public USD-M Funding Fetcher (Offline-Safe)
# ---------------------------------------------------------------------------


ALLOWED_HOSTS = frozenset({"api.binance.com", "fapi.binance.com"})
MAX_HTTP_BYTES = 4_000_000


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirects blocked ({msg})", headers, fp
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc not in ALLOWED_HOSTS:
        raise ValueError(f"Blocked non-allowlisted URL: {url!r}")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "TradingYote-Portfolio/1.0",
            "Accept": "application/json",
        },
    )
    with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise ValueError(f"Unexpected HTTP status {status}")
        raw = resp.read(MAX_HTTP_BYTES + 1)
        if len(raw) > MAX_HTTP_BYTES:
            raise ValueError("HTTP response exceeded byte limit")
        return json.loads(raw.decode("utf-8"))


def fetch_live_funding(
    symbols: tuple[str, ...] = SYMBOLS,
    *,
    timeout: float = 5.0,
    limit: int = 200,
    cache_dir: Path | str | None = None,
    config: CarryConfig | None = None,
    online: bool = True,
) -> dict[str, Any]:
    """Fetch live Binance USD-M funding rates & premium index with graceful offline fallback.

    Never raises network/HTTP/geo-block errors (including HTTP 451); falls back cleanly
    to local ``work/study/{symbol}-funding.json`` cached history.
    """
    cfg = config or CarryConfig()
    now_ms = int(time.time() * 1000)
    cached_by_sym = {
        sym: load_historical_funding(sym, data_dir=cache_dir, backfill_mark=False)
        for sym in symbols
    }

    settlements_out: dict[str, list[FundingSettlement]] = {}
    metrics_out: dict[str, dict[str, Any]] = {}
    premium_out: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    any_live = False
    any_data = False

    for sym in symbols:
        live_rows: list[FundingSettlement] = []
        pred_rate: float | None = None
        next_ts: int | None = None

        if online:
            try:
                fr_url = (
                    "https://fapi.binance.com/fapi/v1/fundingRate?"
                    + urllib.parse.urlencode({"symbol": sym, "limit": int(limit)})
                )
                raw_list = _http_get_json(fr_url, timeout=timeout)
                if isinstance(raw_list, list):
                    for row in raw_list:
                        ts = int(row["fundingTime"])
                        rate = float(row["fundingRate"])
                        if not math.isfinite(rate):
                            continue
                        mp_s = row.get("markPrice", "")
                        mp: float | None = None
                        if mp_s not in ("", None):
                            mp_val = float(mp_s)
                            if math.isfinite(mp_val) and mp_val > 0.0:
                                mp = mp_val
                        live_rows.append(
                            FundingSettlement(
                                symbol=sym,
                                bucket_ms=normalize_bucket_ms(ts),
                                funding_time_ms=ts,
                                funding_rate=rate,
                                mark_price=mp,
                            )
                        )
                    any_live = True
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError, KeyError) as exc:
                errors[f"{sym}_fundingRate"] = f"{type(exc).__name__}: {exc}"

            try:
                pi_url = (
                    "https://fapi.binance.com/fapi/v1/premiumIndex?"
                    + urllib.parse.urlencode({"symbol": sym})
                )
                pi = _http_get_json(pi_url, timeout=timeout)
                if isinstance(pi, dict):
                    raw_pred = pi.get("lastFundingRate")
                    if raw_pred not in (None, ""):
                        pred_val = float(raw_pred)
                        pred_rate = pred_val if math.isfinite(pred_val) else None
                    next_ts = int(pi["nextFundingTime"]) if pi.get("nextFundingTime") is not None else None
                    mp_pi = float(pi.get("markPrice", 0.0) or 0.0)
                    ip_pi = float(pi.get("indexPrice", 0.0) or 0.0)
                    premium_out[sym] = {
                        "mark_price": mp_pi if math.isfinite(mp_pi) else 0.0,
                        "index_price": ip_pi if math.isfinite(ip_pi) else 0.0,
                        "last_funding_rate": pred_rate,
                        "next_funding_time_ms": next_ts,
                    }
                    any_live = True
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError, KeyError) as exc:
                errors[f"{sym}_premiumIndex"] = f"{type(exc).__name__}: {exc}"

        merged = merge_settlements(cached_by_sym.get(sym, []), live_rows)
        settlements_out[sym] = merged
        if merged:
            any_data = True
        as_of = now_ms if live_rows else (merged[-1].bucket_ms if merged else now_ms)
        metrics_out[sym] = compute_funding_metrics(
            merged,
            as_of_ms=as_of,
            config=cfg,
            predicted_next_rate=pred_rate,
            next_funding_time_ms=next_ts,
        )

    if any_live:
        status = FeedStatus.LIVE
    elif any_data:
        status = FeedStatus.CACHED_FALLBACK if online else FeedStatus.HISTORICAL
    else:
        status = FeedStatus.OFFLINE

    return {
        "status": status.value,
        "fetched_at_ms": now_ms,
        "metrics": metrics_out,
        "premium": premium_out,
        "settlements": settlements_out,
        "last_error": "; ".join(f"{k}: {v}" for k, v in errors.items()) if errors else None,
    }
