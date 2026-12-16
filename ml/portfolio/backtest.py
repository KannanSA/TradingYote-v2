"""Minute-accurate portfolio backtester & expanding walk-forward validator.

Executes causal 4-hour spot signals (``signals.py``), optional delta-neutral
funding carry (``carry.py``), and portfolio risk guardrails (``risk.py``) on
TradingYote's ``work/study/`` dataset with:
- Exact minute-level execution lag (lag=1 min base, lag=5 min stress) from
  ``BTCUSDT.price.npy`` / ``ETHUSDT.price.npy``
- Exact minute-close drawdown verification across every minute of the simulation
- Realistic costs:
  * Base:   spot fee 10 bps, perp fee 5 bps, slippage 2 bps, lag 1 min
  * Stress: spot fee 15 bps, perp fee 10 bps, slippage 5 bps, lag 5 min
- Zero leverage invariant enforced at every bar (spot gross + carry capital <= 1.0)

CLI:
  python ml/portfolio/backtest.py --write
  python ml/portfolio/backtest.py --json --profile balanced --capital 641.25 --carry 0 --stress 0 --start 2020-01-01
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

# Allow execution both as `python -m ml.portfolio.backtest` and `python ml/portfolio/backtest.py`
if __package__ in (None, ""):
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from ml.portfolio.carry import (
    AlignedFunding,
    CarryConfig,
    EIGHT_HOURS_MS,
    STUDY_DIR,
    align_funding_to_4h,
    load_all_historical_funding,
    _signal_passes_entry,
    _signal_triggers_exit,
)
from ml.portfolio.risk import PortfolioRiskConfig, RiskState, apply_risk_overlay
from ml.portfolio.signals import (
    BARS_PER_DAY,
    BAR_MS,
    MarketBars,
    PROFILES,
    ROOT,
    START_MS,
    SYMBOLS,
    align_for_replay,
    compute_signals_from_bars,
    ffill_2d,
    get_profile,
    load_bars_from_summary,
)

PORTFOLIO_DIR = Path(os.environ.get("YOTE_PORTFOLIO", ROOT / "work/portfolio"))
DEFAULT_CAPITAL = 641.25
START_DT = np.datetime64("2017-08-17T00:00")
END_DT = np.datetime64("2026-12-15T00:00")
STEP_TD = np.timedelta64(240, "m")


@dataclass(frozen=True)
class CostModel:
    """Execution cost and latency parameters."""

    spot_fee: float  # Decimal (e.g. 0.0010 = 10 bps)
    perp_fee: float  # Decimal (e.g. 0.0005 = 5 bps)
    slippage: float  # Decimal (e.g. 0.0002 = 2 bps)
    lag_minutes: int  # Execution delay after 4h bar open

    @classmethod
    def base(cls) -> CostModel:
        return cls(spot_fee=0.0010, perp_fee=0.0005, slippage=0.0002, lag_minutes=1)

    @classmethod
    def stress(cls) -> CostModel:
        return cls(spot_fee=0.0015, perp_fee=0.0010, slippage=0.0005, lag_minutes=5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spot_fee_bps": round(self.spot_fee * 1e4, 2),
            "perp_fee_bps": round(self.perp_fee * 1e4, 2),
            "slippage_bps": round(self.slippage * 1e4, 2),
            "lag_minutes": self.lag_minutes,
        }


class StudyDataset:
    """Cached loader for ``work/study/`` 4h summaries, 1m price tapes, and 8h funding."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else STUDY_DIR
        self.bars: MarketBars = load_bars_from_summary(self.data_dir)
        self.n_bars: int = self.bars.n_bars
        self.times: np.ndarray = START_DT + np.arange(self.n_bars) * STEP_TD
        self.px: tuple[np.ndarray, np.ndarray] = (
            np.load(self.data_dir / "BTCUSDT.price.npy", mmap_mode="r"),
            np.load(self.data_dir / "ETHUSDT.price.npy", mmap_mode="r"),
        )
        if len(self.px[0]) != self.n_bars * 240 or len(self.px[1]) != self.n_bars * 240:
            raise ValueError("price.npy length does not match summary.npz 4h bar count")

        self.funding_raw = load_all_historical_funding(self.data_dir, backfill_mark=False)
        self.funding: AlignedFunding = align_funding_to_4h(self.bars.open_time_ms, self.funding_raw)
        self._price_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._signal_cache: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}

    def bar_index(self, iso_date: str) -> int:
        dt = np.datetime64(iso_date)
        idx = int((dt - START_DT) // STEP_TD)
        return max(0, min(self.n_bars, idx))

    def prices_for_lag(self, lag_minutes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(exec_open, bar_close_ffill, bar_last)`` arrays of shape ``(T, 2)``."""
        if lag_minutes not in self._price_cache:
            if not (0 < lag_minutes < 235):
                raise ValueError(f"lag_minutes must be in (0, 235), got {lag_minutes}")
            op = np.column_stack([p[lag_minutes::240, 0] for p in self.px]).astype(np.float64)
            cl = ffill_2d(np.column_stack([p[239::240, 3] for p in self.px]).astype(np.float64))
            last = np.column_stack([p[235::240, 0] for p in self.px]).astype(np.float64)
            self._price_cache[lag_minutes] = (op, cl, last)
        return self._price_cache[lag_minutes]

    def signals_for_profile(self, profile: str) -> tuple[np.ndarray, dict[str, Any]]:
        key = get_profile(profile).name
        if key not in self._signal_cache:
            self._signal_cache[key] = compute_signals_from_bars(self.bars, profile=key)
        return self._signal_cache[key]


@lru_cache(maxsize=2)
def get_study_dataset(data_dir: str | None = None) -> StudyDataset:
    return StudyDataset(Path(data_dir) if data_dir else None)


# ---------------------------------------------------------------------------
# Minute-Accurate Portfolio Simulation Engine
# ---------------------------------------------------------------------------


def _compute_minute_max_dd(
    dataset: StudyDataset,
    start: int,
    end: int,
    lag: int,
    initial_capital: float,
    pre_cash: np.ndarray,
    pre_qty: np.ndarray,
    pre_carry: np.ndarray,
    post_cash: np.ndarray,
    post_qty: np.ndarray,
    post_carry: np.ndarray,
) -> float:
    """Compute exact minute-close maximum drawdown across every 1m bar in ``[start, end)``."""
    n = end - start
    if n <= 0:
        return 0.0

    chunk_bars = 2048
    running_peak = float(initial_capital)
    max_dd = 0.0
    last_px = np.array([np.nan, np.nan], dtype=np.float64)

    # Seed last_px from bar immediately before start if available
    if start > 0:
        prev_m = start * 240 - 1
        for j in (0, 1):
            v = float(dataset.px[j][prev_m, 3])
            if math.isfinite(v) and v > 0.0:
                last_px[j] = v

    for offset in range(0, n, chunk_bars):
        cnt = min(chunk_bars, n - offset)
        b0 = start + offset
        b1 = b0 + cnt
        m0 = b0 * 240
        m1 = b1 * 240

        c0 = np.array(dataset.px[0][m0:m1, 3], dtype=np.float64, copy=True)
        c1 = np.array(dataset.px[1][m0:m1, 3], dtype=np.float64, copy=True)
        c_pair = np.column_stack([c0, c1])

        # Forward-fill missing minute closes causally using carried-over last_px
        if math.isfinite(last_px[0]) and not math.isfinite(c_pair[0, 0]):
            c_pair[0, 0] = last_px[0]
        if math.isfinite(last_px[1]) and not math.isfinite(c_pair[0, 1]):
            c_pair[0, 1] = last_px[1]
        c_pair = ffill_2d(c_pair)
        if np.isfinite(c_pair[-1, 0]):
            last_px[0] = float(c_pair[-1, 0])
        if np.isfinite(c_pair[-1, 1]):
            last_px[1] = float(c_pair[-1, 1])

        c_3d = c_pair.reshape(cnt, 240, 2)

        # Build per-minute holdings for [0..lag-1] (pre-trade) and [lag..239] (post-trade)
        eq_block = np.empty((cnt, 240), dtype=np.float64)

        if lag > 0:
            q0_pre = pre_qty[offset : offset + cnt, None, 0]
            q1_pre = pre_qty[offset : offset + cnt, None, 1]
            eq_block[:, :lag] = (
                pre_cash[offset : offset + cnt, None]
                + pre_carry[offset : offset + cnt, None]
                + np.where(q0_pre > 0.0, q0_pre * c_3d[:, :lag, 0], 0.0)
                + np.where(q1_pre > 0.0, q1_pre * c_3d[:, :lag, 1], 0.0)
            )
        q0_post = post_qty[offset : offset + cnt, None, 0]
        q1_post = post_qty[offset : offset + cnt, None, 1]
        eq_block[:, lag:] = (
            post_cash[offset : offset + cnt, None]
            + post_carry[offset : offset + cnt, None]
            + np.where(q0_post > 0.0, q0_post * c_3d[:, lag:, 0], 0.0)
            + np.where(q1_post > 0.0, q1_post * c_3d[:, lag:, 1], 0.0)
        )

        flat_eq = eq_block.ravel()
        finite_mask = np.isfinite(flat_eq) & (flat_eq > 0.0)
        if np.any(finite_mask):
            valid_eq = flat_eq[finite_mask]
            peaks = np.maximum.accumulate(np.maximum(valid_eq, running_peak))
            chunk_dd = float(np.max(1.0 - valid_eq / peaks))
            if chunk_dd > max_dd:
                max_dd = chunk_dd
            running_peak = float(peaks[-1])

    return max_dd


def simulate_benchmark_50_50(
    dataset: StudyDataset,
    start: int,
    end: int,
    *,
    capital: float = DEFAULT_CAPITAL,
    cost: CostModel | None = None,
) -> dict[str, Any]:
    """Simulate 50/50 BTC/ETH Buy & Hold on the exact same prices, lag, and costs."""
    cm = cost or CostModel.base()
    op_all, cl_all, last_all = dataset.prices_for_lag(cm.lag_minutes)
    op = op_all[start:end]
    cl = cl_all[start:end]
    last = last_all[start:end]
    n = end - start

    cash = float(capital)
    qty = np.zeros(2, dtype=np.float64)
    bought = False
    eq = np.empty(n, dtype=np.float64)
    pre_cash = np.empty(n, dtype=np.float64)
    pre_qty = np.empty((n, 2), dtype=np.float64)
    post_cash = np.empty(n, dtype=np.float64)
    post_qty = np.empty((n, 2), dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    for i in range(n):
        pre_cash[i] = cash
        pre_qty[i] = qty
        if not bought and np.isfinite(op[i]).all() and (op[i] > 0.0).all():
            per_asset_budget = cash / 2.0
            for j in (0, 1):
                q = per_asset_budget / (op[i, j] * (1.0 + cm.slippage) * (1.0 + cm.spot_fee))
                gross = q * op[i, j] * (1.0 + cm.slippage)
                cash -= gross * (1.0 + cm.spot_fee)
                qty[j] += q
            cash = max(0.0, cash)
            bought = True

        # Record post-trade holdings BEFORE final minute-235 liquidation so _compute_minute_max_dd
        # reflects actual intrabar holdings from lag..235 accurately.
        post_cash[i] = cash
        post_qty[i] = qty

        if i == n - 1 and bought:
            for j in (0, 1):
                if qty[j] > 0.0:
                    px_exit = (
                        last[i, j]
                        if math.isfinite(last[i, j]) and last[i, j] > 0.0
                        else cl[i, j]
                    )
                    if math.isfinite(px_exit) and px_exit > 0.0:
                        gross = qty[j] * px_exit * (1.0 - cm.slippage)
                        cash += gross * (1.0 - cm.spot_fee)
                        qty[j] = 0.0

        v0 = qty[0] * cl[i, 0] if qty[0] > 0.0 and math.isfinite(cl[i, 0]) else 0.0
        v1 = qty[1] * cl[i, 1] if qty[1] > 0.0 and math.isfinite(cl[i, 1]) else 0.0
        eq[i] = cash + v0 + v1

    minute_dd = _compute_minute_max_dd(
        dataset, start, end, cm.lag_minutes, capital, pre_cash, pre_qty, zeros, post_cash, post_qty, zeros
    )
    bar_dd = float(np.max(1.0 - eq / np.maximum.accumulate(np.r_[capital, eq])[1:])) if n else 0.0
    return {
        "equity": eq,
        "bar_max_dd": bar_dd,
        "minute_max_dd": minute_dd,
        "max_dd": max(bar_dd, minute_dd),
    }


def simulate_portfolio(
    dataset: StudyDataset,
    *,
    profile: str = "balanced",
    start_date: str = "2020-01-01",
    end_date: str = "2026-12-15",
    capital: float = DEFAULT_CAPITAL,
    allow_carry: bool = False,
    stress: bool = False,
    include_curve: bool = True,
    risk_config: PortfolioRiskConfig | None = None,
    carry_config: CarryConfig | None = None,
) -> dict[str, Any]:
    """Run exact causal minute-lag portfolio simulation over ``[start_date, end_date)``."""
    spec = get_profile(profile)
    start = dataset.bar_index(start_date)
    end = dataset.bar_index(end_date)
    if end <= start + 6:
        raise ValueError(f"Simulation window too short: {start_date}..{end_date} ({end - start} bars)")

    cm = CostModel.stress() if stress else CostModel.base()
    rcfg = risk_config or PortfolioRiskConfig.from_profile(spec)
    ccfg = carry_config or CarryConfig(
        allow_carry=bool(allow_carry),
        spot_fee_bps=cm.spot_fee * 1e4,
        perp_fee_bps=cm.perp_fee * 1e4,
        slip_bps=cm.slippage * 1e4,
    )
    if carry_config is not None and carry_config.allow_carry != bool(allow_carry):
        ccfg = CarryConfig(**{**carry_config.__dict__, "allow_carry": bool(allow_carry)})

    # Compute strictly causal post-close spot targets over full history, then shift by 1 bar
    # so bar t open trades strictly on completed bars <= t - 1!
    raw_targets_full, latest_diag = dataset.signals_for_profile(spec.name)
    w_exec_full = align_for_replay(raw_targets_full)
    w_exec = w_exec_full[start:end]

    op_all, cl_all, last_all = dataset.prices_for_lag(cm.lag_minutes)
    op = op_all[start:end]
    cl = cl_all[start:end]
    last = last_all[start:end]
    times = dataset.times[start:end]
    grid_ms = dataset.bars.open_time_ms[start:end]

    # Funding arrays on [start:end] (already strictly causal: trailing_* < open_time_ms[t])
    f_rate = dataset.funding.settlement_rate[start:end]
    f_has = dataset.funding.has_settlement[start:end]
    f_valid = dataset.funding.valid_funding[start:end]
    f_t7 = dataset.funding.trailing_7d_bps[start:end]
    f_t14 = dataset.funding.trailing_14d_bps[start:end]
    f_t30 = dataset.funding.trailing_30d_bps[start:end]
    f_t60 = dataset.funding.trailing_60d_bps[start:end]

    n = end - start
    cash = float(capital)
    qty = np.zeros(2, dtype=np.float64)
    carry_cap = np.zeros(2, dtype=np.float64)  # Total USDT in each asset's carry sub-account
    carry_qty = np.zeros(2, dtype=np.float64)  # Matched long spot / short perp coin quantity
    carry_entry_px = np.zeros(2, dtype=np.float64)  # Weighted average entry price of carry leg
    carry_margin = np.zeros(2, dtype=np.float64)  # Isolated USDT collateral backing short perp
    carry_open = [False, False]
    carry_entry_bar = [0, 0]
    carry_last_trade_bar = [-9999, -9999]
    tenor_bars = ccfg.tenor_days * BARS_PER_DAY
    alloc_leg = ccfg.allocation_per_leg
    bar_highs = dataset.bars.high[start:end]

    risk_state = RiskState(peak_equity=float(capital))

    eq = np.empty(n, dtype=np.float64)
    spot_w_hist = np.empty(n, dtype=np.float64)
    carry_w_hist = np.empty(n, dtype=np.float64)

    pre_cash = np.empty(n, dtype=np.float64)
    pre_qty = np.empty((n, 2), dtype=np.float64)
    pre_carry = np.empty(n, dtype=np.float64)
    post_cash = np.empty(n, dtype=np.float64)
    post_qty = np.empty((n, 2), dtype=np.float64)
    post_carry = np.empty(n, dtype=np.float64)

    total_fees = 0.0
    total_slip = 0.0
    total_funding = 0.0
    spot_fills = 0
    carry_trades = 0
    carry_margin_exits = 0
    carry_margin_breaches = 0
    stale_bars = 0

    for i in range(n):
        # 1. Credit 8h funding settlements & verify isolated short-perp margin ratio
        margin_exit_req = [False, False]
        if ccfg.allow_carry:
            for j in (0, 1):
                if carry_cap[j] > 0.0 and carry_qty[j] > 0.0:
                    mark_px = (
                        op[i, j]
                        if math.isfinite(op[i, j]) and op[i, j] > 0.0
                        else carry_entry_px[j]
                    )
                    if f_has[i, j]:
                        credit = carry_qty[j] * mark_px * float(f_rate[i, j])
                        carry_margin[j] = max(0.0, carry_margin[j] + credit)
                        carry_cap[j] = max(0.0, carry_cap[j] + credit)
                        total_funding += credit
                    hi_px = (
                        float(bar_highs[i, j])
                        if math.isfinite(bar_highs[i, j]) and bar_highs[i, j] > 0.0
                        else mark_px
                    )
                    notional_hi = carry_qty[j] * hi_px
                    if notional_hi > 0.0:
                        short_equity = carry_margin[j] + carry_qty[j] * (carry_entry_px[j] - hi_px)
                        m_ratio = short_equity / notional_hi
                        if m_ratio <= ccfg.margin_breach_ratio:
                            carry_margin_breaches += 1
                            margin_exit_req[j] = True
                        elif m_ratio < ccfg.margin_exit_ratio:
                            margin_exit_req[j] = True

        pre_cash[i] = cash
        pre_qty[i] = qty
        pre_carry[i] = float(carry_cap.sum())

        px_ok = bool(np.isfinite(op[i]).all() and (op[i] > 0.0).all())
        if px_ok:
            eq_open = cash + qty[0] * op[i, 0] + qty[1] * op[i, 1] + float(carry_cap.sum())
            curr_spot_w = np.array(
                [qty[0] * op[i, 0] / eq_open, qty[1] * op[i, 1] / eq_open], dtype=np.float64
            ) if eq_open > 0.0 else np.zeros(2, dtype=np.float64)

            # 2. Apply causal risk overlay (hysteretic DD brake, caps, rebalance deadband)
            approved_w, risk_state, risk_info = apply_risk_overlay(
                w_exec[i],
                curr_spot_w,
                equity=eq_open,
                state=risk_state,
                config=rcfg,
            )

            # 3. Determine causal carry target weights on idle cash
            target_carry_cap = np.zeros(2, dtype=np.float64)
            if ccfg.allow_carry and i < n - 1:
                idle_w = max(0.0, 1.0 - float(approved_w.sum()))
                budget_w = min(idle_w, ccfg.max_carry_capital_weight)
                is_settlement = (int(grid_ms[i]) % EIGHT_HOURS_MS) == 0

                desired_open = [carry_open[0], carry_open[1]]
                for j in (0, 1):
                    if not f_valid[i, j]:
                        desired_open[j] = False
                        continue
                    m7 = float(f_t7[i, j])
                    m14 = float(f_t14[i, j])
                    m30 = float(f_t30[i, j])
                    m60 = float(f_t60[i, j])
                    if carry_open[j]:
                        tenor_hit = (i - carry_entry_bar[j]) >= tenor_bars
                        if _signal_triggers_exit(m7, m14, m30, m60, ccfg) or (tenor_hit and not is_settlement):
                            desired_open[j] = False
                    else:
                        if (not is_settlement) and _signal_passes_entry(m7, m14, m30, m60, ccfg):
                            desired_open[j] = True

                elig = [j for j in (0, 1) if desired_open[j]]
                tgt_cw = np.zeros(2, dtype=np.float64)
                if elig and budget_w >= 0.05:
                    if len(elig) == 1:
                        tgt_cw[elig[0]] = min(budget_w, ccfg.max_single_asset_carry_capital_weight)
                    else:
                        half = min(0.5 * budget_w, ccfg.max_single_asset_carry_capital_weight)
                        tgt_cw[0] = half
                        tgt_cw[1] = half

                # Deadband & cooldown stabilization on open carry positions to avoid 38-60 bps RT churn
                curr_cw = carry_cap / max(eq_open, 1e-12)
                for j in (0, 1):
                    if carry_open[j] and desired_open[j]:
                        diff_w = tgt_cw[j] - curr_cw[j]
                        if diff_w > 0.0:
                            # Only expand carry if excess idle cash is large AND cooldown elapsed
                            if (
                                diff_w < ccfg.min_add_weight
                                or (i - carry_last_trade_bar[j]) < ccfg.min_trade_cooldown_bars
                            ):
                                tgt_cw[j] = curr_cw[j]
                        elif diff_w < 0.0:
                            # Only shrink carry if spot actually needs the cash (handled below) or diff is large
                            if abs(diff_w) < ccfg.reclaim_deadband_weight:
                                tgt_cw[j] = curr_cw[j]

                # Strictly enforce zero-leverage invariant: approved_w.sum() + tgt_cw.sum() <= 1.0
                if float(tgt_cw.sum()) > idle_w:
                    tgt_cw *= idle_w / max(float(tgt_cw.sum()), 1e-12)
                tgt_cw = np.where(tgt_cw < 0.02, 0.0, tgt_cw)
                target_carry_cap = tgt_cw * eq_open

            # 4a. Unwind or shrink carry first to free cash for spot if needed
            if ccfg.allow_carry:
                for j in (0, 1):
                    if margin_exit_req[j] and carry_cap[j] > 0.0:
                        target_carry_cap[j] = 0.0
                        carry_margin_exits += 1
                    if carry_cap[j] > target_carry_cap[j] + 1e-6:
                        reduce_amt = carry_cap[j] - target_carry_cap[j]
                        frac = min(1.0, reduce_amt / max(carry_cap[j], 1e-12))
                        close_qty = carry_qty[j] * frac
                        leg_n = close_qty * op[i, j] if close_qty > 0.0 else reduce_amt * alloc_leg
                        fee = leg_n * (cm.spot_fee + cm.perp_fee)
                        slp = leg_n * (2.0 * cm.slippage)
                        cash += max(0.0, reduce_amt - fee - slp)
                        carry_cap[j] = max(0.0, carry_cap[j] - reduce_amt)
                        carry_qty[j] = max(0.0, carry_qty[j] - close_qty)
                        carry_margin[j] = max(0.0, carry_margin[j] * (1.0 - frac))
                        total_fees += fee
                        total_slip += slp
                        carry_trades += 1
                        carry_last_trade_bar[j] = i
                        if carry_cap[j] <= 1e-6:
                            carry_cap[j] = 0.0
                            carry_qty[j] = 0.0
                            carry_entry_px[j] = 0.0
                            carry_margin[j] = 0.0
                            carry_open[j] = False

            # 4b. Execute directional spot sells first, then buys capped by available cash
            if risk_info["rebalanced"]:
                # Recompute equity after any carry unwind fees
                eq_exec = cash + qty[0] * op[i, 0] + qty[1] * op[i, 1] + float(carry_cap.sum())
                need = np.zeros(2, dtype=np.float64)
                total_buy_cost = 0.0

                for j in (0, 1):
                    delta_q = (eq_exec * approved_w[j] / op[i, j]) - qty[j]
                    if delta_q < -1e-12:
                        sell_q = min(qty[j], -delta_q)
                        gross = sell_q * op[i, j] * (1.0 - cm.slippage)
                        fee = gross * cm.spot_fee
                        slp = sell_q * op[i, j] * cm.slippage
                        cash += gross - fee
                        qty[j] = max(0.0, qty[j] - sell_q)
                        total_fees += fee
                        total_slip += slp
                        spot_fills += 1
                    elif delta_q > 1e-12:
                        need[j] = delta_q
                        total_buy_cost += delta_q * op[i, j] * (1.0 + cm.slippage) * (1.0 + cm.spot_fee)

                if total_buy_cost > 0.0 and cash > 1e-9:
                    ratio = min(1.0, cash / total_buy_cost)
                    for j in (0, 1):
                        buy_q = need[j] * ratio
                        if buy_q > 1e-12:
                            gross = buy_q * op[i, j] * (1.0 + cm.slippage)
                            fee = gross * cm.spot_fee
                            slp = buy_q * op[i, j] * cm.slippage
                            cash -= gross + fee
                            qty[j] += buy_q
                            total_fees += fee
                            total_slip += slp
                            spot_fills += 1
                    cash = max(0.0, cash)

            # 4c. Deploy remaining unencumbered idle cash into carry if approved
            if ccfg.allow_carry and i < n - 1:
                for j in (0, 1):
                    want_add = target_carry_cap[j] - carry_cap[j]
                    min_block = (0.04 * eq_open) if not carry_open[j] else (ccfg.min_add_weight * eq_open)
                    if (
                        want_add >= min_block
                        and cash > 1e-6
                        and (i - carry_last_trade_bar[j]) >= ccfg.min_trade_cooldown_bars
                    ):
                        add_cap = min(want_add, cash)
                        if carry_cap[j] + add_cap >= ccfg.min_carry_capital_usdt or capital < 500.0:
                            leg_n = add_cap * alloc_leg
                            fee = leg_n * (cm.spot_fee + cm.perp_fee)
                            slp = leg_n * (2.0 * cm.slippage)
                            if add_cap > fee + slp:
                                cash -= add_cap
                                net_add = add_cap - fee - slp
                                add_qty = (net_add * alloc_leg) / op[i, j]
                                prev_q = carry_qty[j]
                                new_q = prev_q + add_qty
                                if new_q > 0.0:
                                    carry_entry_px[j] = (
                                        (prev_q * carry_entry_px[j] + add_qty * op[i, j]) / new_q
                                    )
                                carry_qty[j] = new_q
                                carry_margin[j] += net_add * (1.0 - alloc_leg)
                                carry_cap[j] += net_add
                                total_fees += fee
                                total_slip += slp
                                carry_trades += 1
                                carry_last_trade_bar[j] = i
                                if not carry_open[j]:
                                    carry_open[j] = True
                                    carry_entry_bar[j] = i
                cash = max(0.0, cash)
        else:
            stale_bars += 1

        # Record post-trade holdings BEFORE final-bar minute-235 liquidation
        post_cash[i] = cash
        post_qty[i] = qty
        post_carry[i] = float(carry_cap.sum())

        # 5. Final bar liquidation so reported PnL is 100% realized net of exit costs
        if i == n - 1:
            for j in (0, 1):
                if qty[j] > 0.0:
                    px_exit = (
                        last[i, j]
                        if math.isfinite(last[i, j]) and last[i, j] > 0.0
                        else cl[i, j]
                    )
                    if math.isfinite(px_exit) and px_exit > 0.0:
                        gross = qty[j] * px_exit * (1.0 - cm.slippage)
                        fee = gross * cm.spot_fee
                        slp = qty[j] * px_exit * cm.slippage
                        cash += gross - fee
                        qty[j] = 0.0
                        total_fees += fee
                        total_slip += slp
                        spot_fills += 1
                if carry_cap[j] > 0.0:
                    px_exit = (
                        last[i, j]
                        if math.isfinite(last[i, j]) and last[i, j] > 0.0
                        else cl[i, j]
                    )
                    leg_n = (
                        carry_qty[j] * px_exit
                        if carry_qty[j] > 0.0 and math.isfinite(px_exit) and px_exit > 0.0
                        else carry_cap[j] * alloc_leg
                    )
                    fee = leg_n * (cm.spot_fee + cm.perp_fee)
                    slp = leg_n * (2.0 * cm.slippage)
                    cash += max(0.0, carry_cap[j] - fee - slp)
                    carry_cap[j] = 0.0
                    carry_qty[j] = 0.0
                    carry_entry_px[j] = 0.0
                    carry_margin[j] = 0.0
                    carry_open[j] = False
                    total_fees += fee
                    total_slip += slp
                    carry_trades += 1

        v0 = qty[0] * cl[i, 0] if qty[0] > 0.0 and math.isfinite(cl[i, 0]) else 0.0
        v1 = qty[1] * cl[i, 1] if qty[1] > 0.0 and math.isfinite(cl[i, 1]) else 0.0
        bar_eq = cash + v0 + v1 + float(carry_cap.sum())
        eq[i] = bar_eq
        if bar_eq > 0.0:
            spot_w_hist[i] = (v0 + v1) / bar_eq
            carry_w_hist[i] = float(carry_cap.sum()) / bar_eq
        else:
            spot_w_hist[i] = 0.0
            carry_w_hist[i] = 0.0

    # Minute-accurate drawdown check across every 1-minute bar
    bar_dd = float(np.max(1.0 - eq / np.maximum.accumulate(np.r_[capital, eq])[1:]))
    minute_dd = _compute_minute_max_dd(
        dataset,
        start,
        end,
        cm.lag_minutes,
        capital,
        pre_cash,
        pre_qty,
        pre_carry,
        post_cash,
        post_qty,
        post_carry,
    )
    max_dd = max(bar_dd, minute_dd)

    bench = simulate_benchmark_50_50(dataset, start, end, capital=capital, cost=cm)
    metrics = _summarize_metrics(
        eq=eq,
        bench_eq=bench["equity"],
        times=times,
        capital=capital,
        max_dd=max_dd,
        bar_dd=bar_dd,
        minute_dd=minute_dd,
        bench_max_dd=bench["max_dd"],
        dataset=dataset,
        start=start,
        end=end,
        cm=cm,
    )

    result: dict[str, Any] = {
        "profile": spec.name,
        "profile_label": spec.label,
        "start_date": start_date,
        "end_date": end_date,
        "bars": n,
        "allow_carry": bool(allow_carry),
        "stress": bool(stress),
        "cost_model": cm.to_dict(),
        "starting_capital": round(float(capital), 2),
        "ending_equity": round(float(eq[-1]), 2),
        "pnl_usdt": round(float(eq[-1] - capital), 2),
        "total_fees": round(float(total_fees), 4),
        "total_slippage": round(float(total_slip), 4),
        "total_funding_usdt": round(float(total_funding), 4),
        "trades_count": int(spot_fills + carry_trades),
        "spot_fills": int(spot_fills),
        "carry_trades": int(carry_trades),
        "carry_margin_exits": int(carry_margin_exits),
        "carry_margin_breaches": int(carry_margin_breaches),
        "stale_bars": int(stale_bars),
        "avg_spot_exposure_pct": round(float(np.mean(spot_w_hist) * 100.0), 2),
        "avg_carry_exposure_pct": round(float(np.mean(carry_w_hist) * 100.0), 2),
        **metrics,
        "latest_diagnostics": latest_diag,
    }

    if include_curve:
        result["equity_curve"] = _daily_curve(times, eq, bench["equity"], spot_w_hist, carry_w_hist, capital)

    return result


def _period_ends(labels: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[labels[:-1] != labels[1:], True])


def _period_returns(eq: np.ndarray, capital: float, ends: np.ndarray) -> np.ndarray:
    vals = np.r_[capital, eq[ends]]
    return vals[1:] / vals[:-1] - 1.0


def _summarize_metrics(
    *,
    eq: np.ndarray,
    bench_eq: np.ndarray,
    times: np.ndarray,
    capital: float,
    max_dd: float,
    bar_dd: float,
    minute_dd: float,
    bench_max_dd: float,
    dataset: StudyDataset,
    start: int,
    end: int,
    cm: CostModel,
) -> dict[str, Any]:
    n = len(eq)
    years = max(1e-6, n / (365.0 * BARS_PER_DAY))

    net_ret = float(eq[-1] / capital - 1.0)
    bench_net = float(bench_eq[-1] / capital - 1.0)
    cagr = float((eq[-1] / capital) ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0
    bench_cagr = float((bench_eq[-1] / capital) ** (1.0 / years) - 1.0) if bench_eq[-1] > 0 else -1.0

    # Daily returns for Sharpe / Sortino
    day_labels = times.astype("datetime64[D]").astype(np.int64)
    day_ends = _period_ends(day_labels)
    daily_r = _period_returns(eq, capital, day_ends)
    bench_daily_r = _period_returns(bench_eq, capital, day_ends)

    sharpe = _sharpe(daily_r)
    sortino = _sortino(daily_r)
    bench_sharpe = _sharpe(bench_daily_r)
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0

    # Calendar year breakdown
    year_labels = times.astype("datetime64[Y]").astype(np.int64) + 1970
    yr_ends = _period_ends(year_labels)
    yr_strat = _period_returns(eq, capital, yr_ends)
    yr_bench = _period_returns(bench_eq, capital, yr_ends)

    calendar_years: list[dict[str, Any]] = []
    prev_end = 0
    for idx_y, e_i in enumerate(yr_ends):
        yr_num = int(year_labels[e_i])
        seg_start_eq = capital if idx_y == 0 else float(eq[prev_end - 1])
        seg = eq[prev_end : e_i + 1]
        seg_dd = float(np.max(1.0 - seg / np.maximum.accumulate(np.r_[seg_start_eq, seg])[1:]))
        s_r = float(yr_strat[idx_y])
        b_r = float(yr_bench[idx_y])
        calendar_years.append(
            {
                "year": yr_num,
                "strategy_return_pct": round(s_r * 100.0, 2),
                "benchmark_return_pct": round(b_r * 100.0, 2),
                "excess_pct": round((s_r - b_r) * 100.0, 2),
                "max_drawdown_pct": round(seg_dd * 100.0, 2),
                "beats_benchmark": bool(s_r > b_r),
                "positive": bool(s_r > 0.0),
            }
        )
        prev_end = int(e_i) + 1

    # Rolling 365-day windows (monthly start dates, matching arena.rolling())
    rolling_info = _rolling_365d_stats(dataset, eq, times, start, end, capital, cm)

    return {
        "net_return": round(net_ret, 6),
        "net_return_pct": round(net_ret * 100.0, 2),
        "cagr": round(cagr, 6),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_drawdown": round(max_dd, 6),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "bar_max_drawdown_pct": round(bar_dd * 100.0, 2),
        "minute_max_drawdown_pct": round(minute_dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "benchmark_ending_equity": round(float(bench_eq[-1]), 2),
        "benchmark_net_return_pct": round(bench_net * 100.0, 2),
        "benchmark_cagr_pct": round(bench_cagr * 100.0, 2),
        "benchmark_max_drawdown_pct": round(bench_max_dd * 100.0, 2),
        "benchmark_sharpe": round(bench_sharpe, 3),
        "excess_return_pct": round((net_ret - bench_net) * 100.0, 2),
        "wealth_multiple": round(float(eq[-1] / max(bench_eq[-1], 1e-12)), 4),
        "positive_years": int(sum(1 for y in calendar_years if y["positive"])),
        "years_beating_benchmark": int(sum(1 for y in calendar_years if y["beats_benchmark"])),
        "total_years": len(calendar_years),
        "calendar_years": calendar_years,
        "rolling_365d": rolling_info,
    }


def _sharpe(daily_r: np.ndarray) -> float:
    if len(daily_r) < 2:
        return 0.0
    std = float(np.std(daily_r, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(daily_r) / std * math.sqrt(365.0))


def _sortino(daily_r: np.ndarray) -> float:
    if len(daily_r) < 2:
        return 0.0
    downside = np.minimum(daily_r, 0.0)
    down_rms = float(np.sqrt(np.mean(downside * downside)))
    if down_rms <= 1e-12:
        return 0.0
    return float(np.mean(daily_r) / down_rms * math.sqrt(365.0))


def _rolling_365d_stats(
    dataset: StudyDataset,
    eq: np.ndarray,
    times: np.ndarray,
    start: int,
    end: int,
    capital: float,
    cm: CostModel,
) -> dict[str, Any]:
    span = 365 * BARS_PER_DAY
    n = end - start
    if n < span:
        return {
            "windows": 0,
            "win_rate_vs_bh": None,
            "positive_rate": None,
            "median_excess_multiple": None,
            "worst_excess_multiple": None,
        }

    steps = np.arange(0, n - span + 1, BARS_PER_DAY)
    steps = steps[times[steps].astype("datetime64[M]") == times[steps].astype("datetime64[D]")]
    op_all, _, last_all = dataset.prices_for_lag(cm.lag_minutes)
    op = op_all[start:end]
    last = last_all[start:end]

    beg = op[steps]
    fin = last[steps + span - 1]
    ok = np.isfinite(beg + fin).all(axis=1) & (beg > 0.0).all(axis=1)
    steps = steps[ok]
    if len(steps) == 0:
        return {
            "windows": 0,
            "win_rate_vs_bh": None,
            "positive_rate": None,
            "median_excess_multiple": None,
            "worst_excess_multiple": None,
        }

    bh_mult = (
        np.mean(fin[ok] / beg[ok], axis=1)
        * (1.0 - cm.slippage)
        * (1.0 - cm.spot_fee)
        / ((1.0 + cm.slippage) * (1.0 + cm.spot_fee))
    )
    u = np.r_[capital, eq]
    strat_mult = u[steps + span] / u[steps]
    rel = strat_mult / bh_mult

    return {
        "windows": int(len(steps)),
        "win_rate_vs_bh": round(float(np.mean(rel > 1.0)), 4),
        "positive_rate": round(float(np.mean(strat_mult > 1.0)), 4),
        "median_excess_multiple": round(float(np.median(rel)), 4),
        "worst_excess_multiple": round(float(np.min(rel)), 4),
    }


def _daily_curve(
    times: np.ndarray,
    eq: np.ndarray,
    bench_eq: np.ndarray,
    spot_w: np.ndarray,
    carry_w: np.ndarray,
    capital: float,
) -> list[dict[str, Any]]:
    day_labels = times.astype("datetime64[D]").astype(np.int64)
    day_ends = _period_ends(day_labels)
    d_eq = eq[day_ends]
    d_bench = bench_eq[day_ends]
    peaks = np.maximum.accumulate(np.r_[capital, d_eq])[1:]
    dds = (1.0 - d_eq / peaks) * 100.0

    curve: list[dict[str, Any]] = []
    for k, idx in enumerate(day_ends):
        curve.append(
            {
                "date": str(times[idx])[:10],
                "equity": round(float(d_eq[k]), 2),
                "benchmark": round(float(d_bench[k]), 2),
                "drawdown_pct": round(float(-dds[k]), 2),
                "spot_weight": round(float(spot_w[idx]), 4),
                "carry_weight": round(float(carry_w[idx]), 4),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# Strict Causality Self-Test & Full Walk-Forward Suite
# ---------------------------------------------------------------------------


def verify_signal_causality(dataset: StudyDataset, profile: str = "balanced") -> dict[str, Any]:
    """Verify bit-exact truncation invariance: future bars cannot affect past weights."""
    full_w, _ = dataset.signals_for_profile(profile)
    checkpoints = [1500, 6000, 14000]
    max_abs_diff = 0.0
    checked: list[int] = []
    for k in checkpoints:
        if k >= dataset.n_bars:
            continue
        sub_bars = MarketBars(
            open=dataset.bars.open[:k],
            high=dataset.bars.high[:k],
            low=dataset.bars.low[:k],
            close=dataset.bars.close[:k],
            volume=dataset.bars.volume[:k],
            taker_buy=dataset.bars.taker_buy[:k],
            valid=dataset.bars.valid[:k],
            open_time_ms=dataset.bars.open_time_ms[:k],
        )
        sub_w, _ = compute_signals_from_bars(sub_bars, profile=profile)
        diff = float(np.max(np.abs(sub_w - full_w[:k])))
        max_abs_diff = max(max_abs_diff, diff)
        checked.append(k)
    return {
        "passed": bool(max_abs_diff <= 1e-12),
        "max_abs_diff": max_abs_diff,
        "checkpoints": checked,
    }


WALKFORWARD_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2020_2026", "2020-01-01", "2026-12-15"),
    ("2018_2026", "2018-01-01", "2026-12-15"),
    ("2022_2026", "2022-01-01", "2026-12-15"),
    ("2025_2026", "2025-01-01", "2026-12-15"),
)


def run_walkforward_suite(
    dataset: StudyDataset | None = None,
    *,
    capital: float = DEFAULT_CAPITAL,
) -> dict[str, Any]:
    """Run full expanding walk-forward validation across all 3 profiles, carry modes, and cost regimes."""
    ds = dataset or get_study_dataset()
    causality = verify_signal_causality(ds, profile="balanced")

    profiles_out: dict[str, Any] = {}
    for pname, pspec in PROFILES.items():
        variants: dict[str, Any] = {}
        for mode_name, allow_carry in (("spot_only", False), ("spot_plus_carry", True)):
            windows_out: dict[str, Any] = {}
            for w_key, w_start, w_end in WALKFORWARD_WINDOWS:
                base_res = simulate_portfolio(
                    ds,
                    profile=pname,
                    start_date=w_start,
                    end_date=w_end,
                    capital=capital,
                    allow_carry=allow_carry,
                    stress=False,
                    include_curve=(w_key == "2020_2026"),
                )
                stress_res = simulate_portfolio(
                    ds,
                    profile=pname,
                    start_date=w_start,
                    end_date=w_end,
                    capital=capital,
                    allow_carry=allow_carry,
                    stress=True,
                    include_curve=False,
                )
                # Strip redundant latest_diagnostics from nested window rows to keep JSON crisp
                base_res.pop("latest_diagnostics", None)
                stress_res.pop("latest_diagnostics", None)
                windows_out[w_key] = {
                    "base": base_res,
                    "stress": stress_res,
                }
            variants[mode_name] = windows_out
        profiles_out[pname] = {
            "spec": pspec.to_dict(),
            "variants": variants,
        }

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capital": round(float(capital), 2),
        "symbols": list(SYMBOLS),
        "methodology": (
            "Fixed economically grounded 3-sleeve causal 4h engine (Multi-Horizon Trend, "
            "Relative-Strength + Order-Flow Rotation, Uptrend Pullback Rebound) with continuous "
            "covariance vol targeting, asymmetric crash brake, hysteretic DD guardrail, and "
            "optional zero-leverage delta-neutral funding carry. Zero parameter optimization on "
            "holdout dates; minute-accurate execution lag and minute-close drawdown verification."
        ),
        "causality_check": causality,
        "windows": {k: {"start": s, "end": e} for k, s, e in WALKFORWARD_WINDOWS},
        "profiles": profiles_out,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _parse_bool_flag(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean 0/1/true/false, got {val!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TradingYote causal portfolio backtester & walk-forward validator."
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Run full 3-profile walk-forward suite and write work/portfolio/walkforward.json.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=PORTFOLIO_DIR / "walkforward.json",
        help="Output JSON path used with --write.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print single simulation report as JSON to stdout (for /api/portfolio/simulate).",
    )
    p.add_argument(
        "--profile",
        type=str,
        default="balanced",
        choices=tuple(PROFILES.keys()),
        help="Risk profile name.",
    )
    p.add_argument(
        "--capital",
        type=float,
        default=DEFAULT_CAPITAL,
        help="Starting capital in USDT.",
    )
    p.add_argument(
        "--carry",
        type=_parse_bool_flag,
        default=False,
        help="Enable delta-neutral funding carry overlay (0/1, default 0).",
    )
    p.add_argument(
        "--stress",
        type=_parse_bool_flag,
        default=False,
        help="Use stressed costs & 5-minute execution lag (0/1, default 0).",
    )
    p.add_argument(
        "--start",
        type=str,
        default="2020-01-01",
        help="Simulation start date (YYYY-MM-DD).",
    )
    p.add_argument(
        "--end",
        type=str,
        default="2026-12-15",
        help="Simulation end date (YYYY-MM-DD).",
    )
    p.add_argument(
        "--no-curve",
        action="store_true",
        help="Omit daily equity_curve array from --json output.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ds = get_study_dataset()

    if args.write:
        suite = run_walkforward_suite(ds, capital=args.capital)
        _atomic_write_json(args.output, suite)
        if args.json:
            print(json.dumps(suite, allow_nan=False))
        else:
            print(f"Wrote walk-forward suite to {args.output}")
            print(f"Causality check: {suite['causality_check']}")
            for pname, pdata in suite["profiles"].items():
                spot_20 = pdata["variants"]["spot_only"]["2020_2026"]["base"]
                carry_20 = pdata["variants"]["spot_plus_carry"]["2020_2026"]["base"]
                print(
                    f"  {pname:12s} 2020-26 | "
                    f"Spot: {spot_20['net_return_pct']:+7.2f}% (CAGR {spot_20['cagr_pct']:+5.2f}%, "
                    f"DD {spot_20['max_drawdown_pct']:5.2f}%, Sharpe {spot_20['sharpe']:.2f}) | "
                    f"+Carry: {carry_20['net_return_pct']:+7.2f}% (DD {carry_20['max_drawdown_pct']:5.2f}%)"
                )
        return 0

    report = simulate_portfolio(
        ds,
        profile=args.profile,
        start_date=args.start,
        end_date=args.end,
        capital=args.capital,
        allow_carry=args.carry,
        stress=args.stress,
        include_curve=not args.no_curve,
    )
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print(
            f"[{report['profile']}] {report['start_date']}..{report['end_date']} "
            f"(carry={report['allow_carry']}, stress={report['stress']}) -> "
            f"Net {report['net_return_pct']:+.2f}% | CAGR {report['cagr_pct']:+.2f}% | "
            f"MaxDD {report['max_drawdown_pct']:.2f}% (min {report['minute_max_drawdown_pct']:.2f}%) | "
            f"Sharpe {report['sharpe']:.2f} | BH {report['benchmark_net_return_pct']:+.2f}% "
            f"(DD {report['benchmark_max_drawdown_pct']:.2f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
