"""Portfolio-level risk guardrails for TradingYote.

Implements:
- Smooth running-equity drawdown brake with hysteresis (instant de-risking on
  drawdown, smooth hysteretic recovery to prevent whipsaw).
- Per-asset and portfolio gross exposure caps (hard zero-leverage invariant <= 1.0).
- Rebalance deadband (>= 4% weight delta) to eliminate fee/slippage churn while
  never blocking full exits or kill-switch flattening.
- Optional Qwen news consensus risk scaling: negative Qwen sentiment scales down
  NEW buys by 50% without forcing panic sells or blocking exits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from .signals import ProfileSpec, get_profile


@dataclass(frozen=True)
class PortfolioRiskConfig:
    """Configuration for portfolio-level risk overlay guardrails."""

    max_single_asset: float = 0.60
    max_gross: float = 0.85
    dd_soft: float = 0.12  # Drawdown threshold where linear de-risking begins
    dd_hard: float = 0.22  # Drawdown threshold where dd_floor is reached
    dd_floor: float = 0.45  # Minimum risk multiplier at/beyond dd_hard (avoids cash-lock)
    dd_recovery_hysteresis: float = 0.02  # Required DD improvement before scaling up
    dd_recovery_alpha: float = 0.15  # Smooth recovery speed per 4h bar
    control_peak_halflife_bars: int = 720  # ~120-day HWM memory to prevent permanent cash-lock
    rebalance_deadband: float = 0.04  # Minimum weight change (4%) to trigger rebalance
    qwen_negative_threshold: float = -0.30  # Sentiment threshold to throttle new buys
    qwen_buy_scale: float = 0.50  # Multiplier on incremental buys when Qwen is negative

    def __post_init__(self) -> None:
        if not (0.0 < self.max_gross <= 1.0):
            raise ValueError(f"max_gross must be in (0, 1.0], got {self.max_gross}")
        if not (0.0 < self.max_single_asset <= 1.0):
            raise ValueError(f"max_single_asset must be in (0, 1.0], got {self.max_single_asset}")
        if not (0.0 <= self.dd_soft < self.dd_hard <= 1.0):
            raise ValueError(f"Expected 0 <= dd_soft < dd_hard <= 1, got {self.dd_soft}, {self.dd_hard}")
        if not (0.0 <= self.dd_floor <= 1.0):
            raise ValueError(f"dd_floor must be in [0, 1], got {self.dd_floor}")
        if self.rebalance_deadband < 0.0:
            raise ValueError(f"rebalance_deadband must be >= 0, got {self.rebalance_deadband}")

    @classmethod
    def from_profile(cls, profile: str | ProfileSpec = "balanced") -> PortfolioRiskConfig:
        spec = get_profile(profile)
        return cls(
            max_single_asset=spec.max_single_asset,
            max_gross=spec.max_gross,
            dd_soft=spec.dd_soft,
            dd_hard=spec.dd_hard,
            dd_floor=spec.dd_floor,
            rebalance_deadband=spec.rebalance_deadband,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_single_asset": self.max_single_asset,
            "max_gross": self.max_gross,
            "dd_soft": self.dd_soft,
            "dd_hard": self.dd_hard,
            "dd_floor": self.dd_floor,
            "dd_recovery_hysteresis": self.dd_recovery_hysteresis,
            "dd_recovery_alpha": self.dd_recovery_alpha,
            "rebalance_deadband": self.rebalance_deadband,
            "qwen_negative_threshold": self.qwen_negative_threshold,
            "qwen_buy_scale": self.qwen_buy_scale,
        }


@dataclass
class RiskState:
    """Stateful causal tracker for equity peak and hysteretic drawdown brake."""

    peak_equity: float
    dd_scalar: float = 1.0
    brake_peak_dd: float = 0.0
    max_drawdown: float = 0.0
    control_peak_equity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_equity": round(self.peak_equity, 6),
            "control_peak_equity": round(
                self.control_peak_equity if self.control_peak_equity is not None else self.peak_equity, 6
            ),
            "dd_scalar": round(self.dd_scalar, 6),
            "brake_peak_dd": round(self.brake_peak_dd, 6),
            "max_drawdown": round(self.max_drawdown, 6),
        }


def compute_raw_dd_scalar(drawdown: float, cfg: PortfolioRiskConfig) -> float:
    """Smooth piecewise-linear drawdown risk scalar in ``[dd_floor, 1.0]``."""
    dd = max(0.0, float(drawdown))
    if dd <= cfg.dd_soft:
        return 1.0
    if dd >= cfg.dd_hard:
        return cfg.dd_floor
    frac = (dd - cfg.dd_soft) / (cfg.dd_hard - cfg.dd_soft)
    return 1.0 - frac * (1.0 - cfg.dd_floor)


def apply_risk_overlay(
    target_weights: np.ndarray | Sequence[float],
    current_weights: np.ndarray | Sequence[float],
    *,
    equity: float,
    state: RiskState,
    config: PortfolioRiskConfig | None = None,
    qwen_scores: tuple[float | None, float | None] | float | None = None,
    paused: bool = False,
    killed: bool = False,
) -> tuple[np.ndarray, RiskState, dict[str, Any]]:
    """Apply causal portfolio risk guardrails to a single decision step.

    Parameters
    ----------
    target_weights : array-like of shape (2,)
        Raw target directional spot weights ``[btc_w, eth_w]`` from ``signals.py``.
    current_weights : array-like of shape (2,)
        Current realized spot weights ``[btc_w, eth_w]`` before this decision.
    equity : float
        Current total portfolio equity (strictly observed before trade execution).
    state : RiskState
        Prior causal risk state (peak equity, hysteretic dd_scalar).
    config : PortfolioRiskConfig | None
        Guardrail parameters (defaults to ``PortfolioRiskConfig()``).
    qwen_scores : (btc_score, eth_score) | float | None
        Optional Qwen news sentiment in ``[-1.0, +1.0]``. When negative
        (``< qwen_negative_threshold``), scales down NEW buys by 50% without
        forcing panic sells or blocking exits.
    paused : bool
        If True, freezes positions at ``current_weights`` (no trades).
    killed : bool
        If True, immediately flattens to ``[0.0, 0.0]`` bypassing deadband.

    Returns
    -------
    final_weights : np.ndarray of shape (2,)
        Approved spot weights respecting all caps and deadband.
    next_state : RiskState
        Updated causal risk state.
    info : dict[str, Any]
        Diagnostic metadata for logging, backtest attribution, and UI.
    """
    cfg = config or PortfolioRiskConfig()
    tgt = np.asarray(target_weights, dtype=np.float64).copy()
    curr = np.asarray(current_weights, dtype=np.float64).copy()
    if tgt.shape != (2,) or curr.shape != (2,):
        raise ValueError(f"Expected (2,) weight vectors, got {tgt.shape} and {curr.shape}")

    tgt = np.where(np.isfinite(tgt), np.clip(tgt, 0.0, 1.0), 0.0)
    curr = np.where(np.isfinite(curr), np.clip(curr, 0.0, 1.0), 0.0)

    eq = float(equity)
    peak = max(float(state.peak_equity), eq) if math.isfinite(eq) and eq > 0.0 else float(state.peak_equity)
    dd = max(0.0, 1.0 - eq / peak) if peak > 0.0 and math.isfinite(eq) else 0.0
    max_dd = max(float(state.max_drawdown), dd)

    # Decaying control high-water mark prevents permanent post-bear cash-lock traps
    prev_ctrl = float(state.control_peak_equity) if state.control_peak_equity is not None else float(state.peak_equity)
    if cfg.control_peak_halflife_bars > 0 and math.isfinite(eq) and eq > 0.0:
        decay = 0.5 ** (1.0 / float(cfg.control_peak_halflife_bars))
        ctrl_peak = max(eq, eq + (prev_ctrl - eq) * decay)
    else:
        ctrl_peak = peak
    ctrl_dd = max(0.0, 1.0 - eq / ctrl_peak) if ctrl_peak > 0.0 and math.isfinite(eq) else 0.0

    # Hysteretic drawdown brake driven by ctrl_dd
    raw_dd_sc = compute_raw_dd_scalar(ctrl_dd, cfg)
    prev_sc = float(state.dd_scalar)
    brake_peak = float(state.brake_peak_dd)

    if raw_dd_sc < prev_sc:
        # React instantaneously downward
        dd_sc = raw_dd_sc
        brake_peak = max(brake_peak, ctrl_dd)
    elif raw_dd_sc > prev_sc:
        # Recover only after hysteresis improvement or return below dd_soft
        if ctrl_dd <= max(0.0, brake_peak - cfg.dd_recovery_hysteresis) or ctrl_dd < cfg.dd_soft:
            dd_sc = prev_sc + cfg.dd_recovery_alpha * (raw_dd_sc - prev_sc)
            if abs(raw_dd_sc - dd_sc) < 1e-3:
                dd_sc = raw_dd_sc
            if ctrl_dd < cfg.dd_soft and dd_sc >= 0.999:
                dd_sc = 1.0
                brake_peak = 0.0
        else:
            dd_sc = prev_sc
            brake_peak = max(brake_peak, ctrl_dd)
    else:
        dd_sc = prev_sc
        if ctrl_dd < cfg.dd_soft and dd_sc >= 0.999:
            brake_peak = 0.0

    next_state = RiskState(
        peak_equity=peak,
        dd_scalar=dd_sc,
        brake_peak_dd=brake_peak,
        max_drawdown=max_dd,
        control_peak_equity=ctrl_peak,
    )

    if killed:
        return (
            np.zeros(2, dtype=np.float64),
            next_state,
            {
                "drawdown": round(dd, 6),
                "dd_scalar": round(dd_sc, 4),
                "qwen_multiplier": 1.0,
                "deadband_suppressed": False,
                "rebalanced": bool(np.any(curr > 1e-6)),
                "gross_weight": 0.0,
                "status": "killed",
                "reason": "Kill switch active: flattening all directional exposure",
            },
        )

    if paused:
        return (
            curr,
            next_state,
            {
                "drawdown": round(dd, 6),
                "dd_scalar": round(dd_sc, 4),
                "qwen_multiplier": 1.0,
                "deadband_suppressed": False,
                "rebalanced": False,
                "gross_weight": round(float(curr.sum()), 6),
                "status": "paused",
                "reason": "Bot paused: holding existing spot weights",
            },
        )

    # Apply drawdown scalar
    w = tgt * dd_sc

    # Optional Qwen news risk scaling (throttles NEW buys only; never forces sells or blocks exits)
    qwen_mult = 1.0
    if qwen_scores is not None:
        if isinstance(qwen_scores, (int, float)):
            scores: tuple[float | None, float | None] = (float(qwen_scores), float(qwen_scores))
        else:
            scores = (
                float(qwen_scores[0]) if qwen_scores[0] is not None else None,
                float(qwen_scores[1]) if qwen_scores[1] is not None else None,
            )
        for j in (0, 1):
            sc = scores[j]
            if sc is not None and math.isfinite(sc) and sc < cfg.qwen_negative_threshold:
                if w[j] > curr[j]:
                    # Scale down incremental buy by qwen_buy_scale (default 0.50)
                    w[j] = curr[j] + cfg.qwen_buy_scale * (w[j] - curr[j])
                    qwen_mult = min(qwen_mult, cfg.qwen_buy_scale)

    # Enforce per-asset cap and hard zero-leverage gross cap (<= min(max_gross, 1.0))
    w = np.clip(w, 0.0, cfg.max_single_asset)
    gross_cap = min(1.0, cfg.max_gross)
    gross = float(w.sum())
    if gross > gross_cap:
        w = w * (gross_cap / max(gross, 1e-12))

    # Clean tiny dust weights below 1% into clean 0.0
    w = np.where(w < 0.01, 0.0, w)

    # Rebalance deadband (never blocks full exits to 0.0!)
    delta = np.abs(w - curr)
    max_delta = float(np.max(delta))
    l1_delta = float(np.sum(delta))
    is_full_exit = bool(np.any((w <= 1e-6) & (curr > 1e-6)))
    is_hard_derisk = dd_sc < prev_sc - 0.03

    deadband_suppressed = False
    if (
        cfg.rebalance_deadband > 0.0
        and not is_full_exit
        and not is_hard_derisk
        and max_delta < cfg.rebalance_deadband
        and l1_delta < 1.5 * cfg.rebalance_deadband
    ):
        final_w = curr.copy()
        # Still guarantee gross never exceeds 1.0 due to floating drift
        c_gross = float(final_w.sum())
        if c_gross > 1.0:
            final_w /= c_gross
        deadband_suppressed = l1_delta > 1e-6
        rebalanced = False
    else:
        # Execute rebalance; avoid nudging a nearly-unchanged leg unless exiting
        final_w = w.copy()
        for j in (0, 1):
            if (
                final_w[j] > 1e-6
                and curr[j] > 1e-6
                and curr[j] <= cfg.max_single_asset
                and abs(final_w[j] - curr[j]) < 0.5 * cfg.rebalance_deadband
            ):
                final_w[j] = curr[j]
        f_gross = float(final_w.sum())
        if f_gross > gross_cap:
            final_w *= gross_cap / max(f_gross, 1e-12)
        rebalanced = bool(np.sum(np.abs(final_w - curr)) > 1e-6)

    if dd_sc < 0.99:
        status = "dd_brake"
        reason = f"DD brake active (DD {dd * 100:.1f}%, scale {dd_sc:.2f})"
    elif qwen_mult < 1.0:
        status = "qwen_cautious"
        reason = f"Negative Qwen sentiment: new buys scaled to {qwen_mult * 100:.0f}%"
    elif deadband_suppressed:
        status = "deadband_hold"
        reason = f"Target drift {max_delta * 100:.1f}% < {cfg.rebalance_deadband * 100:.0f}% deadband; holding"
    else:
        status = "nominal"
        reason = f"Within guardrails (DD {dd * 100:.1f}%, gross {float(final_w.sum()) * 100:.1f}%)"

    return (
        final_w,
        next_state,
        {
            "drawdown": round(dd, 6),
            "dd_scalar": round(dd_sc, 4),
            "qwen_multiplier": round(qwen_mult, 4),
            "deadband_suppressed": deadband_suppressed,
            "rebalanced": rebalanced,
            "gross_weight": round(float(final_w.sum()), 6),
            "status": status,
            "reason": reason,
        },
    )
