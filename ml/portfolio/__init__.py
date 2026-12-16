"""TradingYote causal multi-sleeve portfolio quant core.

Public surface:
- ``signals``: Strictly causal 4-hour 3-sleeve spot signal engine + profiles.
- ``carry``: Zero-leverage delta-neutral funding-rate carry sleeve & live feed.
- ``risk``: Smooth hysteretic drawdown guardrails, caps, deadband, and Qwen scaling.
- ``backtest``: Minute-accurate portfolio simulator & expanding walk-forward validator.
"""

from .carry import (
    AlignedFunding,
    CarryAction,
    CarryConfig,
    FeedStatus,
    FundingSettlement,
    align_funding_to_4h,
    allocate_carry_step,
    allocate_carry_weights,
    compute_funding_metrics,
    fetch_live_funding,
    load_all_historical_funding,
    load_historical_funding,
)
from .risk import (
    PortfolioRiskConfig,
    RiskState,
    apply_risk_overlay,
    compute_raw_dd_scalar,
)
from .signals import (
    BARS_PER_DAY,
    BARS_PER_YEAR,
    BAR_MS,
    MarketBars,
    PROFILES,
    ProfileSpec,
    SYMBOLS,
    WARMUP_BARS,
    align_for_replay,
    compute_signals,
    compute_signals_from_bars,
    get_profile,
    load_bars_from_klines,
    load_bars_from_summary,
)

__all__ = [
    "AlignedFunding",
    "BARS_PER_DAY",
    "BARS_PER_YEAR",
    "BAR_MS",
    "CarryAction",
    "CarryConfig",
    "FeedStatus",
    "FundingSettlement",
    "MarketBars",
    "PROFILES",
    "PortfolioRiskConfig",
    "ProfileSpec",
    "RiskState",
    "SYMBOLS",
    "WARMUP_BARS",
    "align_for_replay",
    "align_funding_to_4h",
    "allocate_carry_step",
    "allocate_carry_weights",
    "apply_risk_overlay",
    "compute_funding_metrics",
    "compute_raw_dd_scalar",
    "compute_signals",
    "compute_signals_from_bars",
    "fetch_live_funding",
    "get_profile",
    "load_all_historical_funding",
    "load_bars_from_klines",
    "load_bars_from_summary",
    "load_historical_funding",
]
