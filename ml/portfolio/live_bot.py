"""Live & offline-safe 4-hour multi-sleeve paper portfolio bot for TradingYote.

Zero exchange API keys, zero live order placement. Uses only public Binance
spot/futures REST endpoints (api.binance.com, fapi.binance.com) with strict host
checks and automatic fallback to local work/study/*.summary.npz 4h bars.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

# Ensure repository root is importable whether run as script or -m module.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.portfolio.broker import (  # noqa: E402
    DEFAULT_STARTING_CAPITAL,
    DEFAULT_STATE_DIR,
    SYMBOLS,
    VALID_PROFILES,
    PaperBroker,
)
from ml.portfolio.carry import (  # noqa: E402
    CarryConfig,
    allocate_carry_step,
    fetch_live_funding,
)
from ml.portfolio.risk import (  # noqa: E402
    PortfolioRiskConfig,
    RiskState,
    apply_risk_overlay,
)
from ml.portfolio.signals import (  # noqa: E402
    BAR_MS,
    MarketBars,
    compute_signals,
    get_profile,
    load_bars_from_klines,
    load_bars_from_summary,
)

WORK_DIR = ROOT / "work"
STUDY_DIR = Path(os.environ.get("YOTE_STUDY", WORK_DIR / "study"))
RESEARCH_PATH = WORK_DIR / "research.json"

ALLOWED_HOSTS = frozenset({"api.binance.com", "fapi.binance.com"})
USER_AGENT = "TradingYote/1.0 (paper portfolio)"

TARGET_WARMUP_BARS = 1200  # ~200 days of 4-hour candles
CONTROL_POLL_SEC = 0.2
MTM_INTERVAL_SEC = 10.0  # < 15s gateway heartbeat threshold
FUNDING_REFRESH_SEC = 300.0
BAR_CLOSE_GRACE_MS = 5_000  # wait 5s past exact 4h close for finalized candle


def _now_ms() -> int:
    return int(time.time() * 1000)


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[portfolio {ts}] {msg}", flush=True)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirects blocked ({msg})", headers, fp
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _https_get_json(url: str, *, timeout: float = 10.0, limit_bytes: int = 4_000_000) -> Any:
    """Strict host-validated HTTPS GET returning parsed JSON (public endpoints only, no redirects)."""
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc not in ALLOWED_HOSTS
        or not parsed.path.startswith("/")
        or parsed.path.startswith("//")
    ):
        raise ValueError(f"Disallowed URL host or scheme: {parsed.netloc!r}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
        if getattr(resp, "status", 200) != 200:
            raise ValueError(f"HTTP {resp.status} from {parsed.netloc}")
        raw = resp.read(limit_bytes + 1)
        if len(raw) > limit_bytes:
            raise ValueError("Response exceeds maximum allowed byte size")
        return json.loads(raw.decode("utf-8"))


def fetch_binance_4h_klines(
    symbol: str,
    *,
    target_bars: int = TARGET_WARMUP_BARS,
    timeout: float = 10.0,
) -> list[list[Any]]:
    """Fetch ~1,200 4-hour spot klines from Binance public REST API by chaining 2 pages."""
    first_limit = min(1000, max(100, target_bars + 2))
    url1 = (
        "https://api.binance.com/api/v3/klines?"
        + urllib.parse.urlencode({"symbol": symbol, "interval": "4h", "limit": first_limit})
    )
    page1 = _https_get_json(url1, timeout=timeout)
    if not isinstance(page1, list) or not page1:
        raise ValueError(f"Empty klines response for {symbol}")

    by_open: dict[int, list[Any]] = {}
    for row in page1:
        if isinstance(row, list) and len(row) >= 10:
            by_open[int(row[0])] = row

    remaining = max(0, (target_bars + 2) - len(by_open))
    if remaining > 0 and by_open:
        earliest_open = min(by_open.keys())
        page2_limit = min(1000, remaining + 20)
        url2 = (
            "https://api.binance.com/api/v3/klines?"
            + urllib.parse.urlencode(
                {
                    "symbol": symbol,
                    "interval": "4h",
                    "endTime": earliest_open - 1,
                    "limit": page2_limit,
                }
            )
        )
        try:
            page2 = _https_get_json(url2, timeout=timeout)
            if isinstance(page2, list):
                for row in page2:
                    if isinstance(row, list) and len(row) >= 10:
                        by_open[int(row[0])] = row
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
            # 1,000 bars (~166 days) is still well past the 90-day warmup.
            pass

    ordered = [by_open[k] for k in sorted(by_open.keys())]
    if len(ordered) > target_bars + 2:
        ordered = ordered[-(target_bars + 2) :]
    return ordered


def fetch_live_prices(*, timeout: float = 8.0) -> dict[str, float]:
    """Fetch live BTCUSDT and ETHUSDT spot prices from Binance public ticker."""
    prices: dict[str, float] = {}
    symbols_param = json.dumps(list(SYMBOLS), separators=(",", ":"))
    url = (
        "https://api.binance.com/api/v3/ticker/price?"
        + urllib.parse.urlencode({"symbols": symbols_param})
    )
    try:
        data = _https_get_json(url, timeout=timeout)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("symbol") in SYMBOLS:
                    p = _finite(item.get("price"), 0.0)
                    if p > 0.0:
                        prices[str(item["symbol"])] = p
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        for sym in SYMBOLS:
            single_url = (
                "https://api.binance.com/api/v3/ticker/price?"
                + urllib.parse.urlencode({"symbol": sym})
            )
            item = _https_get_json(single_url, timeout=timeout)
            if isinstance(item, dict):
                p = _finite(item.get("price"), 0.0)
                if p > 0.0:
                    prices[sym] = p

    if len(prices) != len(SYMBOLS):
        raise ValueError(f"Incomplete live ticker prices: {prices}")
    return prices


def _synthesize_fallback_bars(n_bars: int = TARGET_WARMUP_BARS) -> MarketBars:
    """Deterministic fallback bars if work/study/*.summary.npz is absent."""
    rng = np.random.default_rng(1029)
    n = max(120, int(n_bars))
    r_btc = rng.normal(0.00015, 0.012, size=n)
    r_eth = rng.normal(0.00012, 0.015, size=n)
    c_btc = 60000.0 * np.exp(np.cumsum(r_btc))
    c_eth = 2500.0 * np.exp(np.cumsum(r_eth))
    close = np.column_stack([c_btc, c_eth])
    open_ = np.vstack([close[:1], close[:-1]])
    spread = np.abs(rng.normal(0.006, 0.003, size=(n, 2)))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(0.5, 1.0 - spread)
    vol = np.column_stack(
        [rng.uniform(500.0, 2500.0, size=n), rng.uniform(5000.0, 25000.0, size=n)]
    )
    buy = vol * rng.uniform(0.45, 0.56, size=(n, 2))
    valid = np.ones((n, 2), dtype=bool)
    now_bucket = (_now_ms() // BAR_MS) * BAR_MS
    open_time_ms = now_bucket - np.arange(n, 0, -1, dtype=np.int64) * BAR_MS
    return MarketBars(
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=vol,
        taker_buy=buy,
        valid=valid,
        open_time_ms=open_time_ms,
    )


def load_local_4h_bars(
    *,
    target_bars: int = TARGET_WARMUP_BARS,
    study_dir: Path | None = None,
) -> MarketBars:
    """Load the latest 1,200 4-hour bars from work/study/*.summary.npz."""
    base = study_dir if study_dir is not None else STUDY_DIR
    try:
        bars = load_bars_from_summary(base)
        if bars.n_bars == 0:
            raise ValueError("Empty summary bars")
        # Trim trailing invalid bars if any, then take latest target_bars.
        both_valid = np.flatnonzero(bars.valid[:, 0] & bars.valid[:, 1])
        end_idx = int(both_valid[-1]) + 1 if len(both_valid) > 0 else bars.n_bars
        start_idx = max(0, end_idx - target_bars)
        return MarketBars(
            open=bars.open[start_idx:end_idx],
            high=bars.high[start_idx:end_idx],
            low=bars.low[start_idx:end_idx],
            close=bars.close[start_idx:end_idx],
            volume=bars.volume[start_idx:end_idx],
            taker_buy=bars.taker_buy[start_idx:end_idx],
            valid=bars.valid[start_idx:end_idx],
            open_time_ms=bars.open_time_ms[start_idx:end_idx],
        )
    except Exception as exc:
        _log(f"Local summary.npz unavailable ({type(exc).__name__}: {exc}); using synthetic fallback bars")
        return _synthesize_fallback_bars(target_bars)


def _last_valid_prices_from_bars(bars: MarketBars) -> dict[str, float]:
    prices: dict[str, float] = {}
    for j, sym in enumerate(SYMBOLS):
        col = bars.close[:, j]
        good = np.flatnonzero(np.isfinite(col) & (col > 0.0))
        if len(good) == 0:
            prices[sym] = 50000.0 if j == 0 else 2000.0
        else:
            prices[sym] = float(col[good[-1]])
    return prices


def load_qwen_gate(
    research_path: Path = RESEARCH_PATH,
    *,
    enabled: bool = True,
    now_s: int | None = None,
) -> dict[str, Any]:
    """Read local work/research.json Qwen news sentiment gate (fail-open to neutral 1.0)."""
    if not enabled:
        return {
            "state": "disabled",
            "scores": None,
            "btc_score": 0.0,
            "eth_score": 0.0,
        }

    now = int(time.time()) if now_s is None else int(now_s)
    if not research_path.exists():
        return {
            "state": "unavailable",
            "scores": None,
            "btc_score": 0.0,
            "eth_score": 0.0,
        }
    try:
        raw = json.loads(research_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Malformed research.json")
        state = str(raw.get("state", "unavailable"))
        until = int(_finite(raw.get("until"), 0))
        if state != "ready" or (until > 0 and now > until):
            return {
                "state": "stale" if state == "ready" else state,
                "scores": None,
                "btc_score": 0.0,
                "eth_score": 0.0,
            }
        assets = raw.get("assets") or {}
        btc_score = _finite((assets.get("BTC") or {}).get("score"), 0.0)
        eth_score = _finite((assets.get("ETH") or {}).get("score"), 0.0)
        return {
            "state": "ready",
            "scores": (btc_score, eth_score),
            "btc_score": round(btc_score, 4),
            "eth_score": round(eth_score, 4),
        }
    except (OSError, ValueError, TypeError):
        return {
            "state": "unavailable",
            "scores": None,
            "btc_score": 0.0,
            "eth_score": 0.0,
        }


class LivePortfolioBot:
    """Orchestrates live/offline data feeds, signals, carry, risk overlay, and PaperBroker."""

    def __init__(
        self,
        *,
        mode: str = "paper",
        state_dir: Path | str | None = None,
        study_dir: Path | str | None = None,
        research_path: Path | str | None = None,
        starting_capital: float | None = None,
        profile: str | None = None,
        allow_carry: bool | None = None,
        use_qwen: bool | None = None,
    ) -> None:
        self.mode = mode if mode in ("paper", "synthetic") else "paper"
        self.study_dir = Path(study_dir) if study_dir is not None else STUDY_DIR
        self.research_path = Path(research_path) if research_path is not None else RESEARCH_PATH

        broker_kwargs: dict[str, Any] = {"mode": self.mode}
        if starting_capital is not None:
            broker_kwargs["starting_capital"] = float(starting_capital)
        if profile in VALID_PROFILES:
            broker_kwargs["active_profile"] = profile
        if allow_carry is not None:
            broker_kwargs["allow_carry"] = bool(allow_carry)
        if use_qwen is not None:
            broker_kwargs["use_qwen"] = bool(use_qwen)

        self.broker = PaperBroker(state_dir=state_dir, **broker_kwargs)
        self.risk_state = RiskState(
            peak_equity=self.broker.peak_equity,
            dd_scalar=_finite(self.broker.regime.get("dd_scale"), 1.0),
            max_drawdown=abs(min(0.0, self.broker.max_drawdown_pct)) / 100.0,
        )

        self.bars: MarketBars | None = None
        self.last_prices: dict[str, float] = {
            "BTCUSDT": self.broker.spot["BTCUSDT"]["price"],
            "ETHUSDT": self.broker.spot["ETHUSDT"]["price"],
        }
        self.market_source: str = "synthetic" if self.mode == "synthetic" else "live_binance"
        self.funding_cache: dict[str, Any] | None = None
        self.funding_fetched_at: float = 0.0
        self.last_eval_4h_bucket: int = 0
        self._stop_event = threading.Event()

    def request_stop(self, *_args: Any) -> None:
        self._stop_event.set()

    def fetch_market_data(self) -> tuple[MarketBars, dict[str, float], str]:
        """Fetch live 4h Binance klines + tickers, falling back cleanly to local study bars."""
        now_ms = _now_ms()
        if self.mode == "synthetic":
            bars = load_local_4h_bars(target_bars=TARGET_WARMUP_BARS, study_dir=self.study_dir)
            prices = _last_valid_prices_from_bars(bars)
            return bars, prices, "synthetic"

        try:
            btc_k = fetch_binance_4h_klines("BTCUSDT", target_bars=TARGET_WARMUP_BARS)
            eth_k = fetch_binance_4h_klines("ETHUSDT", target_bars=TARGET_WARMUP_BARS)
            bars = load_bars_from_klines(btc_k, eth_k, now_ms=now_ms)
            if bars.n_bars < 60:
                raise ValueError(f"Too few aligned live 4h bars ({bars.n_bars})")
            try:
                prices = fetch_live_prices()
            except Exception:
                # Use most recent kline close (including live open candle if present).
                prices = {
                    "BTCUSDT": _finite(btc_k[-1][4], _last_valid_prices_from_bars(bars)["BTCUSDT"]),
                    "ETHUSDT": _finite(eth_k[-1][4], _last_valid_prices_from_bars(bars)["ETHUSDT"]),
                }
            return bars, prices, "live_binance"
        except Exception as exc:
            _log(
                f"Binance live feed unavailable ({type(exc).__name__}: {exc}); "
                "falling back to local 4h study bars"
            )
            bars = load_local_4h_bars(target_bars=TARGET_WARMUP_BARS, study_dir=self.study_dir)
            prices = _last_valid_prices_from_bars(bars)
            return bars, prices, "local_replay"

    def _get_funding_data(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self.funding_cache is not None
            and (now_mono - self.funding_fetched_at) < FUNDING_REFRESH_SEC
        ):
            return self.funding_cache

        online = self.mode == "paper" and self.market_source == "live_binance"
        cfg = CarryConfig(allow_carry=self.broker.allow_carry)
        try:
            data = fetch_live_funding(
                symbols=SYMBOLS,
                timeout=6.0,
                limit=200,
                cache_dir=self.study_dir,
                config=cfg,
                online=online,
            )
        except Exception as exc:
            _log(f"Funding fetch fallback ({type(exc).__name__}: {exc})")
            data = {
                "status": "offline",
                "fetched_at_ms": _now_ms(),
                "metrics": {sym: {"mean_bps_7d": 0.0, "mean_bps_14d": 0.0, "mean_bps_30d": 0.0, "mean_bps_60d": 0.0} for sym in SYMBOLS},
                "premium": {},
                "settlements": {},
                "last_error": str(exc),
            }
        self.funding_cache = data
        self.funding_fetched_at = now_mono
        return data

    def _extract_funding_rates_8h(self, funding_data: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
        """Return (rate_decimal_by_sym, rate_bps_by_sym) for funding accrual and display."""
        rates_dec: dict[str, float] = {}
        rates_bps: dict[str, float] = {}
        metrics = funding_data.get("metrics") or {}
        premium = funding_data.get("premium") or {}
        for sym in SYMBOLS:
            pred = (premium.get(sym) or {}).get("last_funding_rate")
            pred_val = _finite(pred, float("nan")) if pred is not None else float("nan")
            if math.isfinite(pred_val):
                r_dec = pred_val
            else:
                m7_bps = _finite((metrics.get(sym) or {}).get("mean_bps_7d"), 0.0)
                r_dec = m7_bps * 1e-4
            rates_dec[sym] = r_dec
            rates_bps[sym] = r_dec * 1e4
        return rates_dec, rates_bps

    def evaluate_and_rebalance(self, *, refresh_market: bool = True) -> None:
        """Compute 4h signals + risk overlay + carry allocation and rebalance PaperBroker."""
        now_ms = _now_ms()
        if refresh_market or self.bars is None:
            self.bars, self.last_prices, self.market_source = self.fetch_market_data()

        bars = self.bars
        prices = self.last_prices
        bar_ts_ms = int(bars.open_time_ms[-1]) if bars.n_bars > 0 else now_ms

        # Keep risk_state synced with broker peak (e.g. after capital change or reset).
        if self.broker.fills_count == 0 and self.broker.peak_equity == self.broker.starting_capital:
            self.risk_state = RiskState(peak_equity=self.broker.starting_capital)
        else:
            self.risk_state.peak_equity = max(self.risk_state.peak_equity, self.broker.peak_equity)

        # Update mark-to-market before decision so equity and actual weights are current.
        equity = self.broker.mark_to_market(
            prices, ts_ms=now_ms, bar_ts_ms=bar_ts_ms, market_source=self.market_source
        )

        # 1. Spot multi-sleeve 4h signals (strictly causal)
        spec = get_profile(self.broker.active_profile)
        weights_arr, sig_diag = compute_signals(
            close=bars.close,
            high=bars.high,
            low=bars.low,
            volume=bars.volume,
            buy_volume=bars.taker_buy,
            valid=bars.valid,
            profile=spec,
        )
        raw_spot = weights_arr[-1] if len(weights_arr) > 0 else np.zeros(2, dtype=np.float64)

        # 2. Local Qwen news sentiment gate
        qwen = load_qwen_gate(self.research_path, enabled=self.broker.use_qwen)

        # 3. Portfolio risk overlay (hysteretic DD brake, Qwen throttle, caps, deadband)
        risk_cfg = PortfolioRiskConfig.from_profile(spec)
        curr_spot = np.array(
            [self.broker.actual_weights["btc"], self.broker.actual_weights["eth"]],
            dtype=np.float64,
        )
        final_spot, next_risk_state, risk_info = apply_risk_overlay(
            target_weights=raw_spot,
            current_weights=curr_spot,
            equity=equity,
            state=self.risk_state,
            config=risk_cfg,
            qwen_scores=qwen["scores"],
            paused=self.broker.paused,
            killed=self.broker.killed,
        )
        self.risk_state = next_risk_state

        spot_btc_w = float(final_spot[0])
        spot_eth_w = float(final_spot[1])
        spot_gross = spot_btc_w + spot_eth_w

        # 4. Delta-neutral funding-rate carry sleeve (opt-in only, idle cash only)
        funding_data = self._get_funding_data(force_refresh=refresh_market)
        rates_dec, rates_bps = self._extract_funding_rates_8h(funding_data)
        self.broker.accrue_funding(rates_dec, prices, ts_ms=now_ms)
        # Keep Holdings CARRY yield consistent with 7d trailing average used by signal engine
        m_by_sym = funding_data.get("metrics") or {}
        trailing7_bps = {
            sym: _finite((m_by_sym.get(sym) or {}).get("mean_bps_7d"), rates_bps[sym])
            for sym in SYMBOLS
        }
        self.broker.mark_to_market(
            prices,
            ts_ms=now_ms,
            bar_ts_ms=bar_ts_ms,
            market_source=self.market_source,
            funding_bps=trailing7_bps,
        )
        equity = self.broker.compute_equity()

        carry_cfg = CarryConfig(allow_carry=self.broker.allow_carry)
        curr_carry_w = {
            sym: (self.broker.carry[sym] / equity if equity > 1e-9 else 0.0)
            for sym in SYMBOLS
        }
        carry_step = allocate_carry_step(
            spot_gross_weight=spot_gross,
            equity_usdt=equity,
            metrics_by_symbol=funding_data.get("metrics") or {},
            current_carry_weights=curr_carry_w,
            config=carry_cfg,
            killed=self.broker.killed,
        )
        target_carry_w = float(carry_step["total_carry_weight"]) if not self.broker.paused else (
            curr_carry_w["BTCUSDT"] + curr_carry_w["ETHUSDT"]
        )
        if not self.broker.allow_carry or self.broker.killed:
            target_carry_w = 0.0

        # Ensure zero leverage invariant: spot + carry <= 1.0
        if spot_gross + target_carry_w > 1.0:
            target_carry_w = max(0.0, 1.0 - spot_gross)
        target_cash_w = max(0.0, 1.0 - spot_gross - target_carry_w)

        target_weights = {
            "btc": spot_btc_w,
            "eth": spot_eth_w,
            "carry": target_carry_w,
            "cash": target_cash_w,
        }

        # 5. Unified regime & sleeves diagnostics matching state.json schema
        sig_regime = sig_diag.get("regime") or {}
        sig_sleeves = sig_diag.get("sleeves") or {}
        sig_ro = sig_sleeves.get("risk_overlay") or {}

        dd_scalar = _finite(risk_info.get("dd_scalar"), 1.0)
        qwen_mult = _finite(risk_info.get("qwen_multiplier"), 1.0)
        regime = {
            "label": str(sig_regime.get("label", "neutral")),
            "trend_score": _finite(sig_regime.get("trend_score"), 0.0),
            "vol_annualized": _finite(sig_regime.get("vol_annualized"), 0.0),
            "vol_regime": str(sig_regime.get("vol_regime", "normal")),
            "dd_scale": round(dd_scalar, 4),
            "qwen_btc_score": qwen["btc_score"],
            "qwen_eth_score": qwen["eth_score"],
            "qwen_multiplier": round(qwen_mult, 4),
            "qwen_state": qwen["state"],
        }

        ro_status = str(risk_info.get("status", sig_ro.get("status", "normal")))
        ro_reason = (
            str(risk_info["reason"])
            if dd_scalar < 0.99 or qwen_mult < 1.0 or ro_status in ("paused", "killed")
            else str(sig_ro.get("reason", risk_info.get("reason", "Within normal risk band")))
        )
        sleeves = {
            "trend": sig_sleeves.get("trend", self.broker.sleeves["trend"]),
            "momentum_rotation": sig_sleeves.get(
                "momentum_rotation", self.broker.sleeves["momentum_rotation"]
            ),
            "carry": {
                "name": "Delta-Neutral Funding Carry",
                "btc_funding_8h_bps": _finite(carry_step.get("btc_funding_8h_bps"), rates_bps["BTCUSDT"]),
                "eth_funding_8h_bps": _finite(carry_step.get("eth_funding_8h_bps"), rates_bps["ETHUSDT"]),
                "target_carry_w": round(target_carry_w, 6),
                "status": str(carry_step.get("status", "disabled")),
                "reason": str(carry_step.get("reason", "")),
            },
            "risk_overlay": {
                "name": "Vol Target & DD Control",
                "target_vol_pct": round(spec.target_vol * 100.0, 2),
                "realized_vol_pct": _finite(sig_ro.get("realized_vol_pct"), 0.0),
                "vol_scalar": _finite(sig_ro.get("vol_scalar"), 1.0),
                "dd_scalar": round(dd_scalar, 4),
                "gross_cap": round(spec.max_gross, 4),
                "status": ro_status,
                "reason": ro_reason,
            },
        }
        if "rebound" in sig_sleeves:
            sleeves["rebound"] = sig_sleeves["rebound"]

        # Human-readable trade reason
        if self.broker.killed:
            trade_reason = "Flatten"
            trade_sleeve = "manual"
        elif dd_scalar < 0.99:
            trade_reason = "Drawdown Brake"
            trade_sleeve = "risk_overlay"
        elif qwen_mult < 1.0:
            trade_reason = "Qwen News Brake"
            trade_sleeve = "risk_overlay"
        elif sig_regime.get("crash_scalar", 1.0) < 0.95:
            trade_reason = "Crash Volatility Brake"
            trade_sleeve = "risk_overlay"
        else:
            trade_reason = "Rebalance · Trend+Rotation"
            trade_sleeve = "trend"

        fills = self.broker.rebalance(
            target_weights=target_weights,
            prices=prices,
            ts_ms=now_ms,
            reason=trade_reason,
            sleeve=trade_sleeve,
            carry_split=carry_step.get("target_carry_weights"),
            carry_reason="Carry Entry",
            regime=regime,
            sleeves=sleeves,
            bar_ts_ms=bar_ts_ms,
            market_source=self.market_source,
            force=bool(risk_info.get("rebalanced")) and not self.broker.paused,
        )
        self.broker.append_equity(now_ms, force=bool(fills))
        self.last_eval_4h_bucket = (
            (int(bars.open_time_ms[-1]) // BAR_MS) + 1
            if bars.n_bars > 0
            else (now_ms // BAR_MS)
        )

        _log(
            f"eval mode={self.mode} src={self.market_source} profile={self.broker.active_profile} "
            f"eq={self.broker.compute_equity():.2f} tgt=({spot_btc_w:.2f},{spot_eth_w:.2f},{target_carry_w:.2f}) "
            f"fills={len(fills)}"
        )

    def refresh_mark_to_market(self) -> None:
        """Update live ticker mark prices, accrue funding if due, and refresh state.json heartbeat."""
        now_ms = _now_ms()
        if self.mode == "paper" and self.market_source == "live_binance":
            try:
                self.last_prices = fetch_live_prices(timeout=6.0)
            except Exception:
                # Keep last known valid prices on transient network blips.
                pass

        if self.funding_cache is not None:
            rates_dec, rates_bps = self._extract_funding_rates_8h(self.funding_cache)
            self.broker.accrue_funding(rates_dec, self.last_prices, ts_ms=now_ms)
            m_by_sym = self.funding_cache.get("metrics") or {}
            trailing7_bps = {
                sym: _finite((m_by_sym.get(sym) or {}).get("mean_bps_7d"), rates_bps[sym])
                for sym in SYMBOLS
            }
        else:
            trailing7_bps = None

        self.broker.mark_to_market(
            self.last_prices,
            ts_ms=now_ms,
            market_source=self.market_source,
            funding_bps=trailing7_bps,
        )
        self.broker.save()
        self.broker.append_equity(now_ms, force=False)

    def run_once(self) -> None:
        now_ms = _now_ms()
        self.bars, self.last_prices, self.market_source = self.fetch_market_data()
        self.broker.poll_control(self.last_prices, ts_ms=now_ms)
        self.evaluate_and_rebalance(refresh_market=False)

    def run_watch(self) -> None:
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)

        _log(f"starting watch mode={self.mode} dir={self.broker.state_dir} pid={os.getpid()}")
        # Write immediate startup state so supervisor & gateway see live PID right away.
        self.broker.save()

        try:
            self.run_once()
        except Exception as exc:
            _log(f"initial evaluation error (continuing watch): {type(exc).__name__}: {exc}")
            self.broker.save()

        last_mtm_mono = time.monotonic()

        while not self._stop_event.is_set():
            # Wait up to 1s; wakes instantly on SIGTERM/SIGINT.
            if self._stop_event.wait(CONTROL_POLL_SEC):
                break

            now_ms = _now_ms()
            try:
                ctrl = self.broker.poll_control(self.last_prices, ts_ms=now_ms)
                if ctrl.actions_applied:
                    _log(f"control applied: {', '.join(ctrl.actions_applied)}")
                    if any(a == "reset" or a.startswith("capital:") for a in ctrl.actions_applied):
                        self.risk_state = RiskState(peak_equity=self.broker.starting_capital)
                if ctrl.needs_reeval:
                    refresh_mkt = "refresh" in ctrl.actions_applied
                    self.evaluate_and_rebalance(refresh_market=refresh_mkt)
                    last_mtm_mono = time.monotonic()
                    continue

                # Check if a new 4-hour candle closed (after brief settlement grace).
                current_bucket = (now_ms - BAR_CLOSE_GRACE_MS) // BAR_MS
                if current_bucket > self.last_eval_4h_bucket:
                    _log(f"new 4h candle closed (bucket={current_bucket}); re-evaluating")
                    self.evaluate_and_rebalance(refresh_market=True)
                    last_mtm_mono = time.monotonic()
                    continue

                # Periodic mark-to-market & heartbeat (< 15s gateway freshness check).
                now_mono = time.monotonic()
                if (now_mono - last_mtm_mono) >= MTM_INTERVAL_SEC:
                    self.refresh_mark_to_market()
                    last_mtm_mono = now_mono
            except Exception as exc:
                _log(f"watch loop error (recovering): {type(exc).__name__}: {exc}")

        try:
            self.broker.mark_to_market(self.last_prices, ts_ms=_now_ms())
            self.broker.save()
        except Exception:
            pass
        _log("clean shutdown complete")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TradingYote paper-only multi-sleeve portfolio bot"
    )
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument(
        "--watch",
        action="store_true",
        help="Run continuously, polling control.json every 1s and updating MTM/4h bars.",
    )
    run_group.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation cycle and exit.",
    )
    parser.add_argument(
        "--mode",
        choices=["paper", "synthetic"],
        default="paper",
        help="Data source mode: live Binance public REST (paper) or local study bars (synthetic).",
    )
    parser.add_argument(
        "--dir",
        "--state-dir",
        dest="state_dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="Directory for state.json, trades.jsonl, equity.jsonl, control.json.",
    )
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=STUDY_DIR,
        help="Directory containing local *.summary.npz and *-funding.json fallback files.",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=None,
        help=f"Initial paper capital if no state exists (default {DEFAULT_STARTING_CAPITAL}).",
    )
    parser.add_argument(
        "--profile",
        choices=list(VALID_PROFILES),
        default=None,
        help="Initial risk profile if no state exists.",
    )
    parser.add_argument(
        "--allow-carry",
        action="store_true",
        default=None,
        help="Opt-in to simulated delta-neutral funding carry (default off).",
    )
    parser.add_argument(
        "--no-qwen",
        action="store_true",
        help="Disable local Qwen sentiment risk scaling.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    args = parse_args(argv)
    bot = LivePortfolioBot(
        mode=args.mode,
        state_dir=args.state_dir,
        study_dir=args.study_dir,
        starting_capital=args.capital,
        profile=args.profile,
        allow_carry=True if args.allow_carry else None,
        use_qwen=False if args.no_qwen else None,
    )
    if args.watch:
        bot.run_watch()
    else:
        bot.run_once()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
