"""Persistent paper-only portfolio broker for TradingYote.

Zero exchange API keys, zero live order paths. All state is persisted atomically
under work/portfolio/ (or a caller-supplied directory for isolated tests).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_DIR = ROOT / "work" / "portfolio"

SYMBOLS = ("BTCUSDT", "ETHUSDT")
SYMBOL_SHORT = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}
VALID_PROFILES = ("conservative", "balanced", "growth")

DEFAULT_STARTING_CAPITAL = 641.25
SPOT_FEE_BPS = 10.0
PERP_FEE_BPS = 5.0
SLIPPAGE_BPS = 2.0
CARRY_ALLOC_PER_LEG = 0.40  # 40% long spot + 40% short perp, 60% collateral buffer
DEADBAND_WEIGHT = 0.04  # 4% weight delta deadband
MIN_TRADE_NOTIONAL = 10.0  # $10 minimum trade size unless flattening
MAX_EQUITY_ROWS = 4000
EIGHT_HOURS_MS = 8 * 3600 * 1000


def _now_ms() -> int:
    return int(time.time() * 1000)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, _finite(value, lo)))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _normalize_weights(weights: dict[str, Any]) -> dict[str, float]:
    btc = _clamp(weights.get("btc", weights.get("BTCUSDT", 0.0)), 0.0, 1.0)
    eth = _clamp(weights.get("eth", weights.get("ETHUSDT", 0.0)), 0.0, 1.0)
    carry = _clamp(weights.get("carry", weights.get("CARRY", 0.0)), 0.0, 1.0)
    gross = btc + eth + carry
    if gross > 1.0:
        scale = 1.0 / gross
        btc *= scale
        eth *= scale
        carry *= scale
        gross = 1.0
    cash = max(0.0, 1.0 - gross)
    return {
        "btc": round(btc, 6),
        "eth": round(eth, 6),
        "carry": round(carry, 6),
        "cash": round(cash, 6),
    }


def _default_regime() -> dict[str, Any]:
    return {
        "label": "neutral",
        "trend_score": 0.0,
        "vol_annualized": 0.0,
        "vol_regime": "normal",
        "dd_scale": 1.0,
        "qwen_btc_score": 0.0,
        "qwen_eth_score": 0.0,
        "qwen_multiplier": 1.0,
        "qwen_state": "unavailable",
    }


def _default_sleeves() -> dict[str, Any]:
    return {
        "trend": {
            "name": "Dual-Horizon Trend",
            "btc_signal": 0.0,
            "eth_signal": 0.0,
            "target_btc_w": 0.0,
            "target_eth_w": 0.0,
            "status": "flat",
            "reason": "Waiting for 4h bar evaluation",
        },
        "momentum_rotation": {
            "name": "BTC/ETH Momentum Rotation",
            "btc_signal": 0.0,
            "eth_signal": 0.0,
            "leader": "NONE",
            "target_btc_w": 0.0,
            "target_eth_w": 0.0,
            "status": "neutral",
            "reason": "Waiting for 4h bar evaluation",
        },
        "carry": {
            "name": "Delta-Neutral Funding Carry",
            "btc_funding_8h_bps": 0.0,
            "eth_funding_8h_bps": 0.0,
            "target_carry_w": 0.0,
            "status": "disabled",
            "reason": "Opt-in required (disabled by default)",
        },
        "risk_overlay": {
            "name": "Vol Target & DD Control",
            "target_vol_pct": 18.0,
            "realized_vol_pct": 0.0,
            "vol_scalar": 1.0,
            "dd_scalar": 1.0,
            "gross_cap": 1.0,
            "status": "normal",
            "reason": "Within normal risk band",
        },
    }


@dataclass
class ControlResult:
    needs_reeval: bool = False
    actions_applied: list[str] | None = None

    def __post_init__(self) -> None:
        if self.actions_applied is None:
            self.actions_applied = []


class PaperBroker:
    """Persistent simulated multi-sleeve portfolio broker (paper-only)."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        *,
        mode: str = "paper",
        starting_capital: float = DEFAULT_STARTING_CAPITAL,
        active_profile: str = "balanced",
        allow_carry: bool = False,
        use_qwen: bool = True,
        spot_fee_bps: float = SPOT_FEE_BPS,
        perp_fee_bps: float = PERP_FEE_BPS,
        slippage_bps: float = SLIPPAGE_BPS,
        deadband_weight: float = DEADBAND_WEIGHT,
        min_trade_notional: float = MIN_TRADE_NOTIONAL,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.state_path = self.state_dir / "state.json"
        self.trades_path = self.state_dir / "trades.jsonl"
        self.equity_path = self.state_dir / "equity.jsonl"
        self.control_path = self.state_dir / "control.json"

        self.spot_fee_bps = float(spot_fee_bps)
        self.perp_fee_bps = float(perp_fee_bps)
        self.slippage_bps = float(slippage_bps)
        self.deadband_weight = float(deadband_weight)
        self.min_trade_notional = float(min_trade_notional)

        self.mode = mode if mode in ("paper", "synthetic") else "paper"
        self.market_source = "synthetic" if self.mode == "synthetic" else "live_binance"

        now = _now_ms()
        self.active_profile = active_profile if active_profile in VALID_PROFILES else "balanced"
        # Compliance default: carry is opt-in only.
        self.allow_carry = bool(allow_carry)
        self.use_qwen = bool(use_qwen)
        self.paused = False
        self.killed = False

        self.starting_capital = max(10.0, _finite(starting_capital, DEFAULT_STARTING_CAPITAL))
        self.cash = self.starting_capital
        self.spot: dict[str, dict[str, float]] = {
            sym: {"qty": 0.0, "price": 0.0, "avg_entry": 0.0, "realized_pnl": 0.0}
            for sym in SYMBOLS
        }
        self.carry: dict[str, float] = {sym: 0.0 for sym in SYMBOLS}
        self.carry_funding_bps: dict[str, float] = {sym: 0.0 for sym in SYMBOLS}
        self.accrued_funding_usdt = 0.0
        self.last_funding_bucket: int | None = None

        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.fills_count = 0
        self.peak_equity = self.starting_capital
        self.drawdown_pct = 0.0
        self.max_drawdown_pct = 0.0

        self.benchmark_start_btc = 0.0
        self.benchmark_start_eth = 0.0
        self.benchmark_units: dict[str, float] = {sym: 0.0 for sym in SYMBOLS}
        self.benchmark_equity = self.starting_capital
        self.benchmark_buy_hold_pct = 0.0

        self.regime: dict[str, Any] = _default_regime()
        self.sleeves: dict[str, Any] = _default_sleeves()
        self.target_weights: dict[str, float] = {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}
        self.actual_weights: dict[str, float] = {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}

        self.last_command_id: str | None = None
        self.last_acked_seq = 0
        self.last_bar_ts = 0
        self.started_at = now
        self.updated_at = now
        self._last_equity_ts = 0
        self._last_equity_val = self.starting_capital
        self._trade_seq = 0

        self._load_state()
        self._load_last_equity_ts()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
        except (OSError, ValueError, TypeError):
            return

        prof = data.get("active_profile")
        if prof in VALID_PROFILES:
            self.active_profile = prof
        if "allow_carry" in data:
            self.allow_carry = bool(data["allow_carry"])
        if "use_qwen" in data:
            self.use_qwen = bool(data["use_qwen"])
        self.paused = bool(data.get("paused", False))
        self.killed = bool(data.get("killed", False))

        sc = _finite(data.get("starting_capital"), self.starting_capital)
        if sc >= 10.0:
            self.starting_capital = sc
        self.cash = max(0.0, _finite(data.get("cash"), self.starting_capital))

        positions = data.get("positions") or {}
        for sym, short in SYMBOL_SHORT.items():
            p = positions.get(short) or positions.get(sym) or {}
            if isinstance(p, dict):
                self.spot[sym] = {
                    "qty": max(0.0, _finite(p.get("qty"), 0.0)),
                    "price": max(0.0, _finite(p.get("price"), 0.0)),
                    "avg_entry": max(0.0, _finite(p.get("avg_entry"), 0.0)),
                    "realized_pnl": _finite(p.get("realized_pnl"), 0.0),
                }

        carry_pos = positions.get("CARRY") or {}
        if isinstance(carry_pos, dict):
            btc_c = max(0.0, _finite(carry_pos.get("btc_notional"), 0.0))
            eth_c = max(0.0, _finite(carry_pos.get("eth_notional"), 0.0))
            total_c = max(0.0, _finite(carry_pos.get("notional"), 0.0))
            if btc_c == 0.0 and eth_c == 0.0 and total_c > 0.0:
                btc_c = total_c * 0.5
                eth_c = total_c * 0.5
            self.carry["BTCUSDT"] = btc_c
            self.carry["ETHUSDT"] = eth_c
            self.accrued_funding_usdt = _finite(carry_pos.get("accrued_funding_usdt"), 0.0)
            fr_bps = _finite(carry_pos.get("funding_rate_8h_bps"), 0.0)
            self.carry_funding_bps["BTCUSDT"] = fr_bps
            self.carry_funding_bps["ETHUSDT"] = fr_bps

        self.total_fees = max(0.0, _finite(data.get("total_fees"), 0.0))
        self.total_slippage = max(0.0, _finite(data.get("total_slippage"), 0.0))
        self.fills_count = max(0, int(_finite(data.get("fills_count"), 0)))
        self._trade_seq = self.fills_count

        eq = self.compute_equity()
        self.peak_equity = max(eq, _finite(data.get("peak_equity"), eq))
        self.drawdown_pct = min(0.0, _finite(data.get("drawdown_pct"), 0.0))
        self.max_drawdown_pct = min(0.0, _finite(data.get("max_drawdown_pct"), self.drawdown_pct))

        self.benchmark_start_btc = max(0.0, _finite(data.get("benchmark_start_btc"), 0.0))
        self.benchmark_start_eth = max(0.0, _finite(data.get("benchmark_start_eth"), 0.0))
        bu = data.get("benchmark_units")
        if isinstance(bu, dict):
            self.benchmark_units["BTCUSDT"] = max(0.0, _finite(bu.get("BTCUSDT"), 0.0))
            self.benchmark_units["ETHUSDT"] = max(0.0, _finite(bu.get("ETHUSDT"), 0.0))
        elif self.benchmark_start_btc > 0 and self.benchmark_start_eth > 0:
            self.benchmark_units["BTCUSDT"] = (self.starting_capital * 0.5) / self.benchmark_start_btc
            self.benchmark_units["ETHUSDT"] = (self.starting_capital * 0.5) / self.benchmark_start_eth

        if isinstance(data.get("regime"), dict):
            self.regime = {**_default_regime(), **data["regime"]}
        if isinstance(data.get("sleeves"), dict):
            merged = _default_sleeves()
            for k, v in data["sleeves"].items():
                if isinstance(v, dict):
                    merged[k] = {**merged.get(k, {}), **v}
            self.sleeves = merged
        if isinstance(data.get("target_weights"), dict):
            self.target_weights = _normalize_weights(data["target_weights"])
        if isinstance(data.get("actual_weights"), dict):
            self.actual_weights = _normalize_weights(data["actual_weights"])

        cmd_id = data.get("last_command_id")
        self.last_command_id = str(cmd_id) if cmd_id is not None else None
        self.last_bar_ts = int(_finite(data.get("last_bar_ts"), 0))
        self.started_at = int(_finite(data.get("started_at"), self.started_at))
        self.updated_at = int(_finite(data.get("updated_at"), self.updated_at))
        lfb = data.get("last_funding_bucket")
        if isinstance(lfb, int) and lfb > 0:
            self.last_funding_bucket = lfb

        # Restore acked_seq from control.json if present
        ctrl = self._read_control()
        if ctrl:
            self.last_acked_seq = max(0, int(_finite(ctrl.get("acked_seq"), 0)))

    def _load_last_equity_ts(self) -> None:
        if not self.equity_path.exists():
            return
        try:
            lines = self.equity_path.read_text(encoding="utf-8").splitlines()
            for line in reversed(lines):
                if line.strip():
                    row = json.loads(line)
                    self._last_equity_ts = int(_finite(row.get("ts"), 0))
                    self._last_equity_val = _finite(row.get("equity"), self.starting_capital)
                    break
        except (OSError, ValueError, TypeError):
            pass

    def _read_control(self) -> dict[str, Any] | None:
        if not self.control_path.exists():
            return None
        try:
            data = json.loads(self.control_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    def compute_equity(self) -> float:
        spot_val = sum(
            self.spot[sym]["qty"] * self.spot[sym]["price"]
            for sym in SYMBOLS
            if self.spot[sym]["qty"] > 0 and self.spot[sym]["price"] > 0
        )
        carry_val = sum(max(0.0, self.carry[sym]) for sym in SYMBOLS)
        return max(0.0, self.cash + spot_val + carry_val)

    def _compute_actual_weights(self, equity: float) -> dict[str, float]:
        if equity <= 1e-9:
            return {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}
        btc_val = self.spot["BTCUSDT"]["qty"] * self.spot["BTCUSDT"]["price"]
        eth_val = self.spot["ETHUSDT"]["qty"] * self.spot["ETHUSDT"]["price"]
        carry_val = self.carry["BTCUSDT"] + self.carry["ETHUSDT"]
        return _normalize_weights(
            {
                "btc": btc_val / equity,
                "eth": eth_val / equity,
                "carry": carry_val / equity,
                "cash": max(0.0, self.cash) / equity,
            }
        )

    def _init_benchmark_if_needed(self, prices: dict[str, float]) -> None:
        btc_p = _finite(prices.get("BTCUSDT"), 0.0)
        eth_p = _finite(prices.get("ETHUSDT"), 0.0)
        if btc_p <= 0 or eth_p <= 0:
            return
        if self.benchmark_units["BTCUSDT"] <= 0 and self.benchmark_units["ETHUSDT"] <= 0:
            self.benchmark_start_btc = btc_p
            self.benchmark_start_eth = eth_p
            self.benchmark_units["BTCUSDT"] = (self.starting_capital * 0.5) / btc_p
            self.benchmark_units["ETHUSDT"] = (self.starting_capital * 0.5) / eth_p

    def _update_benchmark(self, prices: dict[str, float]) -> None:
        self._init_benchmark_if_needed(prices)
        btc_p = _finite(prices.get("BTCUSDT"), self.spot["BTCUSDT"]["price"])
        eth_p = _finite(prices.get("ETHUSDT"), self.spot["ETHUSDT"]["price"])
        if self.benchmark_units["BTCUSDT"] > 0 and btc_p > 0 and eth_p > 0:
            self.benchmark_equity = (
                self.benchmark_units["BTCUSDT"] * btc_p
                + self.benchmark_units["ETHUSDT"] * eth_p
            )
            self.benchmark_buy_hold_pct = (
                (self.benchmark_equity / max(self.starting_capital, 1e-9)) - 1.0
            ) * 100.0
        else:
            self.benchmark_equity = self.starting_capital
            self.benchmark_buy_hold_pct = 0.0

    def bot_status(self) -> str:
        if self.killed:
            return "killed"
        if self.paused:
            return "paused"
        return "running"

    def mark_to_market(
        self,
        prices: dict[str, float],
        ts_ms: int | None = None,
        *,
        bar_ts_ms: int | None = None,
        market_source: str | None = None,
        funding_bps: dict[str, float] | None = None,
    ) -> float:
        now = ts_ms if ts_ms is not None else _now_ms()
        for sym in SYMBOLS:
            p = _finite(prices.get(sym), 0.0)
            if p > 0:
                self.spot[sym]["price"] = p
        if funding_bps:
            for sym in SYMBOLS:
                if sym in funding_bps:
                    self.carry_funding_bps[sym] = _finite(funding_bps[sym], 0.0)
        if market_source in ("live_binance", "local_replay", "synthetic"):
            self.market_source = market_source
        if bar_ts_ms is not None and bar_ts_ms > 0:
            self.last_bar_ts = int(bar_ts_ms)

        self._update_benchmark(prices)
        equity = self.compute_equity()
        if equity > self.peak_equity:
            self.peak_equity = equity
        if self.peak_equity > 1e-9:
            self.drawdown_pct = min(0.0, ((equity / self.peak_equity) - 1.0) * 100.0)
        else:
            self.drawdown_pct = 0.0
        self.max_drawdown_pct = min(self.max_drawdown_pct, self.drawdown_pct)
        self.actual_weights = self._compute_actual_weights(equity)
        self.updated_at = int(now)
        return equity

    def _next_trade_id(self, ts_ms: int) -> str:
        self._trade_seq += 1
        return f"tr-{ts_ms}-{self._trade_seq:04d}"

    def _record_trade(
        self,
        *,
        ts_ms: int,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        notional: float,
        fee: float,
        slippage: float,
        sleeve: str,
        reason: str,
    ) -> dict[str, Any]:
        equity_after = self.compute_equity()
        row = {
            "id": self._next_trade_id(ts_ms),
            "ts": int(ts_ms),
            "symbol": symbol,
            "side": side,
            "qty": round(_finite(qty), 8),
            "price": round(_finite(price), 6),
            "notional": round(_finite(notional), 4),
            "fee": round(_finite(fee), 6),
            "slippage": round(_finite(slippage), 6),
            "sleeve": sleeve,
            "reason": str(reason),
            "equity_after": round(_finite(equity_after), 4),
        }
        _append_jsonl(self.trades_path, row)
        return row

    def accrue_funding(
        self,
        funding_rates_8h: dict[str, float],
        prices: dict[str, float],
        ts_ms: int | None = None,
    ) -> float:
        """Credit simulated 8-hour funding when an 8h UTC boundary is crossed."""
        now = ts_ms if ts_ms is not None else _now_ms()
        bucket = int(now) // EIGHT_HOURS_MS

        for sym in SYMBOLS:
            if sym in funding_rates_8h:
                self.carry_funding_bps[sym] = _finite(funding_rates_8h[sym], 0.0) * 1e4

        if self.last_funding_bucket is None:
            self.last_funding_bucket = bucket
            return 0.0
        if bucket <= self.last_funding_bucket:
            return 0.0

        periods = min(3, bucket - self.last_funding_bucket)
        self.last_funding_bucket = bucket
        total_credit = 0.0

        for sym in SYMBOLS:
            cap = self.carry[sym]
            if cap <= 0.0:
                continue
            rate = _finite(funding_rates_8h.get(sym), 0.0)
            leg_notional = cap * CARRY_ALLOC_PER_LEG
            credit = leg_notional * rate * periods
            if abs(credit) < 1e-8:
                continue
            self.carry[sym] = max(0.0, self.carry[sym] + credit)
            self.accrued_funding_usdt += credit
            total_credit += credit
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            self._record_trade(
                ts_ms=now,
                symbol=sym,
                side="FUNDING",
                qty=leg_notional / price if price > 0 else 0.0,
                price=price,
                notional=abs(credit),
                fee=0.0,
                slippage=0.0,
                sleeve="carry",
                reason=f"8h Funding ({rate * 1e4:+.2f} bps x {periods})",
            )

        if total_credit != 0.0:
            self.mark_to_market(prices, ts_ms=now)
        return total_credit

    def _execute_spot_sell(
        self,
        sym: str,
        sell_qty: float,
        price: float,
        ts_ms: int,
        sleeve: str,
        reason: str,
    ) -> dict[str, Any] | None:
        pos = self.spot[sym]
        qty = min(pos["qty"], max(0.0, sell_qty))
        if qty <= 1e-12 or price <= 0.0:
            return None
        notional = qty * price
        slippage = notional * (self.slippage_bps / 1e4)
        fee = notional * (self.spot_fee_bps / 1e4)
        exec_price = price * (1.0 - self.slippage_bps / 1e4)
        proceeds = max(0.0, notional - slippage - fee)

        pos["realized_pnl"] += (exec_price - pos["avg_entry"]) * qty - fee
        pos["qty"] = max(0.0, pos["qty"] - qty)
        if pos["qty"] <= 1e-12:
            pos["qty"] = 0.0
            pos["avg_entry"] = 0.0
        pos["price"] = price

        self.cash += proceeds
        self.total_fees += fee
        self.total_slippage += slippage
        self.fills_count += 1
        return self._record_trade(
            ts_ms=ts_ms,
            symbol=sym,
            side="SELL",
            qty=qty,
            price=exec_price,
            notional=notional,
            fee=fee,
            slippage=slippage,
            sleeve=sleeve,
            reason=reason,
        )

    def _execute_spot_buy(
        self,
        sym: str,
        target_notional: float,
        price: float,
        ts_ms: int,
        sleeve: str,
        reason: str,
    ) -> dict[str, Any] | None:
        if target_notional <= 0.0 or price <= 0.0 or self.cash <= 1e-6:
            return None
        cost_mult = 1.0 + (self.spot_fee_bps + self.slippage_bps) / 1e4
        notional = min(target_notional, self.cash / cost_mult)
        if notional <= 1e-6:
            return None
        slippage = notional * (self.slippage_bps / 1e4)
        fee = notional * (self.spot_fee_bps / 1e4)
        total_outflow = notional + slippage + fee
        if total_outflow > self.cash:
            scale = self.cash / total_outflow
            notional *= scale
            slippage *= scale
            fee *= scale
            total_outflow = self.cash

        qty = notional / price
        exec_price = price * (1.0 + self.slippage_bps / 1e4)
        pos = self.spot[sym]
        prev_qty = pos["qty"]
        new_qty = prev_qty + qty
        if new_qty > 1e-12:
            pos["avg_entry"] = (prev_qty * pos["avg_entry"] + qty * exec_price) / new_qty
        pos["qty"] = new_qty
        pos["price"] = price
        pos["realized_pnl"] -= fee

        self.cash = max(0.0, self.cash - total_outflow)
        self.total_fees += fee
        self.total_slippage += slippage
        self.fills_count += 1
        return self._record_trade(
            ts_ms=ts_ms,
            symbol=sym,
            side="BUY",
            qty=qty,
            price=exec_price,
            notional=notional,
            fee=fee,
            slippage=slippage,
            sleeve=sleeve,
            reason=reason,
        )

    def _execute_carry_close(
        self,
        sym: str,
        close_capital: float,
        price: float,
        ts_ms: int,
        reason: str,
    ) -> dict[str, Any] | None:
        cap = min(self.carry[sym], max(0.0, close_capital))
        if cap <= 1e-8:
            return None
        leg_notional = cap * CARRY_ALLOC_PER_LEG
        fee = leg_notional * (self.spot_fee_bps + self.perp_fee_bps) / 1e4
        slippage = leg_notional * (2.0 * self.slippage_bps) / 1e4
        proceeds = max(0.0, cap - fee - slippage)

        self.carry[sym] = max(0.0, self.carry[sym] - cap)
        if self.carry[sym] <= 1e-8:
            self.carry[sym] = 0.0
        self.cash += proceeds
        self.total_fees += fee
        self.total_slippage += slippage
        self.fills_count += 1
        return self._record_trade(
            ts_ms=ts_ms,
            symbol=sym,
            side="CLOSE_CARRY",
            qty=leg_notional / price if price > 0 else 0.0,
            price=price,
            notional=cap,
            fee=fee,
            slippage=slippage,
            sleeve="carry",
            reason=reason,
        )

    def _execute_carry_open(
        self,
        sym: str,
        add_capital: float,
        price: float,
        ts_ms: int,
        reason: str,
    ) -> dict[str, Any] | None:
        if add_capital <= 0.0 or self.cash <= 1e-6:
            return None
        cost_rate = CARRY_ALLOC_PER_LEG * (
            self.spot_fee_bps + self.perp_fee_bps + 2.0 * self.slippage_bps
        ) / 1e4
        cap = min(add_capital, self.cash / (1.0 + cost_rate))
        if cap <= 1e-6:
            return None
        leg_notional = cap * CARRY_ALLOC_PER_LEG
        fee = leg_notional * (self.spot_fee_bps + self.perp_fee_bps) / 1e4
        slippage = leg_notional * (2.0 * self.slippage_bps) / 1e4
        total_outflow = cap + fee + slippage
        if total_outflow > self.cash:
            scale = self.cash / total_outflow
            cap *= scale
            leg_notional *= scale
            fee *= scale
            slippage *= scale
            total_outflow = self.cash

        self.carry[sym] += cap
        self.cash = max(0.0, self.cash - total_outflow)
        self.total_fees += fee
        self.total_slippage += slippage
        self.fills_count += 1
        return self._record_trade(
            ts_ms=ts_ms,
            symbol=sym,
            side="OPEN_CARRY",
            qty=leg_notional / price if price > 0 else 0.0,
            price=price,
            notional=cap,
            fee=fee,
            slippage=slippage,
            sleeve="carry",
            reason=reason,
        )

    def rebalance(
        self,
        target_weights: dict[str, float],
        prices: dict[str, float],
        ts_ms: int | None = None,
        *,
        reason: str = "Rebalance · Trend+Rotation",
        sleeve: str = "trend",
        carry_split: dict[str, float] | None = None,
        carry_reason: str = "Carry Entry",
        force: bool = False,
        regime: dict[str, Any] | None = None,
        sleeves: dict[str, Any] | None = None,
        bar_ts_ms: int | None = None,
        market_source: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rebalance spot and carry sleeves toward target weights with deadband."""
        now = ts_ms if ts_ms is not None else _now_ms()
        if regime is not None:
            self.regime = {**_default_regime(), **regime}
        if sleeves is not None:
            merged = _default_sleeves()
            for k, v in sleeves.items():
                if isinstance(v, dict):
                    merged[k] = {**merged.get(k, {}), **v}
            self.sleeves = merged

        norm = _normalize_weights(target_weights)
        if not self.allow_carry and norm["carry"] > 0.0:
            norm["cash"] = round(min(1.0, norm["cash"] + norm["carry"]), 6)
            norm["carry"] = 0.0
        self.target_weights = norm

        equity = self.mark_to_market(
            prices, ts_ms=now, bar_ts_ms=bar_ts_ms, market_source=market_source
        )
        if equity <= 1e-6:
            self.save()
            return []

        if (self.paused or self.killed) and not force:
            self.save()
            return []

        fills: list[dict[str, Any]] = []
        actual = self.actual_weights

        # Determine carry asset split (must sum to 1.0 when target carry > 0)
        if carry_split:
            c_btc = max(0.0, _finite(carry_split.get("BTCUSDT", carry_split.get("btc", 0.0))))
            c_eth = max(0.0, _finite(carry_split.get("ETHUSDT", carry_split.get("eth", 0.0))))
            c_sum = c_btc + c_eth
            if c_sum > 1e-9:
                split = {"BTCUSDT": c_btc / c_sum, "ETHUSDT": c_eth / c_sum}
            else:
                split = {"BTCUSDT": 0.5, "ETHUSDT": 0.5}
        else:
            split = {"BTCUSDT": 0.5, "ETHUSDT": 0.5}

        def should_trade(delta_w: float, delta_notional: float, is_exit_to_zero: bool) -> bool:
            if force:
                return delta_notional > 1e-6
            if is_exit_to_zero:
                return delta_notional > 1e-6
            return abs(delta_w) >= self.deadband_weight and abs(delta_notional) >= self.min_trade_notional

        # 1. Spot sells first (free up cash)
        for sym, key in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            if price <= 0.0:
                continue
            cur_notional = self.spot[sym]["qty"] * price
            tgt_notional = norm[key] * equity
            delta_notional = cur_notional - tgt_notional
            delta_w = actual[key] - norm[key]
            if delta_notional > 0 and should_trade(delta_w, delta_notional, norm[key] <= 1e-9):
                sell_qty = self.spot[sym]["qty"] if norm[key] <= 1e-9 else delta_notional / price
                fill = self._execute_spot_sell(sym, sell_qty, price, now, sleeve, reason)
                if fill:
                    fills.append(fill)

        # 2. Carry closes / reductions (free up cash; always close if carry disabled)
        for sym in SYMBOLS:
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            cur_cap = self.carry[sym]
            tgt_cap = (norm["carry"] * split[sym] * equity) if self.allow_carry else 0.0
            delta_cap = cur_cap - tgt_cap
            delta_w = delta_cap / equity
            if delta_cap > 0:
                compliance_exit = (not self.allow_carry) and cur_cap > 1e-6
                if compliance_exit or should_trade(delta_w, delta_cap, tgt_cap <= 1e-9):
                    c_reason = "Carry Disabled" if compliance_exit else ("Flatten" if force else "Carry Exit")
                    close_amt = cur_cap if (compliance_exit or tgt_cap <= 1e-9) else delta_cap
                    fill = self._execute_carry_close(sym, close_amt, price, now, c_reason)
                    if fill:
                        fills.append(fill)

        # Refresh equity after sells
        equity = self.compute_equity()

        # 3. Spot buys (pro-rata scaled against available cash so neither asset starves)
        spot_buy_plan: list[tuple[str, float, float]] = []
        cost_mult = 1.0 + (self.spot_fee_bps + self.slippage_bps) / 1e4
        total_buy_outflow = 0.0
        for sym, key in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            if price <= 0.0:
                continue
            cur_notional = self.spot[sym]["qty"] * price
            tgt_notional = norm[key] * equity
            delta_notional = tgt_notional - cur_notional
            delta_w = norm[key] - (cur_notional / max(equity, 1e-9))
            if delta_notional > 0 and should_trade(delta_w, delta_notional, False):
                spot_buy_plan.append((sym, delta_notional, price))
                total_buy_outflow += delta_notional * cost_mult

        if spot_buy_plan and self.cash > 1e-6:
            buy_scale = min(1.0, self.cash / max(total_buy_outflow, 1e-12))
            for sym, delta_notional, price in spot_buy_plan:
                fill = self._execute_spot_buy(sym, delta_notional * buy_scale, price, now, sleeve, reason)
                if fill:
                    fills.append(fill)

        # Refresh equity before carry opens
        equity = self.compute_equity()

        # 4. Carry opens / additions (pro-rata scaled against remaining cash, only if allow_carry is True)
        if self.allow_carry and norm["carry"] > 0.0 and self.cash > 1e-6:
            carry_buy_plan: list[tuple[str, float, float]] = []
            total_carry_add = 0.0
            for sym in SYMBOLS:
                price = _finite(prices.get(sym), self.spot[sym]["price"])
                cur_cap = self.carry[sym]
                tgt_cap = norm["carry"] * split[sym] * equity
                delta_cap = tgt_cap - cur_cap
                delta_w = delta_cap / max(equity, 1e-9)
                if delta_cap > 0 and should_trade(delta_w, delta_cap, False):
                    carry_buy_plan.append((sym, delta_cap, price))
                    total_carry_add += delta_cap
            if carry_buy_plan:
                carry_scale = min(1.0, self.cash / max(total_carry_add, 1e-12))
                for sym, delta_cap, price in carry_buy_plan:
                    fill = self._execute_carry_open(sym, delta_cap * carry_scale, price, now, carry_reason)
                    if fill:
                        fills.append(fill)

        self.mark_to_market(prices, ts_ms=now, bar_ts_ms=bar_ts_ms, market_source=market_source)
        self.save()
        if fills:
            self.append_equity(now, force=True)
        return fills

    def flatten(
        self,
        prices: dict[str, float],
        ts_ms: int | None = None,
        *,
        reason: str = "Flatten",
        kill: bool = False,
    ) -> list[dict[str, Any]]:
        """Sell all spot and close all carry legs to 100% cash and latch pause."""
        now = ts_ms if ts_ms is not None else _now_ms()
        fills: list[dict[str, Any]] = []
        for sym in SYMBOLS:
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            if self.spot[sym]["qty"] > 1e-12 and price > 0.0:
                fill = self._execute_spot_sell(
                    sym, self.spot[sym]["qty"], price, now, "manual", reason
                )
                if fill:
                    fills.append(fill)
            if self.carry[sym] > 1e-8:
                fill = self._execute_carry_close(sym, self.carry[sym], price, now, reason)
                if fill:
                    fills.append(fill)

        self.paused = True
        if kill:
            self.killed = True
        self.target_weights = {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}
        self.mark_to_market(prices, ts_ms=now)
        self.save()
        self.append_equity(now, force=True)
        return fills

    def reset(
        self,
        prices: dict[str, float],
        ts_ms: int | None = None,
        *,
        starting_capital: float | None = None,
        unpause: bool = True,
    ) -> None:
        """Reset portfolio flat to 100% cash and restart PnL / benchmark tracking."""
        now = ts_ms if ts_ms is not None else _now_ms()
        if starting_capital is not None:
            cap = _finite(starting_capital, self.starting_capital)
            if 10.0 <= cap <= 100_000_000.0:
                self.starting_capital = cap

        self.cash = self.starting_capital
        for sym in SYMBOLS:
            price = _finite(prices.get(sym), self.spot[sym]["price"])
            self.spot[sym] = {"qty": 0.0, "price": price, "avg_entry": 0.0, "realized_pnl": 0.0}
            self.carry[sym] = 0.0
        self.accrued_funding_usdt = 0.0
        self.last_funding_bucket = int(now) // EIGHT_HOURS_MS
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.fills_count = 0
        self._trade_seq = 0
        self.peak_equity = self.starting_capital
        self.drawdown_pct = 0.0
        self.max_drawdown_pct = 0.0

        self.benchmark_start_btc = 0.0
        self.benchmark_start_eth = 0.0
        self.benchmark_units = {sym: 0.0 for sym in SYMBOLS}
        self.benchmark_equity = self.starting_capital
        self.benchmark_buy_hold_pct = 0.0

        self.target_weights = {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}
        self.actual_weights = {"btc": 0.0, "eth": 0.0, "carry": 0.0, "cash": 1.0}
        if unpause:
            self.paused = False
            self.killed = False
        self.started_at = int(now)
        self._last_equity_ts = 0
        self._last_equity_val = self.starting_capital

        # Truncate append-only logs cleanly on reset
        for log_path in (self.trades_path, self.equity_path):
            tmp = log_path.parent / f".{log_path.name}.{os.getpid()}.tmp"
            tmp.write_text("", encoding="utf-8")
            tmp.replace(log_path)

        self.mark_to_market(prices, ts_ms=now)
        self.save()
        self.append_equity(now, force=True)

    def poll_control(
        self,
        prices: dict[str, float],
        ts_ms: int | None = None,
    ) -> ControlResult:
        """Read control.json and apply sticky desired settings and edge-triggered commands."""
        ctrl = self._read_control()
        if not ctrl:
            return ControlResult()

        now = ts_ms if ts_ms is not None else _now_ms()
        result = ControlResult()
        changed_state = False

        seq = int(_finite(ctrl.get("seq"), 0))
        acked_seq = max(self.last_acked_seq, int(_finite(ctrl.get("acked_seq"), 0)))
        desired = ctrl.get("desired") if isinstance(ctrl.get("desired"), dict) else {}

        # Sync sticky settings from desired
        if desired:
            prof = desired.get("active_profile")
            if prof in VALID_PROFILES and prof != self.active_profile:
                self.active_profile = prof
                result.needs_reeval = True
                result.actions_applied.append(f"profile:{prof}")
                changed_state = True
            if "allow_carry" in desired and bool(desired["allow_carry"]) != self.allow_carry:
                self.allow_carry = bool(desired["allow_carry"])
                result.needs_reeval = True
                result.actions_applied.append(f"carry:{self.allow_carry}")
                changed_state = True
                if not self.allow_carry:
                    for sym in SYMBOLS:
                        if self.carry[sym] > 1e-8:
                            p = _finite(prices.get(sym), self.spot[sym]["price"])
                            self._execute_carry_close(sym, self.carry[sym], p, now, "Carry Disabled")
            if "use_qwen" in desired and bool(desired["use_qwen"]) != self.use_qwen:
                self.use_qwen = bool(desired["use_qwen"])
                result.needs_reeval = True
                result.actions_applied.append(f"qwen:{self.use_qwen}")
                changed_state = True

        # Process edge-triggered command if seq > acked_seq (or simple action without seq)
        action = ctrl.get("pending_one_shot") or ctrl.get("action")
        has_new_cmd = seq > acked_seq or (
            seq == 0 and action is not None and ctrl.get("command_id") != self.last_command_id
        )

        if has_new_cmd and isinstance(action, str):
            act = action.strip().lower()
            val = ctrl.get("value")
            cmd_id = ctrl.get("command_id") or f"cmd-{now}-{seq}"

            if act == "pause":
                self.paused = True
                result.actions_applied.append("pause")
                changed_state = True
            elif act == "resume":
                self.paused = False
                self.killed = False
                result.needs_reeval = True
                result.actions_applied.append("resume")
                changed_state = True
            elif act in ("flatten", "kill"):
                self.flatten(prices, ts_ms=now, reason="Flatten", kill=(act == "kill"))
                result.actions_applied.append(act)
                changed_state = True
            elif act == "profile":
                if isinstance(val, str) and val in VALID_PROFILES:
                    self.active_profile = val
                    result.needs_reeval = True
                    result.actions_applied.append(f"profile:{val}")
                    changed_state = True
            elif act == "carry":
                new_carry = bool(val)
                self.allow_carry = new_carry
                if not new_carry:
                    for sym in SYMBOLS:
                        if self.carry[sym] > 1e-8:
                            p = _finite(prices.get(sym), self.spot[sym]["price"])
                            self._execute_carry_close(sym, self.carry[sym], p, now, "Carry Disabled")
                result.needs_reeval = True
                result.actions_applied.append(f"carry:{new_carry}")
                changed_state = True
            elif act == "qwen":
                self.use_qwen = bool(val)
                result.needs_reeval = True
                result.actions_applied.append(f"qwen:{self.use_qwen}")
                changed_state = True
            elif act == "capital":
                cap = _finite(val, -1.0)
                if 10.0 <= cap <= 100_000_000.0:
                    self.reset(prices, ts_ms=now, starting_capital=cap, unpause=False)
                    result.needs_reeval = not self.paused
                    result.actions_applied.append(f"capital:{cap}")
                    changed_state = True
            elif act == "reset":
                desired_cap = desired.get("starting_capital") if isinstance(desired, dict) else None
                raw_cap = val if val is not None else desired_cap
                cap = _finite(raw_cap, self.starting_capital) if raw_cap is not None else self.starting_capital
                if not (10.0 <= cap <= 100_000_000.0):
                    cap = self.starting_capital
                self.reset(prices, ts_ms=now, starting_capital=cap, unpause=True)
                result.needs_reeval = True
                result.actions_applied.append("reset")
                changed_state = True
            elif act == "refresh":
                result.needs_reeval = True
                result.actions_applied.append("refresh")
                changed_state = True

            self.last_command_id = str(cmd_id)
            if seq > 0:
                self.last_acked_seq = seq
            changed_state = True

            # Ack back to control.json unless a newer seq arrived concurrently
            latest = self._read_control()
            if latest and int(_finite(latest.get("seq"), 0)) == seq:
                latest["acked_seq"] = seq
                latest["acked_at"] = now
                latest["pending_one_shot"] = None
                if isinstance(latest.get("desired"), dict):
                    latest["desired"]["paused"] = self.paused
                    latest["desired"]["killed"] = self.killed
                    latest["desired"]["active_profile"] = self.active_profile
                    latest["desired"]["allow_carry"] = self.allow_carry
                    latest["desired"]["use_qwen"] = self.use_qwen
                    latest["desired"]["starting_capital"] = self.starting_capital
                _atomic_write_json(self.control_path, latest)

        elif desired:
            # Respect desired pause/kill flags if changed directly without seq bump
            if "killed" in desired and bool(desired["killed"]) and not self.killed:
                self.flatten(prices, ts_ms=now, reason="Flatten", kill=True)
                result.actions_applied.append("kill")
                changed_state = True
            elif "paused" in desired and bool(desired["paused"]) != self.paused:
                self.paused = bool(desired["paused"])
                if not self.paused:
                    self.killed = False
                    result.needs_reeval = True
                result.actions_applied.append("pause" if self.paused else "resume")
                changed_state = True

        if changed_state:
            self.mark_to_market(prices, ts_ms=now)
            self.save()
        return result

    def append_equity(self, ts_ms: int | None = None, *, force: bool = False) -> bool:
        """Append a point to equity.jsonl with deduplication and bounded retention."""
        now = int(ts_ms if ts_ms is not None else _now_ms())
        equity = self.compute_equity()

        if now <= self._last_equity_ts and not force:
            return False
        if not force and self._last_equity_ts > 0:
            elapsed = now - self._last_equity_ts
            rel_diff = abs(equity - self._last_equity_val) / max(self._last_equity_val, 1e-9)
            if elapsed < 60_000 and rel_diff < 1e-5:
                return False

        if now <= self._last_equity_ts:
            now = self._last_equity_ts + 1

        w = self._compute_actual_weights(equity)
        row = {
            "ts": now,
            "equity": round(_finite(equity), 4),
            "benchmark_equity": round(_finite(self.benchmark_equity), 4),
            "btc_w": round(w["btc"], 6),
            "eth_w": round(w["eth"], 6),
            "carry_w": round(w["carry"], 6),
            "cash_w": round(w["cash"], 6),
            "dd": round(_finite(self.drawdown_pct), 4),
        }
        _append_jsonl(self.equity_path, row)
        self._last_equity_ts = now
        self._last_equity_val = equity
        self._compact_equity_if_needed()
        return True

    def _compact_equity_if_needed(self) -> None:
        try:
            if not self.equity_path.exists():
                return
            if self.equity_path.stat().st_size < 512_000:
                return
            lines = self.equity_path.read_text(encoding="utf-8").splitlines()
            if len(lines) <= MAX_EQUITY_ROWS:
                return
            trimmed = "\n".join(lines[-MAX_EQUITY_ROWS:]) + "\n"
            tmp = self.equity_path.parent / f".{self.equity_path.name}.{os.getpid()}.tmp"
            tmp.write_text(trimmed, encoding="utf-8")
            tmp.replace(self.equity_path)
        except OSError:
            pass

    def to_dict(self) -> dict[str, Any]:
        equity = self.compute_equity()
        pnl_usdt = equity - self.starting_capital
        pnl_pct = ((equity / max(self.starting_capital, 1e-9)) - 1.0) * 100.0
        alpha_pct = pnl_pct - self.benchmark_buy_hold_pct
        actual_w = self._compute_actual_weights(equity)

        positions: dict[str, Any] = {}
        for sym, short in SYMBOL_SHORT.items():
            p = self.spot[sym]
            notional = p["qty"] * p["price"]
            unrl = (p["price"] - p["avg_entry"]) * p["qty"] if p["qty"] > 1e-12 else 0.0
            positions[short] = {
                "symbol": sym,
                "qty": round(_finite(p["qty"]), 8),
                "price": round(_finite(p["price"]), 6),
                "notional": round(_finite(notional), 4),
                "avg_entry": round(_finite(p["avg_entry"]), 6),
                "unrealized_pnl": round(_finite(unrl), 4),
                "realized_pnl": round(_finite(p["realized_pnl"]), 4),
            }

        carry_btc = max(0.0, self.carry["BTCUSDT"])
        carry_eth = max(0.0, self.carry["ETHUSDT"])
        carry_total = carry_btc + carry_eth
        if carry_total > 1e-9:
            w_rate_bps = (
                carry_btc * self.carry_funding_bps["BTCUSDT"]
                + carry_eth * self.carry_funding_bps["ETHUSDT"]
            ) / carry_total
        else:
            w_rate_bps = 0.5 * (
                self.carry_funding_bps["BTCUSDT"] + self.carry_funding_bps["ETHUSDT"]
            )
        # Capital-level annualized yield accounts for 0.40x leg allocation
        ann_yield_pct = (w_rate_bps / 1e4) * 3.0 * 365.0 * CARRY_ALLOC_PER_LEG * 100.0

        positions["CARRY"] = {
            "symbol": "BTC_ETH_BASIS",
            "notional": round(_finite(carry_total), 6),
            "btc_notional": round(_finite(carry_btc), 6),
            "eth_notional": round(_finite(carry_eth), 6),
            "funding_rate_8h_bps": round(_finite(w_rate_bps), 4),
            "annualized_yield_pct": round(_finite(ann_yield_pct), 4),
            "accrued_funding_usdt": round(_finite(self.accrued_funding_usdt), 6),
            "active": carry_total > 1e-6,
        }

        return {
            "schema_version": 1,
            "bot_status": self.bot_status(),
            "mode": self.mode,
            "market_source": self.market_source,
            "active_profile": self.active_profile,
            "allow_carry": self.allow_carry,
            "use_qwen": self.use_qwen,
            "paused": self.paused,
            "killed": self.killed,
            "starting_capital": round(_finite(self.starting_capital), 6),
            "equity": round(_finite(equity), 6),
            "cash": round(_finite(self.cash), 6),
            "pnl_usdt": round(_finite(pnl_usdt), 6),
            "pnl_pct": round(_finite(pnl_pct), 4),
            "peak_equity": round(_finite(self.peak_equity), 6),
            "drawdown_pct": round(_finite(min(0.0, self.drawdown_pct)), 4),
            "max_drawdown_pct": round(_finite(min(0.0, self.max_drawdown_pct)), 4),
            "total_fees": round(_finite(self.total_fees), 6),
            "total_slippage": round(_finite(self.total_slippage), 6),
            "fills_count": int(self.fills_count),
            "benchmark_start_btc": round(_finite(self.benchmark_start_btc), 6),
            "benchmark_start_eth": round(_finite(self.benchmark_start_eth), 6),
            "benchmark_units": {
                "BTCUSDT": round(_finite(self.benchmark_units["BTCUSDT"]), 8),
                "ETHUSDT": round(_finite(self.benchmark_units["ETHUSDT"]), 8),
            },
            "benchmark_equity": round(_finite(self.benchmark_equity), 4),
            "benchmark_buy_hold_pct": round(_finite(self.benchmark_buy_hold_pct), 4),
            "alpha_pct": round(_finite(alpha_pct), 4),
            "regime": self.regime,
            "positions": positions,
            "target_weights": self.target_weights,
            "actual_weights": actual_w,
            "sleeves": self.sleeves,
            "last_command_id": self.last_command_id,
            "last_funding_bucket": self.last_funding_bucket,
            "last_bar_ts": int(self.last_bar_ts),
            "started_at": int(self.started_at),
            "updated_at": int(self.updated_at),
            "bot_pid": os.getpid(),
        }

    def save(self) -> None:
        _atomic_write_json(self.state_path, self.to_dict())
