"""Automated unit & invariant test suite for TradingYote's multi-sleeve portfolio engine.

Covers:
1. Strict causality / zero-lookahead invariance for 4h spot signals (corruption & truncation).
2. Carry allocator causality (strictly prior funding settlements) and compliance gate (allow_carry=False).
3. Portfolio risk overlay & accounting invariants (caps, deadband, DD brake, Qwen news throttle).
4. PaperBroker persistence, fee/slippage accounting, reload consistency, flatten, profile switch & reset.
5. Backtest accounting parity, finite metrics, stressed-cost dominance, and Buy & Hold benchmark math.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml.portfolio.backtest import (
    CostModel,
    StudyDataset,
    simulate_benchmark_50_50,
    simulate_portfolio,
    verify_signal_causality,
)
from ml.portfolio.broker import (
    CARRY_ALLOC_PER_LEG,
    EIGHT_HOURS_MS,
    PaperBroker,
)
from ml.portfolio.carry import (
    CarryAction,
    CarryConfig,
    FundingSettlement,
    align_funding_to_4h,
    allocate_carry_step,
    allocate_carry_weights,
)
from ml.portfolio.risk import (
    PortfolioRiskConfig,
    RiskState,
    apply_risk_overlay,
)
from ml.portfolio.signals import (
    BAR_MS,
    PROFILES,
    STUDY_DIR,
    align_for_replay,
    compute_signals,
    compute_signals_from_bars,
    load_bars_from_summary,
)


def _make_synthetic_4h_bars(
    n_bars: int = 900, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic multi-regime 4h OHLCV + taker-buy bars for (BTC, ETH)."""
    rng = np.random.default_rng(seed)

    # Multi-regime drifts: uptrend -> pullback -> rotation -> rally so all sleeves activate
    drift_btc = np.full(n_bars, 0.0012, dtype=np.float64)
    drift_eth = np.full(n_bars, 0.0014, dtype=np.float64)
    if n_bars > 380:
        drift_btc[240:300] = -0.0040
        drift_eth[240:300] = -0.0030
        drift_btc[300:460] = 0.0022
        drift_eth[300:460] = 0.0005
    if n_bars > 600:
        drift_btc[460:560] = -0.0018
        drift_eth[460:560] = 0.0020

    r_btc = rng.normal(drift_btc, 0.011)
    r_eth = rng.normal(drift_eth, 0.014)

    close_btc = 30000.0 * np.exp(np.cumsum(r_btc))
    close_eth = 1800.0 * np.exp(np.cumsum(r_eth))
    close = np.column_stack([close_btc, close_eth])

    open_ = np.vstack([close[:1], close[:-1]])
    spread = np.abs(rng.normal(0.005, 0.002, size=(n_bars, 2)))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(0.5, 1.0 - spread)

    volume = np.column_stack(
        [rng.uniform(400.0, 2500.0, size=n_bars), rng.uniform(3000.0, 18000.0, size=n_bars)]
    )
    buy_frac = np.clip(0.50 + 0.08 * np.sign(np.column_stack([r_btc, r_eth])) + rng.normal(0.0, 0.04, size=(n_bars, 2)), 0.15, 0.85)
    buy_volume = volume * buy_frac
    valid = np.ones((n_bars, 2), dtype=bool)
    return close, high, low, volume, buy_volume, valid


def _assert_bit_identical(testcase: unittest.TestCase, a: np.ndarray, b: np.ndarray, msg: str = "") -> None:
    """Assert two float/bool arrays are bit-for-bit identical (treating NaN positions identically)."""
    testcase.assertEqual(a.shape, b.shape, f"Shape mismatch: {msg}")
    testcase.assertEqual(a.dtype, b.dtype, f"Dtype mismatch: {msg}")
    if np.issubdtype(a.dtype, np.floating):
        nan_a = np.isnan(a)
        nan_b = np.isnan(b)
        testcase.assertTrue(np.array_equal(nan_a, nan_b), f"NaN mask mismatch: {msg}")
        fin_a = a[~nan_a]
        fin_b = b[~nan_b]
        testcase.assertEqual(fin_a.tobytes(), fin_b.tobytes(), f"Bit-for-bit mismatch: {msg}")
    else:
        testcase.assertEqual(a.tobytes(), b.tobytes(), f"Bit-for-bit mismatch: {msg}")


class TestSignalCausality(unittest.TestCase):
    """Strict causality / zero-lookahead tests for 4h multi-sleeve signal engine."""

    def test_zero_lookahead_future_corruption_bit_identical(self) -> None:
        close, high, low, volume, buy_volume, valid = _make_synthetic_4h_bars(n_bars=900, seed=101)
        cutoff = 550

        # Heavily corrupt ALL bars strictly after cutoff: 10x prices, 50x volume, inverted order flow
        c_corr = close.copy()
        h_corr = high.copy()
        l_corr = low.copy()
        v_corr = volume.copy()
        b_corr = buy_volume.copy()

        c_corr[cutoff + 1 :] *= 10.0
        h_corr[cutoff + 1 :] *= 12.0
        l_corr[cutoff + 1 :] *= 8.0
        v_corr[cutoff + 1 :] *= 50.0
        b_corr[cutoff + 1 :] = v_corr[cutoff + 1 :] - (buy_volume[cutoff + 1 :] * 50.0)

        for profile_name in PROFILES:
            w_clean, d_clean = compute_signals(
                close, high, low, volume, buy_volume, valid, profile=profile_name, return_details=True
            )
            w_corr, d_corr = compute_signals(
                c_corr, h_corr, l_corr, v_corr, b_corr, valid, profile=profile_name, return_details=True
            )

            # Weights at indices <= cutoff must be BIT-FOR-BIT IDENTICAL
            _assert_bit_identical(
                self,
                w_clean[: cutoff + 1],
                w_corr[: cutoff + 1],
                f"weights[:cutoff+1] for profile={profile_name}",
            )

            # Every internal sleeve & risk series at indices <= cutoff must be BIT-FOR-BIT IDENTICAL
            for key, arr_clean in d_clean["series"].items():
                arr_corr = d_corr["series"][key]
                _assert_bit_identical(
                    self,
                    arr_clean[: cutoff + 1],
                    arr_corr[: cutoff + 1],
                    f"series[{key!r}][:cutoff+1] for profile={profile_name}",
                )

            # Sanity: signals before cutoff are non-trivial, and corruption actually altered bars > cutoff
            self.assertTrue(
                np.any(w_clean[: cutoff + 1] > 0.05),
                f"Expected non-zero exposure before cutoff for {profile_name}",
            )
            self.assertFalse(
                np.allclose(w_clean[cutoff + 1 :], w_corr[cutoff + 1 :]),
                f"Future corruption should affect bars > cutoff for {profile_name}",
            )

    def test_zero_lookahead_truncation_invariance(self) -> None:
        close, high, low, volume, buy_volume, valid = _make_synthetic_4h_bars(n_bars=800, seed=202)
        # cutoff >= 210 ensures min_warm = min(42, max(12, n//5)) == 42 for both truncated and full runs
        cutoff = 480

        w_full, d_full = compute_signals(
            close, high, low, volume, buy_volume, valid, profile="balanced", return_details=True
        )
        w_trunc, d_trunc = compute_signals(
            close[: cutoff + 1],
            high[: cutoff + 1],
            low[: cutoff + 1],
            volume[: cutoff + 1],
            buy_volume[: cutoff + 1],
            valid[: cutoff + 1],
            profile="balanced",
            return_details=True,
        )

        _assert_bit_identical(self, w_full[: cutoff + 1], w_trunc, "truncation weights")
        for key in d_full["series"]:
            _assert_bit_identical(
                self, d_full["series"][key][: cutoff + 1], d_trunc["series"][key], f"truncation {key}"
            )

    def test_zero_lookahead_on_real_study_bars(self) -> None:
        if not (STUDY_DIR / "BTCUSDT.summary.npz").exists():
            self.skipTest("work/study summary data not present")
        bars = load_bars_from_summary(STUDY_DIR)
        start, end = 5000, 6200
        self.assertGreater(bars.n_bars, end)

        c = bars.close[start:end].copy()
        h = bars.high[start:end].copy()
        l = bars.low[start:end].copy()
        v = bars.volume[start:end].copy()
        b = bars.taker_buy[start:end].copy()
        val = bars.valid[start:end].copy()
        cutoff = 750

        w_ref, d_ref = compute_signals(c, h, l, v, b, val, profile="balanced", return_details=True)

        c2, h2, l2, v2, b2 = c.copy(), h.copy(), l.copy(), v.copy(), b.copy()
        c2[cutoff + 1 :] *= 10.0
        h2[cutoff + 1 :] *= 10.0
        l2[cutoff + 1 :] *= 10.0
        b2[cutoff + 1 :] = np.where(np.isfinite(v2[cutoff + 1 :]), v2[cutoff + 1 :] - b2[cutoff + 1 :], np.nan)

        w_mut, d_mut = compute_signals(c2, h2, l2, v2, b2, val, profile="balanced", return_details=True)
        _assert_bit_identical(self, w_ref[: cutoff + 1], w_mut[: cutoff + 1], "real study weights")
        for key in d_ref["series"]:
            _assert_bit_identical(
                self, d_ref["series"][key][: cutoff + 1], d_mut["series"][key][: cutoff + 1], f"real study {key}"
            )

    def test_align_for_replay_shifts_strictly_one_bar(self) -> None:
        raw = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.1]], dtype=np.float64)
        shifted = align_for_replay(raw)
        np.testing.assert_array_equal(shifted[0], np.array([0.0, 0.0]))
        np.testing.assert_array_equal(shifted[1:], raw[:-1])


class TestCarryCausality(unittest.TestCase):
    """Carry causality (strictly prior funding settlements) and compliance-gate tests."""

    def _build_funding_timeline(
        self, n_days: int = 120, rate_decimal: float = 0.00015
    ) -> tuple[np.ndarray, dict[str, list[FundingSettlement]]]:
        start_ms = 1_704_067_200_000  # 2024-01-01T00:00:00Z (exact 8h boundary)
        n_bars = n_days * 6
        grid_ms = start_ms + np.arange(n_bars, dtype=np.int64) * BAR_MS
        n_settlements = n_days * 3
        settlements: dict[str, list[FundingSettlement]] = {}
        for sym in ("BTCUSDT", "ETHUSDT"):
            rows = []
            for k in range(n_settlements):
                ts = start_ms + k * EIGHT_HOURS_MS
                rows.append(
                    FundingSettlement(
                        symbol=sym,
                        bucket_ms=ts,
                        funding_time_ms=ts,
                        funding_rate=rate_decimal,
                        mark_price=50000.0 if sym == "BTCUSDT" else 2500.0,
                    )
                )
            settlements[sym] = rows
        return grid_ms, settlements

    def test_carry_uses_strictly_prior_settlements_only(self) -> None:
        grid_ms, clean_settlements = self._build_funding_timeline(n_days=120, rate_decimal=0.00018)
        n_bars = len(grid_ms)
        spot_w = np.full((n_bars, 2), 0.15, dtype=np.float64)  # 0.30 spot gross -> 0.70 idle cash

        # Choose an exact 8h settlement boundary bar well past the 30d warmup (bar 450 -> day 75)
        cutoff_idx = 450
        cutoff_ms = int(grid_ms[cutoff_idx])
        self.assertEqual(cutoff_ms % EIGHT_HOURS_MS, 0)

        # Corrupt every settlement AT or AFTER cutoff_ms (including bucket_ms == cutoff_ms!)
        corrupted_settlements: dict[str, list[FundingSettlement]] = {}
        for sym, rows in clean_settlements.items():
            corrupted_settlements[sym] = [
                FundingSettlement(
                    symbol=s.symbol,
                    bucket_ms=s.bucket_ms,
                    funding_time_ms=s.funding_time_ms,
                    funding_rate=-0.05 if s.bucket_ms >= cutoff_ms else s.funding_rate,
                    mark_price=s.mark_price,
                )
                for s in rows
            ]

        aligned_clean = align_funding_to_4h(grid_ms, clean_settlements)
        aligned_corr = align_funding_to_4h(grid_ms, corrupted_settlements)

        # Trailing metrics at indices <= cutoff_idx MUST NOT include settlement at cutoff_ms
        for attr in ("trailing_7d_bps", "trailing_14d_bps", "trailing_30d_bps", "trailing_60d_bps", "valid_funding"):
            _assert_bit_identical(
                self,
                getattr(aligned_clean, attr)[: cutoff_idx + 1],
                getattr(aligned_corr, attr)[: cutoff_idx + 1],
                f"aligned_funding.{attr}[:cutoff+1]",
            )

        cfg = CarryConfig(allow_carry=True)
        cw_clean, active_clean = allocate_carry_weights(spot_w, aligned_clean, config=cfg)
        cw_corr, active_corr = allocate_carry_weights(spot_w, aligned_corr, config=cfg)

        _assert_bit_identical(self, cw_clean[: cutoff_idx + 1], cw_corr[: cutoff_idx + 1], "carry weights[:cutoff+1]")
        _assert_bit_identical(
            self, active_clean[: cutoff_idx + 1], active_corr[: cutoff_idx + 1], "carry active[:cutoff+1]"
        )

        # Confirm carry actually opened before cutoff and exited after the negative funding shock
        self.assertTrue(np.any(cw_clean[: cutoff_idx + 1] > 0.10))
        self.assertTrue(np.all(cw_corr[cutoff_idx + 30 :] == 0.0))

        # Hard zero-leverage invariant across all bars
        self.assertTrue(np.all(cw_clean >= 0.0))
        self.assertTrue(np.all(spot_w.sum(axis=1) + cw_clean.sum(axis=1) <= 1.0 + 1e-12))

    def test_carry_strictly_zero_when_disabled(self) -> None:
        # Compliance default must be False
        self.assertFalse(CarryConfig().allow_carry)

        grid_ms, settlements = self._build_funding_timeline(n_days=90, rate_decimal=0.00030)
        aligned = align_funding_to_4h(grid_ms, settlements)
        spot_w = np.zeros((len(grid_ms), 2), dtype=np.float64)

        cw, active = allocate_carry_weights(spot_w, aligned, config=CarryConfig(allow_carry=False))
        self.assertTrue(np.all(cw == 0.0))
        self.assertTrue(np.all(~active))

        # Single-step live allocator must also stay strictly 0 and trigger compliance exit if open
        strong_metrics = {
            "BTCUSDT": {"mean_bps_7d": 3.0, "mean_bps_14d": 3.0, "mean_bps_30d": 3.0, "mean_bps_60d": 3.0},
            "ETHUSDT": {"mean_bps_7d": 3.0, "mean_bps_14d": 3.0, "mean_bps_30d": 3.0, "mean_bps_60d": 3.0},
        }
        step_flat = allocate_carry_step(
            spot_gross_weight=0.10,
            equity_usdt=10_000.0,
            metrics_by_symbol=strong_metrics,
            current_carry_weights={"BTCUSDT": 0.0, "ETHUSDT": 0.0},
            config=CarryConfig(allow_carry=False),
        )
        self.assertEqual(step_flat["total_carry_weight"], 0.0)
        self.assertEqual(step_flat["target_carry_weights"], {"BTCUSDT": 0.0, "ETHUSDT": 0.0})
        self.assertEqual(step_flat["status"], "disabled")

        step_exit = allocate_carry_step(
            spot_gross_weight=0.10,
            equity_usdt=10_000.0,
            metrics_by_symbol=strong_metrics,
            current_carry_weights={"BTCUSDT": 0.25, "ETHUSDT": 0.25},
            config=CarryConfig(allow_carry=False),
        )
        self.assertEqual(step_exit["total_carry_weight"], 0.0)
        self.assertEqual(step_exit["actions"]["BTCUSDT"], CarryAction.EXIT_COMPLIANCE.value)
        self.assertEqual(step_exit["actions"]["ETHUSDT"], CarryAction.EXIT_COMPLIANCE.value)


class TestRiskOverlayInvariants(unittest.TestCase):
    """Risk overlay caps, deadband, drawdown brake, and Qwen sentiment throttle tests."""

    def test_gross_and_single_asset_caps_and_no_negative_weights(self) -> None:
        for pname in PROFILES:
            cfg = PortfolioRiskConfig.from_profile(pname)
            state = RiskState(peak_equity=1000.0)
            for raw in ([-0.5, 2.0], [0.95, 0.95], [math.nan, 0.85], [1.5, -1.0]):
                final_w, _, _ = apply_risk_overlay(
                    raw, [0.0, 0.0], equity=1000.0, state=state, config=cfg
                )
                self.assertTrue(np.all(np.isfinite(final_w)))
                self.assertTrue(np.all(final_w >= 0.0))
                self.assertTrue(np.all(final_w <= cfg.max_single_asset + 1e-12))
                self.assertLessEqual(float(final_w.sum()), min(1.0, cfg.max_gross) + 1e-12)

    def test_deadband_suppresses_tiny_churn_but_allows_full_exit(self) -> None:
        cfg = PortfolioRiskConfig.from_profile("balanced")  # rebalance_deadband = 0.04
        state = RiskState(peak_equity=1000.0)

        # Tiny < 4% drift should be suppressed
        curr = np.array([0.30, 0.20])
        tgt = np.array([0.32, 0.19])  # max_delta=0.02 < 0.04, l1_delta=0.03 < 0.06
        final_w, _, info = apply_risk_overlay(tgt, curr, equity=1000.0, state=state, config=cfg)
        self.assertTrue(info["deadband_suppressed"])
        self.assertFalse(info["rebalanced"])
        np.testing.assert_allclose(final_w, curr, atol=1e-12)

        # Full exit to 0.0 must NEVER be blocked even if current weight < 4%
        curr_small = np.array([0.03, 0.0])
        final_exit, _, info_exit = apply_risk_overlay(
            [0.0, 0.0], curr_small, equity=1000.0, state=state, config=cfg
        )
        self.assertFalse(info_exit["deadband_suppressed"])
        self.assertTrue(info_exit["rebalanced"])
        np.testing.assert_allclose(final_exit, [0.0, 0.0], atol=1e-12)

    def test_drawdown_brake_triggers_on_crash_and_recovers_with_hysteresis(self) -> None:
        cfg = PortfolioRiskConfig.from_profile("balanced")  # dd_soft=0.12, dd_hard=0.22, dd_floor=0.45
        state = RiskState(peak_equity=1000.0)
        raw_target = np.array([0.50, 0.30])  # gross 0.80

        # Normal regime (0% DD)
        w0, state, info0 = apply_risk_overlay(raw_target, [0.0, 0.0], equity=1000.0, state=state, config=cfg)
        self.assertAlmostEqual(state.dd_scalar, 1.0, places=6)
        self.assertAlmostEqual(float(w0.sum()), 0.80, places=6)
        self.assertEqual(info0["status"], "nominal")

        # Simulated crash: 17% drawdown (halfway between dd_soft=0.12 and dd_hard=0.22)
        w1, state, info1 = apply_risk_overlay(raw_target, w0, equity=830.0, state=state, config=cfg)
        self.assertLess(state.dd_scalar, 0.80)
        self.assertGreater(state.dd_scalar, cfg.dd_floor)
        self.assertEqual(info1["status"], "dd_brake")
        self.assertLess(float(w1.sum()), float(w0.sum()) - 0.15)

        # Deeper crash: 28% drawdown (beyond dd_hard=0.22) -> hits dd_floor
        w2, state, info2 = apply_risk_overlay(raw_target, w1, equity=720.0, state=state, config=cfg)
        self.assertAlmostEqual(state.dd_scalar, cfg.dd_floor, places=6)
        self.assertLessEqual(float(w2.sum()), float(raw_target.sum()) * cfg.dd_floor + 1e-6)
        self.assertEqual(info2["status"], "dd_brake")

        # Small bounce inside hysteresis band (DD improves by 1% < 2% hysteresis) -> scalar holds at floor
        _, state_hold, _ = apply_risk_overlay(raw_target, w2, equity=730.0, state=state, config=cfg)
        self.assertAlmostEqual(state_hold.dd_scalar, cfg.dd_floor, places=6)

        # Meaningful recovery below dd_soft -> scalar steps upward smoothly (not instant jump to 1.0)
        _, state_rec, _ = apply_risk_overlay(raw_target, w2, equity=920.0, state=state_hold, config=cfg)
        self.assertGreater(state_rec.dd_scalar, cfg.dd_floor)
        self.assertLess(state_rec.dd_scalar, 1.0)

    def test_qwen_negative_signal_throttles_buys_without_panic_exits(self) -> None:
        cfg = PortfolioRiskConfig.from_profile("balanced")  # qwen_negative_threshold=-0.30, buy_scale=0.50
        state = RiskState(peak_equity=1000.0)

        # Case 1: New buys are scaled down by 50%
        w_buy, _, info_buy = apply_risk_overlay(
            [0.60, 0.20], [0.20, 0.0], equity=1000.0, state=state, config=cfg, qwen_scores=(-0.60, -0.50)
        )
        np.testing.assert_allclose(w_buy, [0.40, 0.10], atol=1e-6)
        self.assertAlmostEqual(info_buy["qwen_multiplier"], 0.50, places=6)
        self.assertEqual(info_buy["status"], "qwen_cautious")

        # Case 2: Existing holdings are NOT panic-sold on negative Qwen sentiment
        w_hold, _, info_hold = apply_risk_overlay(
            [0.40, 0.30], [0.40, 0.30], equity=1000.0, state=state, config=cfg, qwen_scores=(-0.95, -0.95)
        )
        np.testing.assert_allclose(w_hold, [0.40, 0.30], atol=1e-6)
        self.assertAlmostEqual(info_hold["qwen_multiplier"], 1.0, places=6)

        # Case 3: Signal-driven exits are NEVER blocked by Qwen
        w_exit, _, _ = apply_risk_overlay(
            [0.0, 0.0], [0.40, 0.20], equity=1000.0, state=state, config=cfg, qwen_scores=(-0.95, -0.95)
        )
        np.testing.assert_allclose(w_exit, [0.0, 0.0], atol=1e-6)

    def test_paused_and_killed_modes(self) -> None:
        cfg = PortfolioRiskConfig.from_profile("balanced")
        state = RiskState(peak_equity=1000.0)
        curr = np.array([0.35, 0.25])

        w_pause, _, info_p = apply_risk_overlay(
            [0.0, 0.0], curr, equity=1000.0, state=state, config=cfg, paused=True
        )
        np.testing.assert_allclose(w_pause, curr, atol=1e-12)
        self.assertEqual(info_p["status"], "paused")

        w_kill, _, info_k = apply_risk_overlay(
            [0.50, 0.30], curr, equity=1000.0, state=state, config=cfg, killed=True
        )
        np.testing.assert_allclose(w_kill, [0.0, 0.0], atol=1e-12)
        self.assertEqual(info_k["status"], "killed")


class TestPaperBrokerPersistenceAndAccounting(unittest.TestCase):
    """PaperBroker accounting, fee/slippage, persistence, flatten, profile switch & reset tests."""

    def test_starting_cash_buy_sell_fees_slippage_and_equity_invariant(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yote-broker-acct-") as tmp:
            broker = PaperBroker(state_dir=tmp, mode="synthetic", starting_capital=1000.0)
            self.assertAlmostEqual(broker.cash, 1000.0, places=6)
            self.assertAlmostEqual(broker.compute_equity(), 1000.0, places=6)
            self.assertFalse(broker.allow_carry)

            p0 = {"BTCUSDT": 60000.0, "ETHUSDT": 3000.0}
            ts0 = 1_710_000_000_000
            fills = broker.rebalance(
                {"btc": 0.40, "eth": 0.30, "carry": 0.0, "cash": 0.30},
                p0,
                ts_ms=ts0,
                reason="Initial Entry",
            )
            self.assertEqual(len(fills), 2)
            self.assertEqual(broker.fills_count, 2)
            self.assertGreater(broker.total_fees, 0.0)
            self.assertGreater(broker.total_slippage, 0.0)

            # Exact fee & slippage conservation at entry prices
            manual_eq = (
                broker.cash
                + broker.spot["BTCUSDT"]["qty"] * p0["BTCUSDT"]
                + broker.spot["ETHUSDT"]["qty"] * p0["ETHUSDT"]
                + broker.carry["BTCUSDT"]
                + broker.carry["ETHUSDT"]
            )
            self.assertAlmostEqual(manual_eq, broker.compute_equity(), places=8)
            self.assertAlmostEqual(
                1000.0 - manual_eq, broker.total_fees + broker.total_slippage, places=8
            )

            # Verify exact bps rates (10 bps fee, 2 bps slippage)
            btc_fill = next(f for f in fills if f["symbol"] == "BTCUSDT")
            self.assertAlmostEqual(btc_fill["fee"], btc_fill["notional"] * 10.0 / 1e4, places=5)
            self.assertAlmostEqual(btc_fill["slippage"], btc_fill["notional"] * 2.0 / 1e4, places=5)

            # Mark-to-market after price move
            p1 = {"BTCUSDT": 66000.0, "ETHUSDT": 2700.0}
            eq1 = broker.mark_to_market(p1, ts_ms=ts0 + 3600_000)
            expected_eq1 = (
                broker.cash
                + broker.spot["BTCUSDT"]["qty"] * p1["BTCUSDT"]
                + broker.spot["ETHUSDT"]["qty"] * p1["ETHUSDT"]
            )
            self.assertAlmostEqual(eq1, expected_eq1, places=8)

            # Partial sell of BTC (from ~43% down to 15%) deducts sell fee + slippage and realizes PnL
            fees_before = broker.total_fees
            slip_before = broker.total_slippage
            sell_fills = broker.rebalance(
                {"btc": 0.15, "eth": 0.30, "carry": 0.0, "cash": 0.55},
                p1,
                ts_ms=ts0 + 7200_000,
                reason="Trim BTC",
            )
            self.assertTrue(any(f["symbol"] == "BTCUSDT" and f["side"] == "SELL" for f in sell_fills))
            self.assertGreater(broker.total_fees, fees_before)
            self.assertGreater(broker.total_slippage, slip_before)
            self.assertGreater(broker.spot["BTCUSDT"]["realized_pnl"], 0.0)

            manual_eq_after = (
                broker.cash
                + broker.spot["BTCUSDT"]["qty"] * p1["BTCUSDT"]
                + broker.spot["ETHUSDT"]["qty"] * p1["ETHUSDT"]
            )
            self.assertAlmostEqual(manual_eq_after, broker.compute_equity(), places=8)

            # Verify trades.jsonl persistence matches fills_count
            trade_lines = [
                json.loads(line)
                for line in (Path(tmp) / "trades.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(trade_lines), broker.fills_count)

    def test_restart_reload_consistency_and_funding_accrual(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yote-broker-reload-") as tmp:
            prices = {"BTCUSDT": 60000.0, "ETHUSDT": 3000.0}
            t0 = 1_710_000_000_000  # aligned timestamp
            b1 = PaperBroker(
                state_dir=tmp,
                mode="synthetic",
                starting_capital=2000.0,
                active_profile="growth",
                allow_carry=True,
            )
            b1.rebalance(
                {"btc": 0.30, "eth": 0.20, "carry": 0.40, "cash": 0.10},
                prices,
                ts_ms=t0,
                reason="Open Spot+Carry",
            )
            # Initialize funding bucket, then advance 1 full 8h settlement period
            b1.accrue_funding({"BTCUSDT": 0.0002, "ETHUSDT": 0.0002}, prices, ts_ms=t0)
            carry_before = b1.carry["BTCUSDT"] + b1.carry["ETHUSDT"]
            credit = b1.accrue_funding(
                {"BTCUSDT": 0.0002, "ETHUSDT": 0.0002}, prices, ts_ms=t0 + EIGHT_HOURS_MS
            )
            expected_credit = carry_before * CARRY_ALLOC_PER_LEG * 0.0002
            self.assertAlmostEqual(credit, expected_credit, places=8)
            self.assertAlmostEqual(
                b1.carry["BTCUSDT"] + b1.carry["ETHUSDT"], carry_before + credit, places=8
            )
            b1.save()

            # Simulate process restart by loading a fresh PaperBroker from the same directory
            b2 = PaperBroker(state_dir=tmp, mode="synthetic")
            self.assertEqual(b2.active_profile, "growth")
            self.assertTrue(b2.allow_carry)
            self.assertAlmostEqual(b2.starting_capital, b1.starting_capital, places=4)
            self.assertAlmostEqual(b2.cash, b1.cash, places=4)
            self.assertAlmostEqual(b2.compute_equity(), b1.compute_equity(), places=4)
            self.assertAlmostEqual(b2.total_fees, b1.total_fees, places=6)
            self.assertAlmostEqual(b2.total_slippage, b1.total_slippage, places=6)
            self.assertAlmostEqual(b2.accrued_funding_usdt, b1.accrued_funding_usdt, places=4)
            self.assertEqual(b2.fills_count, b1.fills_count)
            for sym in ("BTCUSDT", "ETHUSDT"):
                self.assertAlmostEqual(b2.spot[sym]["qty"], b1.spot[sym]["qty"], places=8)
                self.assertAlmostEqual(b2.carry[sym], b1.carry[sym], places=4)

    def test_flatten_profile_switch_and_reset_capital(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yote-broker-ctrl-") as tmp:
            prices = {"BTCUSDT": 62000.0, "ETHUSDT": 3100.0}
            ts = 1_710_100_000_000
            broker = PaperBroker(
                state_dir=tmp, mode="synthetic", starting_capital=1500.0, allow_carry=True
            )
            broker.rebalance(
                {"btc": 0.35, "eth": 0.25, "carry": 0.20, "cash": 0.20}, prices, ts_ms=ts
            )
            self.assertGreater(broker.spot["BTCUSDT"]["qty"], 0.0)
            self.assertGreater(broker.carry["BTCUSDT"] + broker.carry["ETHUSDT"], 0.0)

            # Flatten to 100% cash
            flat_fills = broker.flatten(prices, ts_ms=ts + 60_000, reason="Test Flatten")
            self.assertGreaterEqual(len(flat_fills), 3)
            self.assertEqual(broker.spot["BTCUSDT"]["qty"], 0.0)
            self.assertEqual(broker.spot["ETHUSDT"]["qty"], 0.0)
            self.assertEqual(broker.carry["BTCUSDT"], 0.0)
            self.assertEqual(broker.carry["ETHUSDT"], 0.0)
            self.assertTrue(broker.paused)
            self.assertAlmostEqual(broker.cash, broker.compute_equity(), places=8)
            self.assertAlmostEqual(broker.actual_weights["cash"], 1.0, places=6)

            # Profile switch & resume via control.json + poll_control
            ctrl_path = Path(tmp) / "control.json"
            ctrl_path.write_text(
                json.dumps(
                    {
                        "seq": 1,
                        "command_id": "cmd-prof-1",
                        "action": "profile",
                        "value": "conservative",
                        "desired": {"active_profile": "conservative", "allow_carry": False},
                    }
                ),
                encoding="utf-8",
            )
            res1 = broker.poll_control(prices, ts_ms=ts + 120_000)
            self.assertTrue(res1.needs_reeval)
            self.assertEqual(broker.active_profile, "conservative")
            self.assertFalse(broker.allow_carry)

            # Reset capital via control.json ("capital" action -> resets to 2500.0, clears trades)
            ctrl_path.write_text(
                json.dumps(
                    {
                        "seq": 2,
                        "command_id": "cmd-cap-2",
                        "action": "capital",
                        "value": 2500.0,
                        "desired": {"active_profile": "conservative", "allow_carry": False, "starting_capital": 2500.0},
                    }
                ),
                encoding="utf-8",
            )
            broker.poll_control(prices, ts_ms=ts + 180_000)
            self.assertAlmostEqual(broker.starting_capital, 2500.0, places=6)
            self.assertAlmostEqual(broker.cash, 2500.0, places=6)
            self.assertAlmostEqual(broker.compute_equity(), 2500.0, places=6)
            self.assertEqual(broker.fills_count, 0)
            self.assertEqual((Path(tmp) / "trades.jsonl").read_text(encoding="utf-8").strip(), "")

            # Explicit broker.reset() unpauses and sets new capital cleanly
            broker.reset(prices, ts_ms=ts + 240_000, starting_capital=641.25, unpause=True)
            self.assertAlmostEqual(broker.starting_capital, 641.25, places=6)
            self.assertAlmostEqual(broker.cash, 641.25, places=6)
            self.assertFalse(broker.paused)
            self.assertFalse(broker.killed)


class TestBacktestAccountingParity(unittest.TestCase):
    """Real study-data backtest accounting parity, cost dominance, and benchmark verification."""

    @classmethod
    def setUpClass(cls) -> None:
        required = [
            STUDY_DIR / "BTCUSDT.summary.npz",
            STUDY_DIR / "ETHUSDT.summary.npz",
            STUDY_DIR / "BTCUSDT.price.npy",
            STUDY_DIR / "ETHUSDT.price.npy",
        ]
        if not all(p.exists() for p in required):
            raise unittest.SkipTest("work/study/ dataset not present")
        cls.ds = StudyDataset(STUDY_DIR)

    def test_backtest_metrics_finite_and_stress_costs_lower_or_equal(self) -> None:
        base = simulate_portfolio(
            self.ds,
            profile="balanced",
            start_date="2024-01-01",
            end_date="2025-01-01",
            capital=1000.0,
            allow_carry=False,
            stress=False,
            include_curve=True,
        )
        stress = simulate_portfolio(
            self.ds,
            profile="balanced",
            start_date="2024-01-01",
            end_date="2025-01-01",
            capital=1000.0,
            allow_carry=False,
            stress=True,
            include_curve=False,
        )

        # Finite metrics check
        for key in (
            "ending_equity",
            "net_return",
            "cagr",
            "max_drawdown",
            "bar_max_drawdown_pct",
            "minute_max_drawdown_pct",
            "sharpe",
            "sortino",
            "calmar",
            "total_fees",
            "total_slippage",
            "benchmark_ending_equity",
        ):
            self.assertTrue(math.isfinite(float(base[key])), f"base[{key!r}] not finite")
            self.assertTrue(math.isfinite(float(stress[key])), f"stress[{key!r}] not finite")

        self.assertGreater(base["ending_equity"], 0.0)
        self.assertGreater(base["trades_count"], 0)
        self.assertGreaterEqual(base["max_drawdown_pct"], base["bar_max_drawdown_pct"] - 1e-6)
        self.assertGreaterEqual(base["max_drawdown_pct"], base["minute_max_drawdown_pct"] - 1e-6)
        self.assertLessEqual(base["avg_spot_exposure_pct"] + base["avg_carry_exposure_pct"], 100.0 + 1e-6)
        self.assertGreater(len(base["equity_curve"]), 300)
        self.assertAlmostEqual(base["equity_curve"][-1]["equity"], base["ending_equity"], places=2)

        # Stress costs (higher fees, slippage, lag) produce <= ending equity than base costs
        self.assertLessEqual(stress["ending_equity"], base["ending_equity"])

    def test_buy_and_hold_benchmark_matches_manual_calculation(self) -> None:
        capital = 1000.0
        start_date = "2024-01-01"
        end_date = "2025-01-01"
        start = self.ds.bar_index(start_date)
        end = self.ds.bar_index(end_date)
        cm = CostModel.base()

        bench = simulate_benchmark_50_50(self.ds, start, end, capital=capital, cost=cm)
        op_all, _, last_all = self.ds.prices_for_lag(cm.lag_minutes)
        op = op_all[start:end]
        last = last_all[start:end]

        # Manual 50/50 BTC/ETH Buy & Hold calculation matching exact entry/exit price & costs
        valid_entry = np.flatnonzero(np.isfinite(op).all(axis=1) & (op > 0.0).all(axis=1))
        self.assertGreater(len(valid_entry), 0)
        i0 = int(valid_entry[0])
        per_asset = capital / 2.0
        manual_end = 0.0
        for j in (0, 1):
            qty_j = per_asset / (op[i0, j] * (1.0 + cm.slippage) * (1.0 + cm.spot_fee))
            manual_end += qty_j * last[-1, j] * (1.0 - cm.slippage) * (1.0 - cm.spot_fee)

        self.assertAlmostEqual(float(bench["equity"][-1]), float(manual_end), places=6)

        # Verify parity with simulate_portfolio()'s reported benchmark_ending_equity
        sim = simulate_portfolio(
            self.ds,
            profile="balanced",
            start_date=start_date,
            end_date=end_date,
            capital=capital,
            allow_carry=False,
            stress=False,
            include_curve=False,
        )
        self.assertAlmostEqual(sim["benchmark_ending_equity"], round(float(manual_end), 2), places=2)

    def test_verify_signal_causality_helper_passes_bit_exact(self) -> None:
        res = verify_signal_causality(self.ds, profile="balanced")
        self.assertTrue(res["passed"])
        self.assertEqual(res["max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
