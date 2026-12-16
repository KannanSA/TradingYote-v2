"use client";
import { useState, useEffect, useCallback, useRef } from "react";
import {
  Activity,
  Briefcase,
  FlaskConical,
  LoaderCircle,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";

type ProfileId = "conservative" | "balanced" | "growth";

type AssetPosition = {
  symbol?: string;
  qty?: number;
  price?: number;
  notional?: number;
  avg_entry?: number;
  unrealized_pnl?: number;
  realized_pnl?: number;
};

type CarryPosition = {
  symbol?: string;
  notional?: number;
  funding_rate_8h_bps?: number;
  annualized_yield_pct?: number;
  accrued_funding_usdt?: number;
  active?: boolean;
};

type Weights = {
  btc?: number;
  eth?: number;
  carry?: number;
  cash?: number;
};

type RegimeInfo = {
  label?: string;
  trend_score?: number;
  vol_annualized?: number;
  vol_regime?: string;
  dd_scale?: number;
  qwen_btc_score?: number;
  qwen_eth_score?: number;
  qwen_multiplier?: number;
  qwen_state?: string;
};

type TrendSleeve = {
  name?: string;
  btc_signal?: number;
  eth_signal?: number;
  target_btc_w?: number;
  target_eth_w?: number;
  status?: string;
  reason?: string;
};

type RotationSleeve = {
  name?: string;
  btc_signal?: number;
  eth_signal?: number;
  leader?: string;
  score?: number;
  target_btc_w?: number;
  target_eth_w?: number;
  status?: string;
  reason?: string;
};

type PullbackSleeve = {
  name?: string;
  btc_signal?: number;
  eth_signal?: number;
  target_btc_w?: number;
  target_eth_w?: number;
  status?: string;
  reason?: string;
};

type CarrySleeve = {
  name?: string;
  btc_funding_8h_bps?: number;
  eth_funding_8h_bps?: number;
  annualized_apr_pct?: number;
  target_carry_w?: number;
  status?: string;
  reason?: string;
};

type RiskOverlaySleeve = {
  name?: string;
  target_vol_pct?: number;
  realized_vol_pct?: number;
  vol_scalar?: number;
  dd_scalar?: number;
  gross_cap?: number;
  brake_state?: string;
  status?: string;
  reason?: string;
};

type PortfolioState = {
  schema_version?: number;
  bot_status?: string;
  mode?: string;
  market_source?: string;
  active_profile?: ProfileId;
  allow_carry?: boolean;
  use_qwen?: boolean;
  paused?: boolean;
  killed?: boolean;
  starting_capital?: number;
  equity?: number;
  cash?: number;
  pnl_usdt?: number;
  pnl_pct?: number;
  peak_equity?: number;
  drawdown_pct?: number;
  max_drawdown_pct?: number;
  total_fees?: number;
  total_slippage?: number;
  fills_count?: number;
  benchmark_start_btc?: number;
  benchmark_buy_hold_pct?: number;
  regime?: RegimeInfo;
  positions?: {
    BTC?: AssetPosition;
    ETH?: AssetPosition;
    CARRY?: CarryPosition;
  };
  target_weights?: Weights;
  actual_weights?: Weights;
  sleeves?: {
    trend?: TrendSleeve;
    momentum_rotation?: RotationSleeve;
    rotation?: RotationSleeve;
    rebound?: PullbackSleeve;
    pullback?: PullbackSleeve;
    pullback_rebound?: PullbackSleeve;
    carry?: CarrySleeve;
    risk_overlay?: RiskOverlaySleeve;
  };
  last_command_id?: string;
  last_bar_ts?: number;
  started_at?: number;
  updated_at?: number;
  bot_pid?: number;
};

type TradeRow = {
  id: string;
  ts: number;
  symbol: string;
  side: string;
  qty: number;
  price: number;
  notional?: number;
  fee: number;
  slippage?: number;
  sleeve?: string;
  reason?: string;
  equity_after?: number;
};

type EquitySeriesPoint = {
  ts: number;
  equity: number;
  benchmark_equity?: number;
  btc_w?: number;
  eth_w?: number;
  carry_w?: number;
  cash_w?: number;
  dd?: number;
};

type YearlyRow = {
  year: number;
  strategy_pct: number;
  btc_pct?: number;
  benchmark_pct?: number;
  bh_pct?: number;
  max_dd_pct?: number;
  sharpe?: number;
};

type WalkForwardWindow = {
  label: string;
  start?: string;
  end?: string;
  cagr_pct?: number;
  bh_cagr_pct?: number;
  benchmark_cagr_pct?: number;
  sharpe?: number;
  max_dd_pct?: number;
  max_drawdown_pct?: number;
  bh_max_dd_pct?: number;
  stress_cagr_pct?: number;
  stress_sharpe?: number;
  positive_years?: string | number;
  total_years?: number;
};

type WalkForwardFold = {
  fold: number;
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  oos_return_pct: number;
  oos_sharpe: number;
  oos_max_dd_pct: number;
  btc_return_pct?: number;
  benchmark_return_pct?: number;
};

type CurvePoint = {
  date: string;
  equity: number;
  benchmark?: number;
  dd?: number;
};

type ProfileSummary = {
  cagr_pct?: number;
  sharpe?: number;
  max_drawdown_pct?: number;
  ending_equity?: number;
  total_return_pct?: number;
};

type WalkForwardReport = {
  schema_version?: number;
  generated_at?: number;
  data_range?: {
    start?: string;
    end?: string;
    bars?: number;
    timeframe?: string;
  };
  config?: {
    profile?: ProfileId;
    capital?: number;
    allow_carry?: boolean;
    stress_costs?: boolean;
    fee_bps?: number;
    slippage_bps?: number;
    start_date?: string;
  };
  summary?: {
    ending_equity?: number;
    total_return_pct?: number;
    cagr_pct?: number;
    sharpe?: number;
    sortino?: number;
    calmar?: number;
    max_drawdown_pct?: number;
    annualized_vol_pct?: number;
    win_rate_monthly_pct?: number;
    profit_factor?: number;
    turnover_annual?: number;
    total_fees_usdt?: number;
    total_slippage_usdt?: number;
    time_in_market_pct?: number;
  };
  benchmark?: {
    name?: string;
    ending_equity?: number;
    total_return_pct?: number;
    cagr_pct?: number;
    sharpe?: number;
    max_drawdown_pct?: number;
  };
  stress_summary?: {
    fee_bps?: number;
    slippage_bps?: number;
    cagr_pct?: number;
    sharpe?: number;
    max_drawdown_pct?: number;
    ending_equity?: number;
    total_return_pct?: number;
  };
  profiles?: Partial<Record<ProfileId, ProfileSummary>>;
  windows?: WalkForwardWindow[];
  yearly?: YearlyRow[];
  walkforward_folds?: WalkForwardFold[];
  equity_curve?: CurvePoint[];
};

type PortfolioSnapshot = {
  state: PortfolioState;
  bot_alive?: boolean;
  trades?: TradeRow[];
  equity_series?: EquitySeriesPoint[];
  walkforward?: WalkForwardReport | null;
  simulating?: boolean;
  error?: string;
};

const PROFILES: { id: ProfileId; label: string; hint: string }[] = [
  { id: "conservative", label: "Conservative", hint: "Low vol · tighter brake" },
  { id: "balanced", label: "Balanced", hint: "Risk-adjusted core" },
  { id: "growth", label: "Growth", hint: "Higher target vol" },
];

const CAPITAL_PRESETS = [
  { label: "£500 ($641.25)", value: 641.25 },
  { label: "$2,500", value: 2500 },
  { label: "$10,000", value: 10000 },
];

const START_DATES = [
  { value: "2020-01-01", label: "2020-01-01 (Full cycle)" },
  { value: "2022-01-01", label: "2022-01-01 (Bear → Bull)" },
  { value: "2025-01-01", label: "2025-01-01 (Recent OOS)" },
  { value: "2018-07-01", label: "2018-07-01 (All history)" },
];

const num = (v: unknown, fallback = 0): number => {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : fallback;
};

const usd = (v: unknown, decimals = 2): string => {
  const n = num(v, 0);
  return n.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
};

const signedUsd = (v: unknown): string => {
  const n = num(v, 0);
  return (n >= 0 ? "+" : "-") + usd(Math.abs(n));
};

const pct = (v: unknown, digits = 2): string =>
  num(v, 0).toFixed(digits) + "%";

const signedPct = (v: unknown, digits = 2): string => {
  const n = num(v, 0);
  return (n >= 0 ? "+" : "") + n.toFixed(digits) + "%";
};

const qtyFmt = (v: unknown): string =>
  num(v, 0).toLocaleString("en-US", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 5,
  });

const utcShort = (ts?: number): string => {
  if (!ts || !Number.isFinite(ts)) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toISOString().slice(5, 16).replace("T", " ");
};

const utcTime = (ts?: number): string => {
  if (!ts || !Number.isFinite(ts)) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toISOString().slice(11, 19);
};

const titleCase = (s?: string): string => {
  if (!s) return "—";
  return s
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
};

function marketLabel(source?: string, status?: string, alive?: boolean): string {
  if (
    !alive &&
    (!status ||
      status === "offline" ||
      status === "idle" ||
      status === "standby")
  )
    return "Standby";
  if (source === "live_binance") return "Live Binance 4h";
  if (source === "local_replay") return "Local Replay";
  if (source === "synthetic") return "Synthetic";
  return "Standby";
}

type RawAny = Record<string, unknown>;

function normalizeSimReport(raw: unknown): WalkForwardReport | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as RawAny;
  // Already in normalized summary/yearly shape
  if (r.summary && typeof r.summary === "object") {
    return r as WalkForwardReport;
  }
  if (r.ending_equity === undefined && r.cagr_pct === undefined) {
    return r as WalkForwardReport;
  }
  const cal = Array.isArray(r.calendar_years) ? (r.calendar_years as RawAny[]) : [];
  const yearly: YearlyRow[] = cal.map((y) => ({
    year: Number(y.year),
    strategy_pct: Number(y.strategy_return_pct ?? y.strategy_pct ?? 0),
    benchmark_pct: Number(y.benchmark_return_pct ?? y.benchmark_pct ?? 0),
    max_dd_pct: -Math.abs(Number(y.max_drawdown_pct ?? y.max_dd_pct ?? 0)),
    sharpe: typeof y.sharpe === "number" ? y.sharpe : undefined,
  }));
  const rawCurve = Array.isArray(r.equity_curve) ? (r.equity_curve as RawAny[]) : [];
  const equity_curve: CurvePoint[] = rawCurve.map((pt) => ({
    date: String(pt.date ?? ""),
    equity: Number(pt.equity ?? 0),
    benchmark: pt.benchmark !== undefined ? Number(pt.benchmark) : undefined,
    dd:
      pt.dd !== undefined
        ? Number(pt.dd)
        : pt.drawdown_pct !== undefined
          ? -Math.abs(Number(pt.drawdown_pct))
          : undefined,
  }));
  const maxDd = Number(r.max_drawdown_pct ?? 0);
  const bhDd = Number(r.benchmark_max_drawdown_pct ?? 0);
  return {
    data_range: {
      start: typeof r.start_date === "string" ? r.start_date : undefined,
      end: typeof r.end_date === "string" ? r.end_date : undefined,
      bars: typeof r.bars === "number" ? r.bars : undefined,
      timeframe: "4h",
    },
    summary: {
      ending_equity: Number(r.ending_equity ?? 0),
      total_return_pct: Number(r.total_return_pct ?? r.net_return_pct ?? 0),
      cagr_pct: Number(r.cagr_pct ?? 0),
      sharpe: Number(r.sharpe ?? 0),
      sortino: Number(r.sortino ?? 0),
      calmar: Number(r.calmar ?? 0),
      max_drawdown_pct: -Math.abs(maxDd),
      total_fees_usdt: Number(r.total_fees ?? 0),
      total_slippage_usdt: Number(r.total_slippage ?? 0),
    },
    benchmark: {
      name: "50/50 Buy & Hold",
      ending_equity: Number(r.benchmark_ending_equity ?? 0),
      total_return_pct: Number(
        r.benchmark_total_return_pct ?? r.benchmark_net_return_pct ?? 0,
      ),
      cagr_pct: Number(r.benchmark_cagr_pct ?? 0),
      max_drawdown_pct: -Math.abs(bhDd),
    },
    yearly,
    equity_curve,
  };
}

function normalizeWalkForwardSuite(
  raw: unknown,
  activeProfile: ProfileId,
  allowCarry: boolean,
): WalkForwardReport | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as RawAny;
  const rawProfiles = r.profiles as Record<string, RawAny> | undefined;
  const variantKey = allowCarry ? "spot_plus_carry" : "spot_only";

  // Check if this is backtest.py's nested suite format (profiles[pid].variants)
  const firstProf = rawProfiles?.[activeProfile] ?? rawProfiles?.balanced;
  if (!firstProf || !firstProf.variants || typeof firstProf.variants !== "object") {
    return normalizeSimReport(raw);
  }

  const profileSummaries: Partial<Record<ProfileId, ProfileSummary>> = {};
  for (const pid of ["conservative", "balanced", "growth"] as ProfileId[]) {
    const pObj = rawProfiles?.[pid] as RawAny | undefined;
    const vObj = (pObj?.variants as RawAny | undefined)?.[variantKey] as RawAny | undefined;
    const primary = (vObj?.["2020_2026"] as RawAny | undefined)?.base as RawAny | undefined;
    if (primary) {
      profileSummaries[pid] = {
        cagr_pct: Number(primary.cagr_pct ?? 0),
        sharpe: Number(primary.sharpe ?? 0),
        max_drawdown_pct: -Math.abs(Number(primary.max_drawdown_pct ?? 0)),
        ending_equity: Number(primary.ending_equity ?? 0),
        total_return_pct: Number(
          primary.total_return_pct ?? primary.net_return_pct ?? 0,
        ),
      };
    }
  }

  const activeVariants = (firstProf.variants as RawAny)[variantKey] as Record<string, RawAny> | undefined;
  const windowDefs: { key: string; label: string }[] = [
    { key: "2020_2026", label: "2020–2026" },
    { key: "2018_2026", label: "2018–2026" },
    { key: "2022_2026", label: "2022–2026" },
    { key: "2025_2026", label: "2025–2026" },
  ];
  const windows: WalkForwardWindow[] = [];
  for (const wDef of windowDefs) {
    const entry = activeVariants?.[wDef.key] as RawAny | undefined;
    const base = entry?.base as RawAny | undefined;
    const stress = entry?.stress as RawAny | undefined;
    if (!base) continue;
    windows.push({
      label: wDef.label,
      cagr_pct: Number(base.cagr_pct ?? 0),
      benchmark_cagr_pct: Number(base.benchmark_cagr_pct ?? 0),
      max_drawdown_pct: -Math.abs(Number(base.max_drawdown_pct ?? 0)),
      sharpe: Number(base.sharpe ?? 0),
      stress_cagr_pct: stress ? Number(stress.cagr_pct ?? 0) : undefined,
      stress_sharpe: stress ? Number(stress.sharpe ?? 0) : undefined,
      positive_years:
        typeof base.positive_years === "number" ? base.positive_years : undefined,
      total_years:
        typeof base.total_years === "number" ? base.total_years : undefined,
    });
  }

  const primaryBase = (activeVariants?.["2020_2026"] as RawAny | undefined)?.base;
  const primaryStress = (activeVariants?.["2020_2026"] as RawAny | undefined)?.stress as RawAny | undefined;
  const normalizedBase = normalizeSimReport(primaryBase) ?? {};

  return {
    ...normalizedBase,
    data_range: { start: "2018-07-01", end: "2026-12-15", timeframe: "4h" },
    profiles: profileSummaries,
    windows,
    stress_summary: primaryStress
      ? {
          cagr_pct: Number(primaryStress.cagr_pct ?? 0),
          sharpe: Number(primaryStress.sharpe ?? 0),
          max_drawdown_pct: -Math.abs(Number(primaryStress.max_drawdown_pct ?? 0)),
          ending_equity: Number(primaryStress.ending_equity ?? 0),
          total_return_pct: Number(
            primaryStress.total_return_pct ?? primaryStress.net_return_pct ?? 0,
          ),
        }
      : undefined,
  };
}

function deriveHorizonRows(wf: WalkForwardReport): {
  label: string;
  cagr: string;
  bhCagr: string;
  maxDd: string;
  sharpe: string;
  stress: string;
  posYears: string;
}[] {
  if (wf.windows && wf.windows.length > 0) {
    return wf.windows.map((w) => {
      const dd = w.max_dd_pct ?? w.max_drawdown_pct;
      const bh = w.bh_cagr_pct ?? w.benchmark_cagr_pct;
      const pos =
        typeof w.positive_years === "string"
          ? w.positive_years
          : typeof w.positive_years === "number" && w.total_years
            ? `${w.positive_years}/${w.total_years}`
            : "—";
      return {
        label: w.label,
        cagr: w.cagr_pct !== undefined ? signedPct(w.cagr_pct, 1) : "—",
        bhCagr: bh !== undefined ? signedPct(bh, 1) : "—",
        maxDd: dd !== undefined ? pct(dd, 1) : "—",
        sharpe: w.sharpe !== undefined ? num(w.sharpe).toFixed(2) : "—",
        stress:
          w.stress_cagr_pct !== undefined
            ? `${signedPct(w.stress_cagr_pct, 1)}${
                w.stress_sharpe !== undefined
                  ? ` · ${num(w.stress_sharpe).toFixed(2)}`
                  : ""
              }`
            : "—",
        posYears: pos,
      };
    });
  }

  const rows: {
    label: string;
    cagr: string;
    bhCagr: string;
    maxDd: string;
    sharpe: string;
    stress: string;
    posYears: string;
  }[] = [];

  const yearly = wf.yearly ?? [];
  const curve = wf.equity_curve ?? [];

  const sliceMaxDd = (startYear: number): number | undefined => {
    const pts = curve.filter((c) => Number(c.date.slice(0, 4)) >= startYear);
    if (pts.length < 2) return undefined;
    let peak = pts[0].equity;
    let worst = 0;
    for (const p of pts) {
      if (p.equity > peak) peak = p.equity;
      if (peak > 0) {
        const dd = ((p.equity - peak) / peak) * 100;
        if (dd < worst) worst = dd;
      }
    }
    return worst;
  };

  const horizons = [
    { label: "2020–2026", startYear: 2020 },
    { label: "2022–2026", startYear: 2022 },
    { label: "2025–2026", startYear: 2025 },
  ];

  for (const h of horizons) {
    const sub = yearly.filter((y) => y.year >= h.startYear);
    if (!sub.length) continue;
    const n = sub.length;
    const stratMult = sub.reduce(
      (acc, y) => acc * (1 + num(y.strategy_pct) / 100),
      1,
    );
    const bhMult = sub.reduce(
      (acc, y) =>
        acc * (1 + num(y.benchmark_pct ?? y.bh_pct ?? y.btc_pct) / 100),
      1,
    );
    const cagrVal = (Math.pow(Math.max(stratMult, 0.0001), 1 / n) - 1) * 100;
    const bhCagrVal = (Math.pow(Math.max(bhMult, 0.0001), 1 / n) - 1) * 100;
    const ddFromCurve = sliceMaxDd(h.startYear);
    const ddFromYears = Math.min(...sub.map((y) => num(y.max_dd_pct, 0)));
    const maxDdVal = ddFromCurve ?? ddFromYears;
    const sharpes = sub
      .map((y) => y.sharpe)
      .filter((s): s is number => typeof s === "number" && Number.isFinite(s));
    const avgSharpe = sharpes.length
      ? sharpes.reduce((a, b) => a + b, 0) / sharpes.length
      : undefined;
    const posCount = sub.filter((y) => num(y.strategy_pct) > 0).length;

    rows.push({
      label: h.label,
      cagr: signedPct(cagrVal, 1),
      bhCagr: signedPct(bhCagrVal, 1),
      maxDd: pct(maxDdVal, 1),
      sharpe: avgSharpe !== undefined ? avgSharpe.toFixed(2) : "—",
      stress:
        wf.stress_summary?.cagr_pct !== undefined && h.startYear === 2020
          ? `${signedPct(wf.stress_summary.cagr_pct, 1)} · ${num(wf.stress_summary.sharpe).toFixed(2)}`
          : "—",
      posYears: `${posCount}/${n}`,
    });
  }

  if (wf.summary) {
    const posTotal = yearly.length
      ? `${yearly.filter((y) => num(y.strategy_pct) > 0).length}/${yearly.length}`
      : "—";
    const startLbl = wf.data_range?.start?.slice(0, 4) || "2018";
    const endLbl = wf.data_range?.end?.slice(0, 4) || "2026";
    rows.unshift({
      label: `${startLbl}–${endLbl} Base`,
      cagr:
        wf.summary.cagr_pct !== undefined
          ? signedPct(wf.summary.cagr_pct, 1)
          : "—",
      bhCagr:
        wf.benchmark?.cagr_pct !== undefined
          ? signedPct(wf.benchmark.cagr_pct, 1)
          : "—",
      maxDd:
        wf.summary.max_drawdown_pct !== undefined
          ? pct(wf.summary.max_drawdown_pct, 1)
          : "—",
      sharpe:
        wf.summary.sharpe !== undefined
          ? num(wf.summary.sharpe).toFixed(2)
          : "—",
      stress:
        wf.stress_summary?.cagr_pct !== undefined
          ? `${signedPct(wf.stress_summary.cagr_pct, 1)} · ${num(wf.stress_summary.sharpe).toFixed(2)}`
          : "—",
      posYears: posTotal,
    });
  }

  return rows;
}

function EquityCurveChart({
  points,
  benchmarkName,
}: {
  points: CurvePoint[];
  benchmarkName: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [scaleMode, setScaleMode] = useState<"auto" | "log" | "linear">("auto");

  if (points.length < 2) {
    return (
      <div className="empty pf-chart-empty">
        Equity curve appears after simulation or first bar
      </div>
    );
  }

  const W = 540;
  const H = 156;
  const padTop = 14;
  const padBot = 16;
  const innerH = H - padTop - padBot;

  const stratVals = points.map((p) => num(p.equity));
  const benchVals = points
    .map((p) => (p.benchmark !== undefined ? num(p.benchmark) : null))
    .filter((v): v is number => v !== null && v > 0);
  const allVals = [...stratVals, ...benchVals];

  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const canLog = minV > 0 && maxV / minV > 1.25;
  const useLog =
    canLog && (scaleMode === "log" || (scaleMode === "auto" && maxV / minV > 3.5));
  const mapV = (v: number) => (useLog ? Math.log(Math.max(v, 1e-6)) : v);
  const loM = mapV(minV);
  const hiM = mapV(maxV);
  const span = Math.max(hiM - loM, 1e-6);

  const xAt = (i: number) => (W * i) / (points.length - 1);
  const yAt = (v: number) =>
    maxV === minV ? H / 2 : padTop + innerH - ((mapV(v) - loM) / span) * innerH;

  const stratLine = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(num(p.equity)).toFixed(1)}`)
    .join(" ");
  const stratArea = `${stratLine} L${W},${H - padBot} L0,${H - padBot} Z`;

  const hasBench = points.every(
    (p) => typeof p.benchmark === "number" && Number.isFinite(p.benchmark),
  );
  const benchLine = hasBench
    ? points
        .map(
          (p, i) =>
            `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(num(p.benchmark)).toFixed(1)}`,
        )
        .join(" ")
    : "";

  const idx = hoverIdx ?? points.length - 1;
  const pt = points[Math.max(0, Math.min(idx, points.length - 1))];
  const startEq = Math.max(num(points[0].equity, 1), 1e-6);
  const stratRet = ((num(pt.equity) - startEq) / startEq) * 100;
  const hx = xAt(idx);
  const hy = yAt(num(pt.equity));
  const by = hasBench ? yAt(num(pt.benchmark)) : null;

  return (
    <div className="pf-chart">
      <div className="pf-chart-legend">
        <span>
          <i className="pf-dot-strat" /> Strategy{" "}
          <b>{usd(pt.equity, 0)}</b>{" "}
          <em className={stratRet >= 0 ? "green" : "red"}>
            ({signedPct(stratRet, 1)})
          </em>
        </span>
        {hasBench && (
          <span>
            <i className="pf-dot-bench" /> {benchmarkName}{" "}
            <b>{usd(pt.benchmark, 0)}</b>
          </span>
        )}
        {canLog && (
          <button
            type="button"
            className="pf-scale-btn"
            onClick={() => setScaleMode(useLog ? "linear" : "log")}
          >
            {useLog ? "Log scale" : "Linear scale"}
          </button>
        )}
      </div>
      <div className="plot pf-plot">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          onPointerMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            if (!rect.width) return;
            const frac = Math.max(
              0,
              Math.min(1, (e.clientX - rect.left) / rect.width),
            );
            setHoverIdx(Math.round(frac * (points.length - 1)));
          }}
          onPointerLeave={() => setHoverIdx(null)}
        >
          <defs>
            <linearGradient id="pfStratFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ff3866" stopOpacity="0.30" />
              <stop offset="100%" stopColor="#ff3866" stopOpacity="0" />
            </linearGradient>
          </defs>
          {[0.25, 0.5, 0.75].map((g) => (
            <line
              key={g}
              x1="0"
              x2={W}
              y1={(padTop + innerH * g).toFixed(1)}
              y2={(padTop + innerH * g).toFixed(1)}
              stroke="#ffffff12"
              strokeWidth="1"
            />
          ))}
          <path d={stratArea} fill="url(#pfStratFill)" />
          {hasBench && (
            <path
              d={benchLine}
              fill="none"
              stroke="#979bb8"
              strokeWidth="1.6"
              strokeDasharray="4 3"
            />
          )}
          <path d={stratLine} fill="none" stroke="#ff688b" strokeWidth="2.2" />
          {hoverIdx !== null && (
            <line
              x1={hx}
              x2={hx}
              y1={padTop}
              y2={H - padBot}
              stroke="#ffffff2e"
              strokeWidth="1"
            />
          )}
          {by !== null && (
            <circle cx={hx} cy={by} r="3" fill="#979bb8" />
          )}
          <circle cx={hx} cy={hy} r="4" fill="#ff688b" stroke="#1e202b" strokeWidth="1.5" />
        </svg>
        {hoverIdx !== null && (
          <b
            className="pf-tooltip"
            style={{
              left: `clamp(88px, ${(hx / W) * 100}%, calc(100% - 88px))`,
            }}
          >
            {pt.date} · {usd(pt.equity, 0)}
            {pt.dd !== undefined ? ` · DD ${pct(pt.dd, 1)}` : ""}
          </b>
        )}
        <div className="axis">
          <span>{points[0].date}</span>
          <span>
            Low {usd(minV, 0)} · High {usd(maxV, 0)}
          </span>
          <span>{points[points.length - 1].date}</span>
        </div>
      </div>
    </div>
  );
}

export default function PortfolioPanel() {
  const [snap, setSnap] = useState<PortfolioSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionBusy, setActionBusy] = useState("");
  const [actionNote, setActionNote] = useState("");
  const [confirmFlatten, setConfirmFlatten] = useState(false);

  // Reset capital form
  const [capitalInput, setCapitalInput] = useState("641.25");

  // What-If Simulator form
  const [simProfile, setSimProfile] = useState<ProfileId>("balanced");
  const [simCapital, setSimCapital] = useState("641.25");
  const [simStartDate, setSimStartDate] = useState("2020-01-01");
  const [simAllowCarry, setSimAllowCarry] = useState(false);
  const [simStressCosts, setSimStressCosts] = useState(false);
  const [simBusy, setSimBusy] = useState(false);
  const [simError, setSimError] = useState("");
  const [customSim, setCustomSim] = useState<WalkForwardReport | null>(null);

  const inFlight = useRef(false);
  const initializedCapital = useRef(false);

  const fetchSnapshot = useCallback(async (silent = false) => {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const res = await fetch("/api/portfolio", { cache: "no-store" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data: PortfolioSnapshot = await res.json();
      setSnap(data);
      if (data.state) {
        window.dispatchEvent(
          new CustomEvent("yote-portfolio-updated", { detail: data.state }),
        );
      }
      setError("");
      if (!initializedCapital.current && data.state?.starting_capital) {
        setCapitalInput(String(data.state.starting_capital));
        setSimCapital(String(data.state.starting_capital));
        if (data.state.active_profile) setSimProfile(data.state.active_profile);
        initializedCapital.current = true;
      }
    } catch {
      if (!silent) {
        setError(
          "Portfolio API unavailable. Ensure the local paper/synthetic gateway is running.",
        );
      }
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchSnapshot(false);
    const id = window.setInterval(() => {
      void fetchSnapshot(true);
    }, 5000);
    return () => window.clearInterval(id);
  }, [fetchSnapshot]);

  useEffect(() => {
    if (!actionNote) return;
    const t = window.setTimeout(() => setActionNote(""), 4000);
    return () => window.clearTimeout(t);
  }, [actionNote]);

  async function postAction(
    action: string,
    value?: string | boolean | number,
    label?: string,
  ) {
    setActionBusy(action);
    setActionNote("");
    try {
      const payload = value === undefined ? { action } : { action, value };
      const res = await fetch("/api/portfolio/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.error || `Action failed (${res.status})`);
      }
      if (body.state) {
        setSnap((prev) => ({
          ...(prev ?? { state: body.state }),
          ...body,
          state: body.state,
        }));
        window.dispatchEvent(
          new CustomEvent("yote-portfolio-updated", { detail: body.state }),
        );
      }
      await fetchSnapshot(true);
      setActionNote(label || `${titleCase(action)} applied`);
      setConfirmFlatten(false);
    } catch (err) {
      setActionNote(
        err instanceof Error ? err.message : "Could not apply portfolio action",
      );
    } finally {
      setActionBusy("");
    }
  }

  async function handleResetCapital(targetCapital?: number) {
    const parsed = targetCapital ?? Number(capitalInput);
    if (!Number.isFinite(parsed) || parsed < 100 || parsed > 1000000) {
      setActionNote(
        "Enter a starting capital between $100 and $1,000,000 USDT.",
      );
      return;
    }
    setCapitalInput(String(parsed));
    setActionBusy("reset");
    setActionNote("");
    try {
      const res = await fetch("/api/portfolio/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "reset", value: parsed }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.error || "Reset failed");
      }
      if (body.state) {
        setSnap((prev) => ({
          ...(prev ?? { state: body.state }),
          ...body,
          state: body.state,
        }));
        window.dispatchEvent(
          new CustomEvent("yote-portfolio-updated", { detail: body.state }),
        );
      }
      await fetchSnapshot(true);
      setActionNote(`Paper portfolio reset to ${usd(parsed)}`);
    } catch (err) {
      setActionNote(
        err instanceof Error ? err.message : "Could not reset capital",
      );
    } finally {
      setActionBusy("");
    }
  }

  async function runSimulation() {
    const cap = Number(simCapital);
    if (!Number.isFinite(cap) || cap < 100 || cap > 1000000) {
      setSimError("Enter a starting capital between $100 and $1,000,000 USDT.");
      return;
    }
    setSimBusy(true);
    setSimError("");
    try {
      const res = await fetch("/api/portfolio/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile: simProfile,
          capital: cap,
          start_date: simStartDate,
          allow_carry: simAllowCarry,
          stress_costs: simStressCosts,
        }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.error || `Simulation failed (${res.status})`);
      }
      const rawReport = body.result ?? body.report ?? body;
      setCustomSim(normalizeSimReport(rawReport));
    } catch (err) {
      setSimError(
        err instanceof Error ? err.message : "Custom backtest failed",
      );
    } finally {
      setSimBusy(false);
    }
  }

  if (loading && !snap) {
    return (
      <div className="portfolio">
        <div className="empty">
          <LoaderCircle size={18} className="pf-spin" /> Loading paper
          portfolio…
        </div>
      </div>
    );
  }

  if (error && !snap) {
    return (
      <div className="portfolio">
        <p className="amber">{error}</p>
        <button
          className="primary neutral"
          onClick={() => void fetchSnapshot(false)}
        >
          <RefreshCw size={15} /> Retry
        </button>
      </div>
    );
  }

  const st = snap?.state ?? {};
  const botAlive = !!snap?.bot_alive;
  const activeProfile: ProfileId =
    st.active_profile === "conservative" ||
    st.active_profile === "balanced" ||
    st.active_profile === "growth"
      ? st.active_profile
      : "balanced";

  const equity = num(st.equity, num(st.starting_capital, 10000));
  const startCap = num(st.starting_capital, 10000);
  const pnlUsdt =
    st.pnl_usdt !== undefined ? num(st.pnl_usdt) : equity - startCap;
  const pnlPct =
    st.pnl_pct !== undefined
      ? num(st.pnl_pct)
      : startCap > 0
        ? (pnlUsdt / startCap) * 100
        : 0;
  const ddPct = num(st.drawdown_pct, 0);
  const maxDdPct = num(st.max_drawdown_pct, 0);
  const bhPct = num(st.benchmark_buy_hold_pct, 0);
  const alphaPct = pnlPct - bhPct;
  const totalFees = num(st.total_fees, 0);
  const totalSlippage = num(st.total_slippage, 0);
  const fillsCount = num(st.fills_count, snap?.trades?.length ?? 0);

  const actualW: Required<Weights> = {
    btc: Math.max(0, num(st.actual_weights?.btc, 0)),
    eth: Math.max(0, num(st.actual_weights?.eth, 0)),
    carry: Math.max(0, num(st.actual_weights?.carry, 0)),
    cash: Math.max(0, num(st.actual_weights?.cash, 1)),
  };
  const actualSum =
    actualW.btc + actualW.eth + actualW.carry + actualW.cash || 1;
  const normActual = {
    btc: (actualW.btc / actualSum) * 100,
    eth: (actualW.eth / actualSum) * 100,
    carry: (actualW.carry / actualSum) * 100,
    cash: (actualW.cash / actualSum) * 100,
  };

  const targetW = {
    btc: num(st.target_weights?.btc, 0) * 100,
    eth: num(st.target_weights?.eth, 0) * 100,
    carry: num(st.target_weights?.carry, 0) * 100,
    cash: num(st.target_weights?.cash, 1) * 100,
  };

  const btcPos = st.positions?.BTC;
  const ethPos = st.positions?.ETH;
  const carryPos = st.positions?.CARRY;
  const cashUsdt = num(st.cash, equity);

  const trendSleeve = st.sleeves?.trend;
  const rotSleeve = st.sleeves?.momentum_rotation ?? st.sleeves?.rotation;
  const pullbackSleeve =
    st.sleeves?.rebound ?? st.sleeves?.pullback ?? st.sleeves?.pullback_rebound;
  const riskSleeve = st.sleeves?.risk_overlay;
  const carrySleeve = st.sleeves?.carry;
  const regime = st.regime;

  const allowCarry = !!st.allow_carry;
  const useQwen = st.use_qwen ?? true;
  const isPaused = !!st.paused || st.bot_status === "paused";
  const mktBadge = marketLabel(st.market_source, st.bot_status, botAlive);

  // Determine which walk-forward/sim report to display for chart & yearly grid
  const wf = normalizeWalkForwardSuite(
    snap?.walkforward ?? null,
    activeProfile,
    allowCarry,
  );
  const activeReport = customSim ?? wf;
  const horizonRows = wf ? deriveHorizonRows(wf) : [];

  const chartPoints: CurvePoint[] = activeReport?.equity_curve?.length
    ? activeReport.equity_curve
    : (snap?.equity_series ?? []).map((e) => ({
        date: utcShort(e.ts),
        equity: e.equity,
        benchmark: e.benchmark_equity,
        dd: e.dd,
      }));

  const benchmarkLabel =
    activeReport?.benchmark?.name || "50/50 Buy & Hold";
  const trades = snap?.trades ?? [];

  // Capital-adjusted APR (40% leg allocation per 100% carry capital) matching Holdings table
  const btcFundingApr =
    carrySleeve?.btc_funding_8h_bps !== undefined
      ? (num(carrySleeve.btc_funding_8h_bps) / 10000) * 3 * 365 * 0.4 * 100
      : carryPos?.annualized_yield_pct;
  const ethFundingApr =
    carrySleeve?.eth_funding_8h_bps !== undefined
      ? (num(carrySleeve.eth_funding_8h_bps) / 10000) * 3 * 365 * 0.4 * 100
      : undefined;

  return (
    <div className="portfolio">
      {/* (a) Live Paper Portfolio Hero */}
      <div className="pf-hero">
        <div className="pf-hero-top">
          <div className="pf-hero-title">
            <Briefcase size={16} />
            <span>Paper Portfolio</span>
          </div>
          <div className="pf-badges">
            <span className="pf-badge pf-badge-profile">
              {titleCase(activeProfile)}
            </span>
            <span
              className={
                "pf-badge " +
                (mktBadge === "Live Binance 4h"
                  ? "pf-badge-live"
                  : mktBadge === "Standby"
                    ? "pf-badge-standby"
                    : "pf-badge-replay")
              }
            >
              <i
                className={
                  botAlive && !isPaused ? "pf-dot on" : "pf-dot"
                }
              />
              {isPaused ? `${mktBadge} · Paused` : mktBadge}
            </span>
          </div>
        </div>

        <div className="pf-hero-main">
          <div>
            <small>Total Equity (USDT)</small>
            <strong className="pf-equity">{usd(equity)}</strong>
          </div>
          <div className="pf-pnl-col">
            <small>Net P&amp;L</small>
            <strong className={pnlUsdt >= 0 ? "green" : "red"}>
              {signedUsd(pnlUsdt)}
            </strong>
            <span className={pnlPct >= 0 ? "green" : "red"}>
              {signedPct(pnlPct)}
            </span>
          </div>
        </div>

        <div className="pf-hero-stats">
          <div className="pf-kpi">
            <small>Max DD</small>
            <strong className={maxDdPct < -10 ? "red" : maxDdPct < 0 ? "amber" : ""}>
              {pct(maxDdPct)}
            </strong>
          </div>
          <div className="pf-kpi">
            <small>vs 50/50 B&amp;H</small>
            <strong className={alphaPct >= 0 ? "green" : "red"}>
              {signedPct(alphaPct)}
            </strong>
          </div>
          <div className="pf-kpi">
            <small>Current DD</small>
            <strong>{pct(ddPct)}</strong>
          </div>
          <div className="pf-kpi">
            <small>Fills · Costs</small>
            <strong>
              {fillsCount} · {usd(totalFees + totalSlippage, 2)}
            </strong>
          </div>
        </div>

        <div className="pf-hero-foot">
          <span>
            Regime: <b>{titleCase(regime?.label || "observing")}</b>
          </span>
          <span>
            {st.updated_at ? `Updated ${utcTime(st.updated_at)} UTC` : "Awaiting sync"}
          </span>
        </div>

        {normActual.cash >= 99 && !isPaused && !st.killed && (
          <div className="pf-status-banner">
            <strong>Capital Preservation Active</strong> · Holding 100% USDT cash
            during {titleCase(regime?.label || "bear_defensive")} (
            {(num(regime?.vol_annualized) * 100).toFixed(0)}% ann. vol).{" "}
            {trendSleeve?.reason
              ? trendSleeve.reason
              : "Auto-enters on confirmed 20d/45d Donchian or Dual-EMA uptrend."}
          </div>
        )}
      </div>

      {/* (b) Allocation & Holdings */}
      <div className="pf-section">
        <div className="pf-sec-head">
          <h3>Allocation &amp; Holdings</h3>
          <small>Actual vs Target</small>
        </div>

        <div
          className="pf-alloc-bar"
          role="img"
          aria-label={`Allocation BTC ${normActual.btc.toFixed(1)}%, ETH ${normActual.eth.toFixed(1)}%, Carry ${normActual.carry.toFixed(1)}%, Cash ${normActual.cash.toFixed(1)}%`}
        >
          {normActual.btc > 0.2 && (
            <span
              className="pf-seg-btc"
              style={{ width: `${normActual.btc}%` }}
            />
          )}
          {normActual.eth > 0.2 && (
            <span
              className="pf-seg-eth"
              style={{ width: `${normActual.eth}%` }}
            />
          )}
          {normActual.carry > 0.2 && (
            <span
              className="pf-seg-carry"
              style={{ width: `${normActual.carry}%` }}
            />
          )}
          {normActual.cash > 0.2 && (
            <span
              className="pf-seg-cash"
              style={{ width: `${normActual.cash}%` }}
            />
          )}
        </div>

        <div className="pf-alloc-legend">
          {[
            { k: "BTC", cls: "pf-seg-btc", a: normActual.btc, t: targetW.btc },
            { k: "ETH", cls: "pf-seg-eth", a: normActual.eth, t: targetW.eth },
            {
              k: "Carry",
              cls: "pf-seg-carry",
              a: normActual.carry,
              t: targetW.carry,
            },
            { k: "Cash", cls: "pf-seg-cash", a: normActual.cash, t: targetW.cash },
          ].map((item) => (
            <div key={item.k} className="pf-leg-item">
              <i className={item.cls} />
              <span>{item.k}</span>
              <b>{item.a.toFixed(1)}%</b>
              <small>/ {item.t.toFixed(0)}%</small>
            </div>
          ))}
        </div>

        <div className="table pf-holdings-table">
          <table>
            <thead>
              <tr>
                <th>Asset</th>
                <th>Qty</th>
                <th>Mark</th>
                <th>Value</th>
                <th>Unreal.</th>
                <th>Real.</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <span className="pf-asset-tag pf-tag-btc">BTC</span>
                </td>
                <td>{qtyFmt(btcPos?.qty)}</td>
                <td>{btcPos?.price ? usd(btcPos.price, 0) : "—"}</td>
                <td>{usd(btcPos?.notional)}</td>
                <td className={num(btcPos?.unrealized_pnl) >= 0 ? "green" : "red"}>
                  {signedUsd(btcPos?.unrealized_pnl)}
                </td>
                <td className={num(btcPos?.realized_pnl) >= 0 ? "green" : "red"}>
                  {signedUsd(btcPos?.realized_pnl)}
                </td>
              </tr>
              <tr>
                <td>
                  <span className="pf-asset-tag pf-tag-eth">ETH</span>
                </td>
                <td>{qtyFmt(ethPos?.qty)}</td>
                <td>{ethPos?.price ? usd(ethPos.price, 0) : "—"}</td>
                <td>{usd(ethPos?.notional)}</td>
                <td className={num(ethPos?.unrealized_pnl) >= 0 ? "green" : "red"}>
                  {signedUsd(ethPos?.unrealized_pnl)}
                </td>
                <td className={num(ethPos?.realized_pnl) >= 0 ? "green" : "red"}>
                  {signedUsd(ethPos?.realized_pnl)}
                </td>
              </tr>
              <tr>
                <td>
                  <span className="pf-asset-tag pf-tag-carry">CARRY</span>
                </td>
                <td>{carryPos?.active ? "Active" : "Off"}</td>
                <td>
                  {carryPos?.funding_rate_8h_bps !== undefined
                    ? `${num(carryPos.funding_rate_8h_bps).toFixed(2)} bp`
                    : "—"}
                </td>
                <td>{usd(carryPos?.notional)}</td>
                <td>
                  {carryPos?.active
                    ? `${num(carryPos.annualized_yield_pct).toFixed(1)}% APR`
                    : "—"}
                </td>
                <td className={num(carryPos?.accrued_funding_usdt) >= 0 ? "green" : "red"}>
                  {signedUsd(carryPos?.accrued_funding_usdt)}
                </td>
              </tr>
              <tr>
                <td>
                  <span className="pf-asset-tag pf-tag-cash">USDT</span>
                </td>
                <td>—</td>
                <td>$1.00</td>
                <td>{usd(cashUsdt)}</td>
                <td>—</td>
                <td>—</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="pf-costs-line">
          <span>Fees paid: <b>{usd(totalFees)}</b></span>
          <span>Slippage est.: <b>{usd(totalSlippage)}</b></span>
          <span>Start capital: <b>{usd(startCap)}</b></span>
        </div>
      </div>

      {/* (c) Strategy Controls */}
      <div className="pf-section">
        <div className="pf-sec-head">
          <h3>Strategy Controls</h3>
          <small>{actionBusy ? "Applying…" : "Live paper bot"}</small>
        </div>

        <div className="tabs three pf-profile-tabs" role="group" aria-label="Risk profile">
          {PROFILES.map((p) => (
            <button
              key={p.id}
              aria-pressed={activeProfile === p.id}
              disabled={!!actionBusy}
              onClick={() =>
                void postAction("profile", p.id, `Profile set to ${p.label}`)
              }
            >
              {p.label}
            </button>
          ))}
        </div>

        <button
          className="switch"
          role="switch"
          aria-checked={allowCarry}
          disabled={!!actionBusy}
          onClick={() =>
            void postAction(
              "carry",
              !allowCarry,
              !allowCarry ? "Funding carry enabled" : "Funding carry disabled",
            )
          }
        >
          <span>
            Funding Carry Sleeve
            <small>
              Optional delta-neutral perp hedge — off by default for spot-only /
              UK compliance
            </small>
          </span>
          <i />
        </button>

        <button
          className="switch"
          role="switch"
          aria-checked={useQwen}
          disabled={!!actionBusy}
          onClick={() =>
            void postAction(
              "qwen",
              !useQwen,
              !useQwen
                ? "Qwen news risk guard enabled"
                : "Qwen news risk guard disabled",
            )
          }
        >
          <span>
            Qwen News Risk Guard
            <small>
              Throttle new long entries when local Qwen sentiment flags adverse
              headlines
            </small>
          </span>
          <i />
        </button>

        <div className="pf-actions">
          <button
            className="primary neutral pf-btn"
            disabled={!!actionBusy}
            onClick={() =>
              void postAction(
                isPaused ? "resume" : "pause",
                undefined,
                isPaused ? "Portfolio bot resumed" : "Portfolio bot paused",
              )
            }
          >
            {isPaused ? <Play size={14} /> : <Pause size={14} />}
            {isPaused ? "Resume" : "Pause"}
          </button>

          <button
            className="primary neutral pf-btn"
            disabled={!!actionBusy}
            onClick={() =>
              void postAction("refresh", undefined, "Signal refresh requested")
            }
          >
            <RefreshCw size={14} />
            Refresh Signal
          </button>

          {!confirmFlatten ? (
            <button
              className="primary pf-btn pf-btn-danger"
              disabled={!!actionBusy}
              onClick={() => setConfirmFlatten(true)}
            >
              <ShieldAlert size={14} />
              Flatten to Cash
            </button>
          ) : (
            <button
              className="primary pf-btn"
              disabled={!!actionBusy}
              onClick={() =>
                void postAction("flatten", undefined, "Flattened all sleeves to cash")
              }
            >
              <ShieldAlert size={14} />
              Confirm Flatten
            </button>
          )}

          {confirmFlatten ? (
            <button
              className="primary neutral pf-btn"
              disabled={!!actionBusy}
              onClick={() => setConfirmFlatten(false)}
            >
              Cancel
            </button>
          ) : (
            <button
              className="primary neutral pf-btn"
              disabled={!!actionBusy}
              onClick={() => void handleResetCapital()}
            >
              <RotateCcw size={14} />
              Reset Capital
            </button>
          )}
        </div>

        <div className="pf-reset-bar">
          <div className="pf-presets">
            {CAPITAL_PRESETS.map((pr) => (
              <button
                key={pr.value}
                type="button"
                className={
                  "pf-chip " +
                  (Math.abs(Number(capitalInput) - pr.value) < 0.01
                    ? "active"
                    : "")
                }
                disabled={!!actionBusy}
                onClick={() => setCapitalInput(String(pr.value))}
              >
                {pr.label}
              </button>
            ))}
          </div>
          <div className="pf-reset-input-row">
            <input
              type="number"
              aria-label="Reset starting capital USDT"
              min={100}
              max={1000000}
              step="any"
              value={capitalInput}
              onChange={(e) => setCapitalInput(e.target.value)}
              placeholder="USDT"
            />
            <button
              type="button"
              className="primary neutral pf-btn-sm"
              disabled={!!actionBusy}
              onClick={() => void handleResetCapital()}
            >
              Apply Reset
            </button>
          </div>
        </div>

        {actionNote && (
          <div className="pf-notice" role="status">
            {actionNote}
          </div>
        )}
      </div>

      {/* (d) 4-Sleeve Causal Signal Diagnostics (+ Carry) */}
      <div className="pf-section">
        <div className="pf-sec-head">
          <h3>Causal Signal Diagnostics</h3>
          <small>4h bar sleeves · zero look-ahead</small>
        </div>

        <div className="pf-sleeves">
          {/* 1. Trend Breakout */}
          <div className="pf-sleeve-card">
            <div className="pf-sleeve-top">
              <strong>Trend Breakout</strong>
              <span
                className={
                  "pf-pill " +
                  (trendSleeve?.status === "long" ? "green" : "")
                }
              >
                {titleCase(trendSleeve?.status || "flat")}
              </span>
            </div>
            <div className="pf-sleeve-metrics">
              <span>
                BTC <b>{num(trendSleeve?.btc_signal).toFixed(2)}</b>
              </span>
              <span>
                ETH <b>{num(trendSleeve?.eth_signal).toFixed(2)}</b>
              </span>
              <span>
                Tgt{" "}
                <b>
                  {(num(trendSleeve?.target_btc_w) * 100).toFixed(0)}/
                  {(num(trendSleeve?.target_eth_w) * 100).toFixed(0)}%
                </b>
              </span>
            </div>
            <small>
              {trendSleeve?.reason ||
                "Dual-horizon EMA & Donchian breakout filter on BTC/ETH."}
            </small>
          </div>

          {/* 2. Relative-Strength & Flow Rotation */}
          <div className="pf-sleeve-card">
            <div className="pf-sleeve-top">
              <strong>RS &amp; Flow Rotation</strong>
              <span className="pf-pill">
                {rotSleeve?.leader
                  ? `Leader ${rotSleeve.leader}`
                  : titleCase(rotSleeve?.status || "neutral")}
              </span>
            </div>
            <div className="pf-sleeve-metrics">
              <span>
                BTC <b>{num(rotSleeve?.btc_signal).toFixed(2)}</b>
              </span>
              <span>
                ETH <b>{num(rotSleeve?.eth_signal).toFixed(2)}</b>
              </span>
              <span>
                Tgt{" "}
                <b>
                  {(num(rotSleeve?.target_btc_w) * 100).toFixed(0)}/
                  {(num(rotSleeve?.target_eth_w) * 100).toFixed(0)}%
                </b>
              </span>
            </div>
            <small>
              {rotSleeve?.reason ||
                "Overweights the stronger risk-adjusted BTC/ETH momentum leader."}
            </small>
          </div>

          {/* 3. Uptrend Pullback Rebound */}
          <div className="pf-sleeve-card">
            <div className="pf-sleeve-top">
              <strong>Uptrend Pullback</strong>
              <span
                className={
                  "pf-pill " +
                  (pullbackSleeve?.status === "active" ||
                  pullbackSleeve?.status === "long"
                    ? "green"
                    : "")
                }
              >
                {titleCase(
                  pullbackSleeve?.status ||
                    (num(regime?.trend_score) > 0.2 ? "armed" : "standby"),
                )}
              </span>
            </div>
            <div className="pf-sleeve-metrics">
              <span>
                BTC <b>{num(pullbackSleeve?.btc_signal).toFixed(2)}</b>
              </span>
              <span>
                ETH <b>{num(pullbackSleeve?.eth_signal).toFixed(2)}</b>
              </span>
              <span>
                Tgt{" "}
                <b>
                  {(num(pullbackSleeve?.target_btc_w) * 100).toFixed(0)}/
                  {(num(pullbackSleeve?.target_eth_w) * 100).toFixed(0)}%
                </b>
              </span>
            </div>
            <small>
              {pullbackSleeve?.reason ||
                "Buys short-term oversold pullbacks strictly inside confirmed uptrends."}
            </small>
          </div>

          {/* 4. Vol Target & Drawdown Risk Brake */}
          <div className="pf-sleeve-card">
            <div className="pf-sleeve-top">
              <strong>Vol Target &amp; DD Brake</strong>
              <span
                className={
                  "pf-pill " +
                  ((riskSleeve?.dd_scalar ?? 1) < 0.75
                    ? "amber"
                    : riskSleeve?.status === "halted"
                      ? "red"
                      : "green")
                }
              >
                {titleCase(
                  riskSleeve?.brake_state || riskSleeve?.status || "normal",
                )}
              </span>
            </div>
            <div className="pf-sleeve-metrics">
              <span>
                Vol{" "}
                <b>
                  {num(
                    riskSleeve?.realized_vol_pct ??
                      (regime?.vol_annualized !== undefined
                        ? num(regime.vol_annualized) * 100
                        : 0),
                  ).toFixed(1)}
                  %
                </b>
              </span>
              <span>
                Vol× <b>{num(riskSleeve?.vol_scalar, 1).toFixed(2)}x</b>
              </span>
              <span>
                DD× <b>{num(riskSleeve?.dd_scalar ?? regime?.dd_scale, 1).toFixed(2)}x</b>
              </span>
            </div>
            <small>
              {riskSleeve?.reason ||
                `Target vol ${num(riskSleeve?.target_vol_pct, 18).toFixed(0)}% · Qwen× ${num(regime?.qwen_multiplier, 1).toFixed(2)}x`}
            </small>
          </div>

          {/* 5. Funding-Rate Carry Sleeve */}
          <div className="pf-sleeve-card pf-sleeve-wide">
            <div className="pf-sleeve-top">
              <strong>Funding-Rate Carry</strong>
              <span
                className={
                  "pf-pill " +
                  (allowCarry && carrySleeve?.status === "active"
                    ? "green"
                    : "")
                }
              >
                {!allowCarry
                  ? "Off (Spot-Only)"
                  : titleCase(carrySleeve?.status || "standby")}
              </span>
            </div>
            <div className="pf-sleeve-metrics">
              <span>
                BTC 8h{" "}
                <b>
                  {carrySleeve?.btc_funding_8h_bps !== undefined
                    ? `${num(carrySleeve.btc_funding_8h_bps).toFixed(2)} bp`
                    : "—"}
                </b>
              </span>
              <span>
                ETH 8h{" "}
                <b>
                  {carrySleeve?.eth_funding_8h_bps !== undefined
                    ? `${num(carrySleeve.eth_funding_8h_bps).toFixed(2)} bp`
                    : "—"}
                </b>
              </span>
              <span>
                Ann. APR{" "}
                <b className={num(btcFundingApr) > 0 ? "green" : ""}>
                  {btcFundingApr !== undefined
                    ? `${num(btcFundingApr).toFixed(1)}%`
                    : "—"}
                  {ethFundingApr !== undefined
                    ? ` / ${num(ethFundingApr).toFixed(1)}%`
                    : ""}
                </b>
              </span>
            </div>
            <small>
              {carrySleeve?.reason ||
                "Harvests positive 8h perpetual funding via delta-neutral spot/perp hedge when enabled."}
            </small>
          </div>
        </div>
      </div>

      {/* (e) Historical Walk-Forward & What-If Simulator */}
      <div className="pf-section">
        <div className="pf-sec-head">
          <h3>Walk-Forward &amp; What-If Simulator</h3>
          <small>
            {wf?.data_range
              ? `${wf.data_range.start?.slice(0, 4) || "2018"}–${wf.data_range.end?.slice(0, 4) || "2026"} Binance`
              : "2018–2026 Binance Data"}
          </small>
        </div>

        {/* Profile Summary Strip */}
        {wf?.profiles && (
          <div className="pf-profile-strip">
            {(["conservative", "balanced", "growth"] as ProfileId[]).map(
              (pid) => {
                const p = wf.profiles?.[pid];
                if (!p) return null;
                return (
                  <div
                    key={pid}
                    className={
                      "pf-prof-card " + (pid === activeProfile ? "active" : "")
                    }
                  >
                    <small>{titleCase(pid)}</small>
                    <strong className={num(p.cagr_pct) >= 0 ? "green" : "red"}>
                      {signedPct(p.cagr_pct, 1)} CAGR
                    </strong>
                    <span>
                      SR {num(p.sharpe).toFixed(2)} · DD{" "}
                      {pct(p.max_drawdown_pct, 1)}
                    </span>
                  </div>
                );
              },
            )}
          </div>
        )}

        {/* Verified Walk-Forward Table */}
        {horizonRows.length > 0 ? (
          <div className="table pf-wf-table">
            <table>
              <thead>
                <tr>
                  <th>Window</th>
                  <th>CAGR</th>
                  <th>B&amp;H</th>
                  <th>Max DD</th>
                  <th>Sharpe</th>
                  <th>Stressed</th>
                  <th>+Yrs</th>
                </tr>
              </thead>
              <tbody>
                {horizonRows.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td className={r.cagr.startsWith("+") ? "green" : "red"}>
                      {r.cagr}
                    </td>
                    <td>{r.bhCagr}</td>
                    <td className="amber">{r.maxDd}</td>
                    <td>{r.sharpe}</td>
                    <td>{r.stress}</td>
                    <td>{r.posYears}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="pf-muted-note">
            Precomputed walk-forward report not yet found on disk. Run a custom
            backtest below to generate live historical results.
          </p>
        )}

        {/* Interactive Custom Backtest Form */}
        <div className="pf-sim-box">
          <div className="pf-sec-head">
            <h4>
              <FlaskConical size={14} /> Run Custom Backtest
            </h4>
            {customSim && (
              <button
                type="button"
                className="pf-link-btn"
                onClick={() => {
                  setCustomSim(null);
                  setSimProfile(activeProfile);
                  setSimCapital(String(startCap));
                  setSimStartDate("2020-01-01");
                  setSimAllowCarry(allowCarry);
                  setSimStressCosts(false);
                }}
              >
                Reset to precomputed
              </button>
            )}
          </div>

          <div className="pf-sim-grid">
            <label>
              Profile
              <select
                aria-label="Simulation profile"
                value={simProfile}
                onChange={(e) => setSimProfile(e.target.value as ProfileId)}
              >
                <option value="conservative">Conservative</option>
                <option value="balanced">Balanced</option>
                <option value="growth">Growth</option>
              </select>
            </label>

            <label>
              Start Capital ($)
              <input
                type="number"
                aria-label="Simulation starting capital"
                min={100}
                max={1000000}
                step="any"
                value={simCapital}
                onChange={(e) => setSimCapital(e.target.value)}
              />
            </label>

            <label>
              Start Date
              <select
                aria-label="Simulation start date"
                value={simStartDate}
                onChange={(e) => setSimStartDate(e.target.value)}
              >
                {START_DATES.map((d) => (
                  <option key={d.value} value={d.value}>
                    {d.label}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Sleeve Mode
              <select
                aria-label="Simulation sleeve mode"
                value={simAllowCarry ? "carry" : "spot"}
                onChange={(e) => setSimAllowCarry(e.target.value === "carry")}
              >
                <option value="spot">Spot-Only</option>
                <option value="carry">Spot + Carry</option>
              </select>
            </label>

            <label>
              Cost Regime
              <select
                aria-label="Simulation cost regime"
                value={simStressCosts ? "stress" : "base"}
                onChange={(e) => setSimStressCosts(e.target.value === "stress")}
              >
                <option value="base">Base Costs</option>
                <option value="stress">Stressed Costs</option>
              </select>
            </label>

            <div className="pf-sim-submit">
              <button
                type="button"
                className="primary pf-btn"
                disabled={simBusy || !!snap?.simulating}
                onClick={() => void runSimulation()}
              >
                {simBusy || snap?.simulating ? (
                  <>
                    <LoaderCircle size={14} className="pf-spin" /> Running…
                  </>
                ) : (
                  <>
                    <TrendingUp size={14} /> Run Backtest
                  </>
                )}
              </button>
            </div>
          </div>

          {simError && (
            <p className="amber pf-sim-err" role="alert">
              {simError}
            </p>
          )}
        </div>

        {/* Active Result KPIs (Custom Sim or Precomputed) */}
        {activeReport?.summary && (
          <div className="pf-sim-kpis">
            <div>
              <small>Ending Equity</small>
              <strong>{usd(activeReport.summary.ending_equity, 0)}</strong>
            </div>
            <div>
              <small>CAGR</small>
              <strong
                className={
                  num(activeReport.summary.cagr_pct) >= 0 ? "green" : "red"
                }
              >
                {signedPct(activeReport.summary.cagr_pct, 1)}
              </strong>
            </div>
            <div>
              <small>Sharpe</small>
              <strong>{num(activeReport.summary.sharpe).toFixed(2)}</strong>
            </div>
            <div>
              <small>Max DD</small>
              <strong className="amber">
                {pct(activeReport.summary.max_drawdown_pct, 1)}
              </strong>
            </div>
          </div>
        )}

        {/* Interactive SVG Equity Curve */}
        <EquityCurveChart
          points={chartPoints}
          benchmarkName={benchmarkLabel}
        />

        {/* Annual Returns Grid */}
        {activeReport?.yearly && activeReport.yearly.length > 0 && (
          <div className="pf-years-wrap">
            <div className="pf-sec-head">
              <h4>Annual Returns</h4>
              <small>Strategy vs Benchmark</small>
            </div>
            <div className="pf-years">
              {activeReport.yearly.map((y) => {
                const bh = y.benchmark_pct ?? y.bh_pct ?? y.btc_pct;
                return (
                  <div key={y.year} className="pf-year-card">
                    <span className="pf-year-lbl">{y.year}</span>
                    <strong
                      className={num(y.strategy_pct) >= 0 ? "green" : "red"}
                    >
                      {signedPct(y.strategy_pct, 1)}
                    </strong>
                    <small>
                      B&amp;H {bh !== undefined ? signedPct(bh, 0) : "—"}
                    </small>
                    {y.max_dd_pct !== undefined && (
                      <small>DD {pct(y.max_dd_pct, 0)}</small>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* (f) Paper Trade Ledger */}
      <div className="pf-section">
        <div className="pf-sec-head">
          <h3>
            <Activity size={14} /> Paper Trade Ledger
          </h3>
          <small>UTC · {trades.length} recent</small>
        </div>

        <div className="table pf-ledger-table">
          <table>
            <thead>
              <tr>
                <th>Time (UTC)</th>
                <th>Asset</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Price</th>
                <th>Fee</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody>
              {trades.map((tr) => {
                const isBuy =
                  tr.side === "BUY" ||
                  tr.side === "OPEN_CARRY" ||
                  tr.side === "FUNDING";
                return (
                  <tr key={tr.id}>
                    <td>{utcShort(tr.ts)}</td>
                    <td>{tr.symbol.replace(/USDT$/, "")}</td>
                    <td className={isBuy ? "green" : "red"}>{tr.side}</td>
                    <td>{qtyFmt(Math.abs(num(tr.qty)))}</td>
                    <td>{tr.price ? usd(tr.price, 2) : "—"}</td>
                    <td>{usd(tr.fee, 2)}</td>
                    <td className="pf-reason-cell" title={tr.reason || ""}>
                      {tr.reason || tr.sleeve || "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {trades.length === 0 && (
            <div className="empty">No paper fills recorded yet</div>
          )}
        </div>
      </div>

      {/* (g) Honest Disclosure Footer */}
      <p className="pf-disclaimer">
        Paper simulation only — no real exchange orders are sent and no real
        funds are at risk. Historical 2018–2026 walk-forward results include
        modeled fees and slippage, but past performance does not guarantee
        future profits.
      </p>
    </div>
  );
}
