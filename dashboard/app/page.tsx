"use client";
import { useState, useEffect, useRef } from "react";
import {
  Activity,
  BrainCircuit,
  Coins,
  Target,
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  SlidersHorizontal,
  Radio,
  TriangleAlert,
  Power,
  Play,
  Maximize2,
  Minimize2,
  Pause,
  ChartNoAxesCombined,
  Check,
  LoaderCircle,
  Briefcase,
} from "lucide-react";
import PortfolioPanel from "./PortfolioPanel";

type Level = [number, number];
type Instrument = {
  name: string;
  mid: number;
  inventory: number;
  realized: number;
  unrealized: number;
  in: number;
  out: number;
  pending: boolean;
  score: number;
  ageMs: number;
  bids: Level[];
  asks: Level[];
};
type Research = {
  state: string;
  at: number;
  until: number;
  model: string;
  pages: number;
  assets: Record<
    string,
    {
      score: number;
      allow: boolean;
      positive: number;
      publishers: number;
      summary: string;
      social: number;
    }
  >;
  evidence: {
    assets?: string[];
    title: string;
    source: string;
    url: string;
    at: number;
    scores: Record<string, number>;
  }[];
  feeds: Record<string, number | null>;
};
type Frame = {
  agent?: Research;
  agentEnabled: boolean;
  entryMask: number;
  vetoes: number;
  mode: string;
  recorded: boolean;
  historyAvailable: boolean;
  stopBps: number;
  takeBps: number;
  ts: number;
  started: number;
  pong: number;
  connected: boolean;
  enabled: boolean;
  killed: boolean;
  single: boolean;
  passive: boolean;
  threshold: number;
  pnl: number;
  fills: number;
  drawdown: number;
  decision: number[];
  inference: number[];
  items: Instrument[];
  recent: {
    id: number;
    symbol: string;
    price: number;
    qty: number;
    fee: number;
    ts: number;
  }[];
};
type Report = {
  stops: number;
  take_profits: number;
  capital_usdt?: number;
  first_ms?: number;
  last_ms?: number;
  model: string;
  source: string;
  ticks: number;
  symbol: string;
  fee: number;
  pnl: number;
  curve: number[];
  fills: number;
  fees: number;
  win_rate: number;
  max_drawdown: number;
  sharpe: number;
  sortino: number;
  profit_factor: number | null;
  avg_holding_s: number;
  tick_to_trade_us: { p99: number };
};
const usd = (n: number) =>
  n.toLocaleString("en-US", { style: "currency", currency: "USD" });
const fmt = (n: number) =>
  n.toLocaleString("en-US", { maximumFractionDigits: 5 });
const compact = (n: number) =>
  n.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 });
const stamp = (ts: number) => new Date(ts).toISOString().slice(11, 19);
const pages = [
  "Overview",
  "Backtest",
  "Controls",
  "Plan",
  "Agent",
  "YOTE",
  "Portfolio",
];
const icons = [
  ChartNoAxesCombined,
  FlaskConical,
  SlidersHorizontal,
  Target,
  BrainCircuit,
  Coins,
  Briefcase,
];
const coins = ["BTC", "ETH"];
function newsState(d: Frame) {
  if (!d.agentEnabled) return "off";
  if (!d.agent) return "reviewing";
  if (
    d.agent.state === "expired" ||
    (d.agent.state === "ready" && d.agent.until * 1000 <= d.ts)
  )
    return "expired";
  return d.agent.state === "ready" ? "ready" : "unavailable";
}

function newsLabel(d: Frame) {
  const state = newsState(d);
  if (state === "reviewing") return "Reviewing news";
  if (state === "expired") return "News expired";
  if (state !== "ready") return "News unavailable";
  if (d.entryMask === 0) return "Why entries are on hold";
  if (d.entryMask === 3) return "Both assets eligible";
  return d.entryMask === 1 ? "BTC eligible" : "ETH eligible";
}

function feedState(d: Frame | undefined, online: boolean, i: number) {
  const item = d?.items[i];
  if (!online || !d?.connected) return "Offline";
  if (!item || item.ageMs < 0) return "Syncing";
  return item.ageMs < 3000 ? "Live" : "Stale";
}

function pairActivity(d: Frame | undefined, online: boolean, i: number) {
  const feed = feedState(d, online, i);
  const item = d?.items[i];
  const state = (label: string, detail: string, tone = "amber") => ({
    label,
    detail,
    tone,
    feed,
  });
  if (!d || !item || !online)
    return state("Offline", "Waiting for the engine connection.", "red");
  if (d.killed)
    return state(
      "Halted",
      item.inventory || item.pending
        ? "Check outstanding exposure in Controls."
        : "The stop switch is active.",
      "red",
    );
  if (feed !== "Live")
    return state(feed, "Waiting for fresh market prices.", "red");
  if (!d.enabled) return state("Paused", "New entries are paused in Controls.");
  if (item.pending) return state("Pending", "Waiting for an order update.");
  if (item.inventory)
    return state(
      "Long",
      fmt(item.inventory) + " " + coins[i] + " held · Monitoring exits",
      "green",
    );
  const other = d.items[1 - i];
  if (d.single && (other?.pending || other?.inventory))
    return state("Waiting", coins[1 - i] + " is using the only position slot.");
  // Eligibility comes from the engine. Sentiment scores only explain its decision.
  if (d.agentEnabled && !(d.entryMask & (1 << i))) {
    const news = newsState(d);
    if (news === "reviewing")
      return state("Reviewing", "Waiting for the first Qwen report.");
    if (news === "expired")
      return state("Expired", "Waiting for fresh news from Qwen.");
    const report = d.agent?.assets?.[coins[i]];
    if (news !== "ready" || !report)
      return state("No news", "Qwen data unavailable · Entries on hold");
    if (report.allow)
      return state("Checking", "Waiting for engine confirmation.");
    if (!report.publishers)
      return state("Qwen hold", "No recent coverage from eligible publishers.");
    const score = (report.score > 0 ? "+" : "") + report.score.toFixed(3);
    return state(
      "Qwen hold",
      "Sentiment " +
        score +
        " · " +
        report.positive +
        "/" +
        report.publishers +
        " sources positive",
    );
  }
  return state(
    "Scanning",
    "Signal " +
      (item.score * 100).toFixed(1) +
      "% · Entry requires over " +
      Math.round(d.threshold * 100) +
      "%",
    "green",
  );
}

function sessionActivity(d: Frame, online: boolean) {
  if (!online) return "Dashboard disconnected";
  if (d.killed) return "Kill switch active";
  if (!d.connected) return "Market feed offline";
  if (!d.enabled) return "Entries paused";
  if (d.items.some((i) => i.pending)) return "Order pending";
  if (d.items.some((i) => i.inventory)) return "Monitoring exits";
  if (d.items.every((_, i) => feedState(d, online, i) !== "Live"))
    return "Waiting for fresh prices";
  if (d.agentEnabled && d.entryMask === 0) {
    if (newsState(d) === "ready") {
      if (coins.some((name) => d.agent?.assets?.[name]?.allow))
        return "Waiting for engine confirmation";
      return "Qwen blocked new entries";
    }
    if (newsState(d) === "expired")
      return "Qwen report expired · Waiting for fresh news";
    return "Waiting for a valid sentiment signal";
  }
  if (d.agentEnabled && (d.entryMask === 1 || d.entryMask === 2)) {
    const i = d.entryMask === 1 ? 0 : 1;
    return (
      (feedState(d, online, i) === "Live"
        ? "Scanning " + coins[i]
        : "Waiting for " + coins[i] + " prices") +
      " · " +
      coins[1 - i] +
      " on hold"
    );
  }
  return "Waiting for a trade signal";
}

type Sample = [number, number];
type Trace = {
  started: number;
  recent: Sample[];
  minutes: Sample[];
  estimatedUntil: number;
};
type ChartFrame = Frame & {
  history?: number[];
  historyTs?: number[];
  minuteSeries?: Sample[];
};
const emptyTrace: Trace = {
  started: 0,
  recent: [],
  minutes: [],
  estimatedUntil: 0,
};

function collect(previous: Trace, t: ChartFrame): Trace {
  const same = t.started === previous.started;
  if (same && previous.recent.length && previous.recent.at(-1)![0] > t.ts)
    return previous;
  let recent = same ? previous.recent : [];
  let minutes = same ? previous.minutes : [];
  let estimatedUntil = same ? previous.estimatedUntil : 0;
  if (t.history?.length) {
    const samples = t.history;
    const exact = t.historyTs?.length === samples.length;
    if (!exact) estimatedUntil = t.ts;
    recent = samples.map((v, i) => [
      exact ? t.historyTs![i] : t.ts - (samples.length - 1 - i) * 200,
      v,
    ]);
    if (t.minuteSeries?.length) minutes = t.minuteSeries;
    else {
      const buckets = new Map<number, Sample>();
      for (const point of [...minutes, ...recent])
        buckets.set(Math.floor(point[0] / 60000), point);
      minutes = [...buckets.values()];
    }
  } else {
    recent = [...recent.slice(-599), [t.ts, t.pnl]];
  }
  if (
    minutes.length &&
    Math.floor(minutes.at(-1)![0] / 60000) === Math.floor(t.ts / 60000)
  )
    minutes = minutes.slice(0, -1);
  minutes = [...minutes, [t.ts, t.pnl]];
  if (minutes[0][0] < t.ts - 86400000)
    minutes = minutes.filter((p) => p[0] >= t.ts - 86400000);
  return { started: t.started, recent, minutes, estimatedUntil };
}
function SessionChart({
  trace,
  data,
  online,
}: {
  trace: Trace;
  data: Frame;
  online: boolean;
}) {
  const [wide, expand] = useState(false);
  const [hover, point] = useState<number | null>(null);
  const minuteView = wide && trace.minutes.length > 1;
  const samples = minuteView ? trace.minutes : trace.recent;
  if (samples.length < 2)
    return <div className="empty chart">Waiting for samples</div>;
  const from = samples[0][0],
    end = samples.at(-1)![0],
    dt = Math.max(1, end - from);
  const values = samples.map((v) => v[1]),
    low = Math.min(...values),
    high = Math.max(...values);
  const flat = low === high,
    scale = Math.max(high - low, 0.0001);
  const x = (time: number) => (540 * (time - from)) / dt,
    y = (v: number) => (flat ? 76 : 132 - (114 * (v - low)) / scale);
  const gaps = (i: number) =>
    i > 0 && samples[i][0] - samples[i - 1][0] > (minuteView ? 90000 : 3000);
  let line = "",
    area = "",
    start = 0;
  samples.forEach(([time, value], i) => {
    const pt = x(time).toFixed(2) + "," + y(value).toFixed(2);
    if (i === 0 || gaps(i)) {
      if (i) area += " L" + x(samples[i - 1][0]) + " 150 Z ";
      start = x(time);
      area += "M" + start + " 150 L" + pt;
      line += " M" + pt;
    } else {
      line += " L" + pt;
      area += " L" + pt;
    }
  });
  area += " L540 150 Z";
  const highlighted =
    hover === null
      ? samples.length - 1
      : samples.reduce(
          (best, row, i) =>
            Math.abs(row[0] - hover) < Math.abs(samples[best][0] - hover)
              ? i
              : best,
          0,
        );
  const [time, value] = samples[highlighted];
  const precision = high - low < 0.01 && !flat ? 6 : 4;
  const show = (n: number) =>
    n.toLocaleString("en-US", {
      minimumFractionDigits: precision,
      maximumFractionDigits: precision,
    });
  const stampTime = (n: number) =>
    (n < trace.estimatedUntil ? "≈" : "") + stamp(n);
  const position = data.items.some((i) => i.inventory !== 0);
  const [lastFill, buy] = data.recent;
  const lastPair =
    !position &&
    buy &&
    lastFill.qty < 0 &&
    buy.qty === -lastFill.qty &&
    buy.symbol === lastFill.symbol &&
    buy.id + 1 === lastFill.id
      ? {
          gross: (lastFill.price - buy.price) * buy.qty,
          fees: lastFill.fee + buy.fee,
        }
      : null;
  const status = sessionActivity(data, online);
  const review =
    online &&
    data.connected &&
    data.enabled &&
    !data.killed &&
    !position &&
    !data.items.some((i) => i.pending) &&
    data.entryMask === 0 &&
    newsState(data) === "ready" &&
    data.items.some((_, i) => feedState(data, online, i) === "Live")
      ? data.agent
      : undefined;
  return (
    <section className="session-chart" aria-label="Session profit history">
      <div className="trace-heading">
        <h3>
          Net P&amp;L <small>USDT</small>
        </h3>
        <div
          className="trace-switch"
          role="group"
          aria-label="Profit chart time range"
        >
          {[false, true].map((long) => (
            <button
              key={String(long)}
              aria-pressed={long === wide}
              onClick={() => {
                point(null);
                expand(long);
              }}
            >
              {long ? "Up to 24h" : "Recent"}
            </button>
          ))}
        </div>
      </div>
      <div
        className="plot session-plot"
        role="img"
        aria-label={
          flat
            ? "No change in net profit at " + show(value) + " USDT"
            : "Net profit from " +
              show(values[0]) +
              " to " +
              show(values.at(-1)!) +
              " USDT"
        }
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          point(
            from +
              dt * Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
          );
        }}
        onPointerLeave={() => point(null)}
      >
        <svg
          viewBox="0 0 540 150"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="session-fade" x2="0" y2="1">
              <stop stopColor="#ff638a" stopOpacity=".24" />
              <stop offset="1" stopColor="#ff638a" stopOpacity=".01" />
            </linearGradient>
          </defs>
          {[14, 55, 96, 136].map((n) => (
            <path
              key={n}
              stroke="#ffffff14"
              strokeDasharray="3 4"
              d={"M0 " + n + "H540"}
            />
          ))}
          <path d={area} fill="url(#session-fade)" />
          <path
            d={line}
            fill="none"
            stroke="#ff688b"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
          {hover !== null && (
            <path d={"M" + x(time) + " 0V150"} stroke="#ffffff44" />
          )}
          <circle cx={x(time)} cy={y(value)} r="3.4" fill="#fff" />
        </svg>
        {hover !== null ? (
          <b
            className="trace-tooltip"
            style={{
              left: "clamp(83px, " + x(time) / 5.4 + "%, calc(100% - 83px))",
            }}
          >
            {stampTime(time)} · {show(value)}
          </b>
        ) : (
          flat && (
            <span className="unchanged">Unchanged · {show(value)} USDT</span>
          )
        )}
      </div>
      <div className="axis">
        <span>{stampTime(from)}</span>
        <span>
          {minuteView
            ? "Minute samples"
            : wide
              ? "Collecting history"
              : "Recent samples"}{" "}
          · UTC
        </span>
        <span>{stamp(end)}</span>
      </div>
      {!flat && (
        <div className="axis">
          <span>Low {show(low)}</span>
          <span>High {show(high)}</span>
        </div>
      )}
      <div className="trace-notice">
        <strong>{position ? "In position" : "No open positions"}</strong> ·{" "}
        {status}{" "}
        {review && (
          <div className="trace-reasons">
            <div>
              {coins.map((coin) => {
                const r = review.assets?.[coin];
                return (
                  r && (
                    <span key={coin}>
                      <strong>
                        {coin} {r.score > 0 ? "+" : ""}
                        {r.score.toFixed(3)}
                      </strong>{" "}
                      · {r.positive}/{r.publishers} positive
                    </span>
                  )
                );
              })}
            </div>
            <small>
              Each asset needs +0.25 or more and two positive publishers.
              Reviewed {stamp(review.at * 1000)} UTC.
            </small>
          </div>
        )}
        <small>
          {lastFill
            ? "Last fill · " +
              stamp(lastFill.ts) +
              " UTC · " +
              lastFill.symbol.slice(0, 3) +
              (lastFill.qty > 0 ? " buy" : " sell")
            : "No fills this session"}
          {wide
            ? " · History since " +
              new Date(from).toISOString().slice(0, 10) +
              " " +
              stampTime(from) +
              " UTC"
            : ""}
        </small>
        {lastPair && (
          <small>
            {" "}
            Last pair · {lastPair.gross.toFixed(4)} gross −{" "}
            {lastPair.fees.toFixed(4)} fees ={" "}
            <strong
              className={lastPair.gross >= lastPair.fees ? "green" : "red"}
            >
              {(lastPair.gross - lastPair.fees).toFixed(4)} USDT
            </strong>
          </small>
        )}
      </div>
    </section>
  );
}
function Curve({ values }: { values: number[] }) {
  const [index, setIndex] = useState<number | null>(null);
  if (values.length < 2)
    return <div className="empty chart">Waiting for samples</div>;
  const lo = Math.min(...values),
    hi = Math.max(...values),
    span = hi - lo || 1;
  const x = (i: number) => (i * 540) / (values.length - 1);
  const y = (v: number) => (hi === lo ? 72 : 135 - (122 * (v - lo)) / span);
  const d = values.map((v, i) => (i ? "L" : "M") + x(i) + "," + y(v)).join(" ");
  const ix =
    index === null ? values.length - 1 : Math.min(index, values.length - 1);
  return (
    <div
      className="plot"
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        setIndex(
          Math.max(
            0,
            Math.round(((e.clientX - r.left) / r.width) * (values.length - 1)),
          ),
        );
      }}
      onPointerLeave={() => setIndex(null)}
    >
      <svg
        viewBox="0 0 540 150"
        preserveAspectRatio="none"
        aria-label="Net equity change in USDT"
      >
        <defs>
          <linearGradient id="fade" x2="0" y2="1">
            <stop stopColor="#ff638a" stopOpacity=".32" />
            <stop offset="1" stopColor="#ff638a" stopOpacity=".01" />
          </linearGradient>
        </defs>
        {[14, 55, 96, 136].map((n) => (
          <path
            key={n}
            stroke="#ffffff14"
            strokeDasharray="3 4"
            d={"M0 " + n + "H540"}
          />
        ))}
        <path d={d + " L540 150H0Z"} fill="url(#fade)" />
        <path
          d={d}
          fill="none"
          stroke="#ff688b"
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
        />
        <path d={"M" + x(ix) + " 0V150"} stroke="#ffffff40" />
        <circle cx={x(ix)} cy={y(values[ix])} r="3.5" fill="#fff" />
      </svg>
      {index !== null && (
        <b style={{ left: Math.max(10, Math.min(90, x(ix) / 5.4)) + "%" }}>
          {usd(values[ix])}
        </b>
      )}
      <div className="axis">
        <span>Low {usd(lo)}</span>
        <span>High {usd(hi)}</span>
      </div>
    </div>
  );
}
function Depth({ item }: { item: Instrument }) {
  let b = 0,
    a = 0;
  const rows = item.bids.map(([p, q], i) => {
    b += q;
    a += item.asks[i][1];
    return [p, b, item.asks[i][0], a];
  });
  const max = Math.max(a, b) || 1;
  return (
    <div className="depth">
      <div className="flex items-center justify-between">
        <h3>Book depth</h3>
        <small>10 levels · {item.name.slice(0, 3)}</small>
      </div>
      <div className="bars">
        {rows.map(([bp, bq, ap, aq], i) => (
          <div
            style={{ left: 45 - 5 * i + "%", width: 10 + 10 * i + "%" }}
            key={i}
            title={
              fmt(bp) + " × " + fmt(bq) + "  /  " + fmt(ap) + " × " + fmt(aq)
            }
          >
            <i
              style={{
                height: (bq > 0 ? Math.max(3, (bq / max) * 100) : 0) + "%",
              }}
            />
            <i
              style={{
                height: (aq > 0 ? Math.max(3, (aq / max) * 100) : 0) + "%",
              }}
            />
          </div>
        ))}
      </div>
      <div className="axis">
        <span className="green">Bid {fmt(rows[0][0])}</span>
        <span className="red">Ask {fmt(rows[0][2])}</span>
      </div>
    </div>
  );
}
function Pair({ i }: { i: number }) {
  return (
    <span className={"coin c" + i}>
      {i === 0 ? (
        "₿"
      ) : (
        <svg viewBox="0 0 20 30" width="15" height="22">
          <path fill="white" d="M10 0 1 15l9 5 9-5zM1 17l9 13 9-13-9 5z" />
          <path fill="#9aa7ff" d="M10 0v20l9-5zM10 22v8l9-13z" />
        </svg>
      )}
    </span>
  );
}
function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <small>{label}</small>
      <strong>{value}</strong>
    </div>
  );
}
function ResearchStatus() {
  const [detail, update] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    async function check() {
      try {
        const res = await fetch("/forward-data.js", {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!res.ok) throw new Error();
        const d = await res.json();
        const last = Date.parse(d.through);
        if (!Number.isFinite(last) || controller.signal.aborted) return;
        const current =
          Date.now() - last < 300000 &&
          Date.now() - d.heartbeat * 1000 < 300000;
        const state =
          d.status === "watching"
            ? current
              ? "Recording"
              : "Delayed"
            : d.status === "paused"
              ? "Paused"
              : d.status === "passed"
                ? "Completed"
                : "Check recorder";
        update(state + " · " + stamp(last).slice(0, 5) + " UTC");
      } catch {
        if (!controller.signal.aborted) update("Status unavailable");
      }
    }
    void check();
    const timer = window.setInterval(check, 60000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, []);
  if (!detail) return null;
  return (
    <a className="swarm-pulse" href="/bull.html" target="_blank" rel="noopener">
      <span>Research swarm</span>
      <span>
        {detail} <ArrowUpRight size={14} />
      </span>
    </a>
  );
}

function Switch({
  label,
  hint,
  on,
  act,
}: {
  label: string;
  hint: string;
  on: boolean;
  act: () => void;
}) {
  return (
    <button className="switch" onClick={act} role="switch" aria-checked={on}>
      <span>
        {label}
        <small>{hint}</small>
      </span>
      <i />
    </button>
  );
}
export default function Home() {
  const [data, set] = useState<Frame>(),
    [online, connect] = useState(false),
    [trace, points] = useState<Trace>(emptyTrace);
  const [active, select] = useState(0),
    [panel, open] = useState(-1),
    [mini, shrink] = useState(false);
  const [ping, setPing] = useState(""),
    [notice, say] = useState(""),
    [modal, confirm] = useState(false);
  const [model, setModel] = useState("alpha");
  const [source, changeSource] = useState("synthetic");
  const [report, result] = useState<Report>(),
    [busy, run] = useState(false),
    [symbol, pair] = useState("BTCUSDT"),
    [ticks, size] = useState(20000),
    [fee, cost] = useState(3);
  const [portfolioPill, setPortfolioPill] = useState<{
    profile: string;
    equity: number;
  } | null>(null);
  const socket = useRef<WebSocket | null>(null),
    wait = useRef<number[]>([]),
    details = useRef<HTMLElement>(null);
  useEffect(() => {
    let disposed = false,
      retry = 0,
      received = 0;
    function dial() {
      const s = new WebSocket(
        (location.protocol === "https:" ? "wss://" : "ws://") +
          location.host +
          "/ws",
      );
      socket.current = s;
      s.onmessage = (e) => {
        const t = JSON.parse(e.data);
        if (t.type === "error") {
          say(t.message);
          run(false);
          return;
        }
        if (t.type === "report") {
          result(t);
          run(false);
          return;
        }
        received = Date.now();
        connect(true);
        set(t);
        points((v) => collect(v, t));
        if (wait.current.length && t.pong > wait.current[0]) {
          setPing(
            "Engine replied · " +
              Math.round(performance.now() - wait.current[1]) +
              " ms",
          );
          wait.current = [];
        }
      };
      s.onclose = () => {
        connect(false);
        run(false);
        if (!disposed) retry = window.setTimeout(dial, 1500);
      };
    }
    dial();
    const checker = setInterval(() => {
      if (Date.now() - received > 3000) connect(false);
      if (wait.current.length && performance.now() - wait.current[1] > 3000) {
        setPing("No response");
        wait.current = [];
      }
    }, 500);
    return () => {
      disposed = true;
      clearInterval(checker);
      clearTimeout(retry);
      socket.current?.close();
    };
  }, []);
  useEffect(() => {
    if (!notice && !ping) return;
    const timer = setTimeout(() => {
      say("");
      setPing("");
    }, 4000);
    return () => clearTimeout(timer);
  }, [notice, ping]);
  useEffect(() => {
    if (panel >= 0 && window.innerWidth < 940)
      details.current?.scrollIntoView({ behavior: "smooth" });
  }, [panel]);
  useEffect(() => {
    if (
      !online ||
      (data?.mode && !["paper", "synthetic"].includes(data.mode))
    ) {
      setPortfolioPill(null);
      return;
    }
    let disposed = false;
    async function pollPortfolio() {
      try {
        const res = await fetch("/api/portfolio", { cache: "no-store" });
        if (!res.ok || disposed) return;
        const body = await res.json();
        const st = body?.state;
        if (!st || disposed) return;
        const eq = Number(st.equity ?? st.starting_capital);
        if (!Number.isFinite(eq)) return;
        const rawProf = String(st.active_profile || "balanced");
        const prof = rawProf.charAt(0).toUpperCase() + rawProf.slice(1);
        setPortfolioPill({ profile: prof, equity: eq });
      } catch {
        // Silently ignore if portfolio API is unavailable
      }
    }
    void pollPortfolio();
    const onPortfolioUpdated = (e: Event) => {
      const st = (e as CustomEvent).detail;
      if (!st || disposed) return;
      const eq = Number(st.equity ?? st.starting_capital);
      if (!Number.isFinite(eq)) return;
      const rawProf = String(st.active_profile || "balanced");
      const prof = rawProf.charAt(0).toUpperCase() + rawProf.slice(1);
      setPortfolioPill({ profile: prof, equity: eq });
    };
    window.addEventListener("yote-portfolio-updated", onPortfolioUpdated);
    const id = window.setInterval(() => void pollPortfolio(), 10000);
    return () => {
      disposed = true;
      window.removeEventListener("yote-portfolio-updated", onPortfolioUpdated);
      clearInterval(id);
    };
  }, [online, data?.mode]);
  function send(action: string, extra = {}) {
    if (socket.current?.readyState !== 1) {
      say("Gateway unavailable");
      return false;
    }
    socket.current.send(JSON.stringify({ action, ...extra }));
    return true;
  }
  const show = (page: number) => {
    shrink(false);
    open(page);
  };
  const sum = (key: "realized" | "unrealized") =>
    data?.items.reduce((v, i) => v + i[key], 0) || 0;
  const healthy = online && data?.connected;
  const label =
    (
      {
        synthetic: "Synthetic",
        paper: "Paper",
        testnet: "Testnet",
        live: "Real orders",
      } as Record<string, string>
    )[data?.mode || ""] || "Offline";
  const status = !online
    ? "Disconnected"
    : data?.killed
      ? data.items.some((row) => row.pending || row.inventory)
        ? "Exposure unresolved"
        : "Halted"
      : !healthy
        ? "Syncing"
        : !data?.enabled
          ? "Paused"
          : "Running";
  const current = data?.items[active];
  return (
    <main className={panel >= 0 ? "wide" : ""}>
      <div className="shell">
        <section className={"monitor window " + (mini ? "mini" : "")}>
          <div className="titlebar">
            <div className="traffic">
              <button
                title="Compact monitor"
                onClick={() => {
                  open(-1);
                  shrink(true);
                }}
              />
              <button
                title="Toggle size"
                onClick={() => {
                  open(-1);
                  shrink(!mini);
                }}
              />
              <button
                title="Open workspace"
                onClick={() => show(panel < 0 ? 0 : -1)}
              />
            </div>
            <h1>
              <img
                className="logo"
                width="22"
                height="22"
                src="/yote.svg"
                alt="¥"
              />
              TradingYote <span>· Neural Trader</span>
            </h1>
            <button
              aria-label="Toggle dashboard"
              onClick={() => show(panel < 0 ? 0 : -1)}
            >
              {panel < 0 ? <Maximize2 size={15} /> : <Minimize2 size={15} />}
            </button>
          </div>
          <div className="balance">
            <div className="number">{data ? usd(data.pnl) : "—"}</div>
            <div className="caption">
              Session profit <span>·</span> USDT
            </div>
            <button
              className={
                "mode " + (data?.mode === "live" || data?.killed ? "alert" : "")
              }
              onClick={() => show(2)}
            >
              <i className={status === "Running" ? "on" : ""} />
              {label} · {status}
            </button>
          </div>
          {!mini && (
            <>
              {coins.map((name, i) => {
                const item = data?.items[i],
                  state = pairActivity(data, online, i);
                return (
                  <button
                    className={
                      "instrument " +
                      (panel === 0 && active === i ? "selected" : "")
                    }
                    key={name}
                    onClick={() => {
                      select(i);
                      show(0);
                    }}
                  >
                    <span className="pair">
                      <Pair i={i} />
                      <span>
                        {name}
                        <em>/USDT</em>
                      </span>
                      <strong>{item?.mid ? usd(item.mid) : "—"}</strong>
                      <ChevronRight size={17} />
                    </span>
                    <span className="facts">
                      <span>
                        Feed{" "}
                        <b className={state.feed === "Live" ? "green" : "red"}>
                          {state.feed}
                        </b>
                      </span>
                      <span>
                        Updates <b>{item ? compact(item.in) : "—"}</b>
                      </span>
                      <span>
                        Status{" "}
                        <b className={"pair-state " + state.tone}>
                          {state.label}
                        </b>
                      </span>
                      <span>
                        Orders <b>{item ? compact(item.out) : "—"}</b>
                      </span>
                    </span>
                    <span className="pair-detail">{state.detail}</span>
                  </button>
                );
              })}
              <button className="activity" onClick={() => show(0)}>
                <Activity size={17} />
                {data?.fills
                  ? fmt(data.fills) +
                    (data.fills === 1 ? " fill · " : " fills · ") +
                    stamp(data.recent[0]?.ts ?? data.ts) +
                    " UTC"
                  : "No fills this session"}
                <ArrowUpRight size={15} />
              </button>
              <button
                className="ping"
                disabled={!online}
                onClick={() => {
                  if (send("ping")) {
                    setPing("Pinging…");
                    wait.current = [data?.pong || 0, performance.now()];
                  }
                }}
              >
                {ping.startsWith("Engine") ? (
                  <Check size={19} />
                ) : (
                  <Radio size={20} />
                )}
                {ping || "Ping All Instances"}
              </button>
            </>
          )}
          {mini && (
            <button className="activity" onClick={() => shrink(false)}>
              Show instruments <ChevronRight size={16} />
            </button>
          )}
        </section>
        {data?.agentEnabled && !mini && (
          <button onClick={() => show(4)} className="agent-link">
            <BrainCircuit size={15} />
            Qwen · {online ? newsLabel(data) : "Disconnected"}
            <ChevronRight size={14} />
          </button>
        )}
        {online && !mini && portfolioPill && (
          <button onClick={() => show(6)} className="agent-link portfolio-link">
            <Briefcase size={15} />
            Portfolio · {portfolioPill.profile} · {usd(portfolioPill.equity)}
            <ChevronRight size={14} />
          </button>
        )}
        <nav>
          {icons.map((Icon, i) => (
            <button
              key={i}
              aria-pressed={panel === i}
              onClick={() => show(panel === i ? -1 : i)}
            >
              <Icon size={16} />
              {pages[i]}
            </button>
          ))}
        </nav>
      </div>
      {panel >= 0 && (
        <section className="window workspace" ref={details}>
          <header>
            <button onClick={() => open(-1)} aria-label="Close workspace">
              <ChevronLeft size={18} />
            </button>
            <h2>{pages[panel]}</h2>
            <small>TradingYote</small>
          </header>
          {panel === 0 && data && current && (
            <>
              <div className="stats">
                <Stat label="Realized" value={usd(sum("realized"))} />
                <Stat label="Unrealized" value={usd(sum("unrealized"))} />
                <Stat label="Drawdown" value={usd(data.drawdown)} />
              </div>
              <SessionChart
                key={data.started}
                trace={trace}
                data={data}
                online={online}
              />
              {data.mode === "paper" && <ResearchStatus />}
              <div className="tabs">
                {data.items.map((item, i) => (
                  <button
                    key={i}
                    aria-pressed={active === i}
                    onClick={() => select(i)}
                  >
                    {coins[i]} <strong>{fmt(item.inventory)}</strong>
                  </button>
                ))}
              </div>
              <div className="visual">
                <Depth item={current} />
                <div className="gauges">
                  <h3>
                    Latency <small>µs</small>
                  </h3>
                  <div className="lat">
                    <span />
                    <small>p50</small>
                    <small>p99</small>
                    <small>p99.9</small>
                  </div>
                  {[data.decision, data.inference].map((values, i) => (
                    <div key={i}>
                      <div className="lat">
                        <small>{i ? "Inference" : "Decision"}</small>
                        {values.map((v, j) => (
                          <span key={j}>{v.toFixed(1)}</span>
                        ))}
                      </div>
                      <progress max={100} value={values[1]} />
                    </div>
                  ))}
                </div>
              </div>
              <div className="flex justify-between items-center">
                <h3>Recent fills</h3>
                <small>UTC · USDT</small>
              </div>
              <div className="table">
                <table>
                  <thead>
                    <tr>
                      {[
                        "Time",
                        "Asset",
                        "Side",
                        "Quantity",
                        "Price",
                        "Fee",
                      ].map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent.map((f) => (
                      <tr key={f.id}>
                        <td>{stamp(f.ts)}</td>
                        <td>{f.symbol.slice(0, 3)}</td>
                        <td className={f.qty > 0 ? "green" : "red"}>
                          {f.qty > 0 ? "Buy" : "Sell"}
                        </td>
                        <td>{fmt(Math.abs(f.qty))}</td>
                        <td>{fmt(f.price)}</td>
                        <td>{f.fee.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {!data.fills && (
                  <div className="empty">Waiting for the first fill</div>
                )}
              </div>
            </>
          )}
          {panel === 0 && !data && (
            <div className="empty">Waiting for the engine</div>
          )}
          {panel === 1 && (
            <>
              <div className="flex justify-between items-center gap-3">
                <h3>Market replay</h3>
                <div className="flex flex-wrap justify-end items-center gap-x-4 gap-y-1">
                  <button
                    type="button"
                    style={{ color: "#53ed9d", fontSize: 13, fontWeight: 550 }}
                    onClick={() => show(6)}
                  >
                    4h Portfolio backtest →
                  </button>
                  <a
                    style={{ color: "#ff90ab", fontSize: 13 }}
                    href="/bull.html"
                    target="_blank"
                    rel="noopener"
                  >
                    Bull market lab ↗
                  </a>
                  <a
                    style={{ color: "#ff90ab", fontSize: 13 }}
                    href="/forward.html"
                    target="_blank"
                    rel="noopener"
                  >
                    Forward test ↗
                  </a>
                  <a
                    style={{ color: "#ff90ab", fontSize: 13 }}
                    href="/swarm.html"
                    target="_blank"
                    rel="noopener"
                  >
                    Swarm vs hold ↗
                  </a>
                  <a
                    style={{ color: "#ff90ab", fontSize: 13 }}
                    href="/spot.html"
                    target="_blank"
                    rel="noopener"
                  >
                    Spot research ↗
                  </a>
                  <a
                    style={{ color: "#ff90ab", fontSize: 13 }}
                    href="/study.html"
                    target="_blank"
                    rel="noopener"
                  >
                    Historical study ↗
                  </a>
                </div>
              </div>
              <div className="tabs three my-4">
                <button
                  aria-pressed={source === "synthetic"}
                  onClick={() => {
                    changeSource("synthetic");
                    result(undefined);
                  }}
                >
                  Synthetic
                </button>
                <button
                  disabled={!data?.recorded}
                  title={
                    data?.recorded
                      ? "Replay local CSV"
                      : "Set REPLAY_CSV before starting the gateway"
                  }
                  aria-pressed={source === "recorded"}
                  onClick={() => {
                    changeSource("recorded");
                    pair("both");
                    result(undefined);
                  }}
                >
                  Binance recording
                </button>
                <button
                  aria-pressed={source === "minutes"}
                  disabled={!data?.historyAvailable}
                  onClick={() => {
                    changeSource("minutes");
                    pair("BTCUSDT");
                    result(undefined);
                  }}
                >
                  1m history
                </button>
              </div>
              {source === "minutes" ? (
                <p>
                  August 2017 – December 2026 · Saved minute results. Flow
                  replaces missing depth. Next-open orders, 0.30% stop, 0.60%
                  target.
                </p>
              ) : (
                <p>
                  {source === "synthetic"
                    ? "Seed 73 · Synthetic prices"
                    : "Local CSV · Recorded prices"}{" "}
                  · Simulated orders with a 1 bp maker fee and 0.2 bps of
                  slippage on taker fills.
                </p>
              )}
              <label>
                Research model
                <select
                  aria-label="Research model"
                  value={model}
                  onChange={(e) => {
                    setModel(e.target.value);
                    result(undefined);
                  }}
                >
                  <option value="alpha">Recurrent · Paper baseline</option>
                  <option value="hybrid">LSTM + GRU</option>
                  <option value="agreement">
                    Ensemble · Agreement weighted
                  </option>
                </select>
              </label>
              <div className="inputs">
                <label>
                  Market
                  <select
                    value={symbol}
                    onChange={(e) => {
                      pair(e.target.value);
                      result(undefined);
                    }}
                  >
                    <option>BTCUSDT</option>
                    <option>ETHUSDT</option>
                    {source !== "minutes" && <option value="both">Both</option>}
                  </select>
                </label>
                {source === "synthetic" ? (
                  <label>
                    Ticks
                    <select
                      value={ticks}
                      onChange={(e) => size(+e.target.value)}
                    >
                      {[5000, 20000, 50000].map((x) => (
                        <option key={x}>{x}</option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <label>
                    Ticks
                    <select disabled>
                      <option>All</option>
                    </select>
                  </label>
                )}
                <label>
                  Taker fee
                  <select
                    disabled={source === "minutes"}
                    value={source === "minutes" ? 3 : fee}
                    onChange={(e) => cost(+e.target.value)}
                  >
                    {[1, 3, 10].map((x) => (
                      <option key={x} value={x}>
                        {x} bps
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <button
                className="primary"
                disabled={busy}
                onClick={() => {
                  result(undefined);
                  run(
                    send(source === "minutes" ? "minutes" : "backtest", {
                      model,
                      symbol,
                      ticks,
                      fee,
                      source,
                      passive: data?.passive,
                      single: data?.single,
                      threshold: data?.threshold,
                    }),
                  );
                }}
              >
                {busy ? (
                  <LoaderCircle className="animate-spin" size={17} />
                ) : (
                  <Play size={15} />
                )}
                {source === "minutes" ? "View results" : "Run backtest"}
              </button>
              {report && (
                <>
                  <p>
                    {report.model === "alpha"
                      ? "Recurrent"
                      : report.model === "hybrid"
                        ? "LSTM + GRU"
                        : "Ensemble"}{" "}
                    · {report.symbol === "both" ? "BTC + ETH" : report.symbol} ·{" "}
                    {fmt(report.ticks)}{" "}
                    {report.source === "minutes" ? "bars" : "ticks"} ·{" "}
                    {report.fee} bps taker · {usd(report.fees)} fees
                  </p>
                  <div className="stats">
                    <Stat label="Net PnL" value={usd(report.pnl)} />
                    <Stat
                      label="Max drawdown"
                      value={usd(report.max_drawdown)}
                    />
                    <Stat
                      label="Win rate"
                      value={(100 * report.win_rate).toFixed(1) + "%"}
                    />
                  </div>
                  <Curve values={report.curve} />
                  {report.capital_usdt && (
                    <p>
                      Simulated balance {usd(report.capital_usdt)} →{" "}
                      {usd(report.capital_usdt + report.pnl)} ·{" "}
                      {fmt(report.stops)} stops · {fmt(report.take_profits)}{" "}
                      targets
                    </p>
                  )}
                  <div className="stats">
                    <Stat label="Sharpe" value={report.sharpe.toFixed(4)} />
                    <Stat label="Sortino" value={report.sortino.toFixed(4)} />
                    <Stat
                      label="Profit factor"
                      value={report.profit_factor?.toFixed(2) ?? "—"}
                    />
                    <Stat label="Fills" value={fmt(report.fills)} />
                    <Stat
                      label="Holding time"
                      value={report.avg_holding_s.toFixed(2) + " s"}
                    />
                    <Stat
                      label="Decision p99"
                      value={report.tick_to_trade_us.p99 + " µs"}
                    />
                  </div>
                </>
              )}
            </>
          )}
          {panel === 6 && <PortfolioPanel />}
          {panel === 5 && <Lab />}
          {panel === 4 && <Agent data={data} online={online} />}
          {panel === 3 && <Plan />}
          {panel === 2 && (
            <>
              <h3>Strategy</h3>
              <fieldset disabled={!online || data?.killed}>
                <div
                  className="inputs"
                  style={{ gridTemplateColumns: "1fr 1fr" }}
                >
                  <label>
                    Stop loss
                    <select
                      aria-label="Stop loss"
                      value={data?.stopBps ?? 30}
                      onChange={(e) => send("sl" + e.target.value)}
                    >
                      {[10, 20, 30].map((v) => (
                        <option key={v} value={v}>
                          {(v / 100).toFixed(2)}%
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Take profit
                    <select
                      aria-label="Take profit"
                      value={data?.takeBps ?? 60}
                      onChange={(e) => send("tp" + e.target.value)}
                    >
                      {[30, 60, 90].map((v) => (
                        <option key={v} value={v}>
                          {(v / 100).toFixed(2)}%
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <small>
                  Bid triggers relative to entry. Fills can differ. These
                  settings reset on restart.
                </small>
                <Switch
                  label="Single position"
                  hint="Hold one asset at a time. Wait two seconds before signal exits."
                  on={!!data?.single}
                  act={() => send(data?.single ? "dual" : "single")}
                />
                <Switch
                  label="Passive entries and exits"
                  hint="Join the queue for moderate signals."
                  on={!!data?.passive}
                  act={() => send(data?.passive ? "taker" : "maker")}
                />
                <Switch
                  label="Higher confidence"
                  hint="Raise the entry threshold from 68% to 80%."
                  on={data?.threshold === 0.8}
                  act={() =>
                    send(data?.threshold === 0.8 ? "normal" : "strict")
                  }
                />
                <button
                  className="primary neutral"
                  onClick={() => send(data?.enabled ? "pause" : "resume")}
                >
                  {data?.enabled ? <Pause size={16} /> : <Play size={16} />}
                  {data?.enabled ? "Pause" : "Resume"} strategy
                </button>
              </fieldset>
              <h3>Emergency stop</h3>
              <p>
                Cancel working orders, attempt to flatten both assets and latch
                the risk switch until restart.
              </p>
              <button
                className="primary"
                disabled={!online || data?.killed}
                onClick={() => confirm(true)}
              >
                <Power size={16} />
                {data?.killed ? "Engine halted" : "Stop & flatten"}
              </button>
              {data?.killed && (
                <p>
                  {data.items.some((row) => row.pending || row.inventory)
                    ? "Exposure unresolved. Check orders immediately."
                    : "Both assets flat. Restart required."}
                </p>
              )}
            </>
          )}
        </section>
      )}
      {notice && (
        <div role="alert" className="toast">
          {notice}
        </div>
      )}
      {modal && (
        <div
          className="overlay"
          onKeyDown={(e) => {
            if (e.key === "Escape") confirm(false);
          }}
        >
          <div
            className="window dialog"
            role="alertdialog"
            aria-modal="true"
            aria-label="Stop and flatten"
          >
            <TriangleAlert className="red" />
            <h2>Stop and flatten?</h2>
            <p>
              This will stop the {label.toLowerCase()} strategy for both assets.
              Check that inventory reaches zero before you restart.
            </p>
            <div className="flex gap-3">
              <button
                className="primary neutral"
                autoFocus
                onClick={() => confirm(false)}
              >
                Cancel
              </button>
              <button
                className="primary"
                onClick={() => {
                  send("kill", { confirm: "FLATTEN" });
                  confirm(false);
                }}
              >
                Confirm stop
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

function Plan() {
  const [initial, setInitial] = useState(500),
    [jan, setJan] = useState(10000),
    [monthly, setMonthly] = useState(0),
    [fx, setFx] = useState(1.2825);
  const target = 1e6;
  function needed(extra: number) {
    let low = -0.95,
      high = 10;
    for (let i = 0; i < 85; i++) {
      const mid = (low + high) / 2;
      let balance = initial;
      for (let m = 1; m <= 120; m++)
        balance =
          balance * (1 + mid) ** (1 / 12) + monthly + (m === 1 ? extra : 0);
      if (balance * fx < target) low = mid;
      else high = mid;
    }
    return fx <= 0 || high > 9.99 ? "—" : (high * 100).toFixed(1) + "%";
  }
  return (
    <>
      <h3>Ten-year goal</h3>
      <div className="number" style={{ fontSize: "clamp(32px,6vw,52px)" }}>
        $1,000,000
      </div>
      <p>
        Required compound returns for an ending balance in USD. Adjust your
        assumptions locally. This calculation never changes orders or trading
        limits.
      </p>
      <div className="inputs plan">
        {(
          [
            ["Starting amount (£)", initial, setInitial],
            ["Optional January top-up (£)", jan, setJan],
            ["Monthly addition (£)", monthly, setMonthly],
            ["USD per GBP", fx, setFx],
          ] as const
        ).map(([name, value, change]) => (
          <label key={name}>
            {name}
            <input
              type="number"
              step="any"
              min={0}
              value={value}
              onChange={(e) => change(Math.max(0, Number(e.target.value)))}
            />
          </label>
        ))}
      </div>
      <div className="inputs plan">
        <Stat label="Annual rate without top-up" value={needed(0)} />
        <Stat label="Annual rate with top-up" value={needed(jan)} />
      </div>
      <p>
        Assumes monthly compounding, a fixed exchange rate, a possible top-up
        after month one, and end-of-month contributions. Excludes taxes and
        currency conversion costs.
      </p>
      <p className="amber">
        These are required rates, not a forecast. The legacy 1m tick baseline
        lost money after fees; open Portfolio for the 4-hour walk-forward
        strategy (+15.4% to +30.7% historical CAGR, zero leverage).
      </p>
    </>
  );
}
function Agent({ data, online }: { data?: Frame; online: boolean }) {
  const [selected, choose] = useState(0);
  const report = data?.agent;
  const active = coins[selected];
  if (!online || !data) return <p>Waiting for the local engine.</p>;
  if (!data.agentEnabled)
    return (
      <>
        <h3>Local research is off</h3>
        <p>
          Start the local paper engine with <code>./yote start</code> to run
          Qwen on this Mac. Synthetic replays use the original strategy.
        </p>
      </>
    );
  if (!report || newsState(data) !== "ready")
    return (
      <>
        <h3>
          {newsState(data) === "expired"
            ? "News report expired"
            : report
              ? "Research unavailable"
              : "Reviewing the news…"}
        </h3>
        <p>
          New entries are on hold. Existing positions retain their exit rules.
        </p>
        <p>
          {newsState(data) === "expired"
            ? "The worker checks for fresh news automatically. The previous report can no longer approve entries."
            : report
              ? "Check the local oMLX service and available public feeds. The agent retries automatically."
              : "Qwen is checking recent articles about Bitcoin and Ethereum."}
        </p>
      </>
    );
  const evidence = report.evidence.filter((row) =>
    row.source.startsWith("X ")
      ? row.scores[active] !== 0 || row.assets?.includes(active)
      : (selected ? /\b(ether|eth|ethereum)\b/i : /\b(bitcoin|btc)\b/i).test(
          row.title,
        ),
  );
  return (
    <div className="research">
      <div className="flex items-center justify-between gap-2">
        <h3>Local Qwen</h3>
        <small>Reviewed {stamp(1000 * report.at)} UTC</small>
      </div>
      <small>
        {report.model} · {report.evidence.length} items · {report.pages} pages
        read
      </small>
      <div className="research-cards">
        {coins.map((a, i) => {
          const r = report.assets[a];
          return (
            <button
              key={a}
              onClick={() => choose(i)}
              aria-pressed={i === selected}
            >
              <span>
                <Pair i={i} />
                {a}
              </span>
              <strong
                className={r.score > 0 ? "green" : r.score < 0 ? "red" : ""}
              >
                {r.score > 0 ? "+" : ""}
                {r.score.toFixed(2)}
              </strong>
              <em>{data.entryMask & (1 << i) ? "Eligible" : "Hold"}</em>
              <small>
                {r.positive} of {r.publishers} sources positive
              </small>
            </button>
          );
        })}
      </div>
      <p className="summary">{report.assets[active].summary}</p>
      <p>
        New {active} entries need a score of at least +0.25, two positive
        publishers and a qualifying tick signal. Existing positions keep their
        exits.
      </p>
      <div className="stats">
        <Stat label="Vetoed signals" value={compact(data.vetoes)} />
        <Stat
          label={active + " X items"}
          value={String(report.assets[active].social)}
        />
        <Stat label="Expires UTC" value={stamp(report.until * 1000)} />
      </div>
      <div className="flex items-center justify-between">
        <h3>{active} evidence</h3>
        <small>Last 12 hours · {evidence.length} items</small>
      </div>
      <div className="evidence">
        {evidence.map((row) => (
          <a
            key={row.url}
            target="_blank"
            rel="noreferrer noopener"
            href={
              /^https:\/\/(www\.)?(decrypt\.co|theblock\.co|coindesk\.com|bitcoinmagazine\.com|twitter\.com|x\.com)\//.test(
                row.url,
              )
                ? row.url
                : undefined
            }
          >
            <b
              className={
                row.scores[active] > 0
                  ? "green"
                  : row.scores[active] < 0
                    ? "red"
                    : ""
              }
            >
              {row.scores[active] > 0
                ? "↗"
                : row.scores[active] < 0
                  ? "↘"
                  : "–"}
            </b>
            <span>
              {row.title}
              <small>
                {row.source} · {stamp(1000 * row.at)} UTC
              </small>
            </span>
            <ArrowUpRight size={14} />
          </a>
        ))}
      </div>
      <small>
        {Object.entries(report.feeds)
          .map(([name, n]) => name + " " + (n ?? "offline"))
          .join(" · ")}
      </small>
      <p>
        Sentiment ranges from −1 to +1. X citations and imported posts carry up
        to 10% weight. Qwen’s summaries can be wrong.
      </p>
    </div>
  );
}
type LabState = {
  revision: number;
  balance: number;
  mills: number;
  used: number;
  busy: boolean;
  error?: string;
  rates: Record<string, number>;
  history: {
    id: string;
    at: number;
    action: string;
    change: number;
    detail: string;
  }[];
};
const services = [
  {
    id: "replay",
    title: "Backtest",
    note: "BTC & ETH · 40,000 synthetic ticks",
    icon: FlaskConical,
  },
  {
    id: "weights",
    title: "Model weights",
    note: "Recurrent, hybrid and ensemble · ONNX",
    icon: BrainCircuit,
  },
  {
    id: "training",
    title: "Training time",
    note: "One local training run · billed per second",
    icon: Activity,
  },
];
function Lab() {
  const [lab, setLab] = useState<LabState>();
  const [pending, working] = useState("");
  const [notice, setNotice] = useState("");
  const [choice, setChoice] = useState("");
  const selected = services.find((s) => s.id === choice);
  async function request(action: string) {
    working(action);
    setNotice("");
    try {
      const response = await fetch("/lab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action,
          revision: lab?.revision,
          mills: lab?.mills,
        }),
      });
      const data = await response.json();
      setLab(data);
      setChoice("");
      setNotice(data.error || "");
    } catch {
      setNotice(
        "Lab unavailable. Check that the local paper engine is running, then refresh.",
      );
    } finally {
      working("");
    }
  }
  useEffect(() => {
    void request("state");
  }, []);
  if (!lab)
    return (
      <div className="research">
        <p>{notice || "Loading local services…"}</p>
        {notice && (
          <button className="primary neutral" onClick={() => request("state")}>
            Refresh
          </button>
        )}
      </div>
    );
  const disabled = !!pending || lab.busy;
  const needed = lab.rates[choice];
  const money = (count: number) =>
    "£" + ((count * lab.mills) / 1000).toFixed(count === 1 ? 3 : 2);
  const rate = money(1).replace(/0$/, "");
  return (
    <div className="lab">
      <div className="lab-hero">
        <div className="flex items-center gap-3">
          <img alt="¥" src="/yote.svg" height="48" width="48" />
          <div>
            <h3>YoteCoin</h3>
            <small>Local demo · No payments</small>
          </div>
        </div>
        <div className="flex items-center justify-between gap-3">
          <div>
            <small>Demo credits</small>
            <strong>
              {fmt(lab.balance)} <em>YOTE</em>
            </strong>
          </div>
          <div>
            <small>Simulated price</small>
            <strong>
              {rate} <em>/ YOTE</em>
            </strong>
          </div>
        </div>
        <button
          className="primary"
          disabled={disabled}
          onClick={() => request("demo")}
        >
          Add 1,000 demo YOTE · {money(1000)} simulated
        </button>
      </div>
      <div className="lab-info">
        <span>{fmt(lab.used)} redeemed in 24h</span>
        <button disabled={!!pending} onClick={() => request("state")}>
          Refresh
        </button>
      </div>
      <details>
        <summary>How the price works</summary>
        <p>
          Start at £0.01 per demo YOTE. Every 1,000 credits spent locally over
          the past 24 hours adds £0.001, capped at £0.02. Adding credits has no
          effect on demand. This is an illustrative local service pricing model.
          No real wallet, on-chain transfer, or market valuation is involved.
        </p>
      </details>
      <h3>Research services</h3>
      {services.map(({ id, title, note, icon: Icon }) => (
        <button
          key={id}
          className="service"
          aria-pressed={choice === id}
          disabled={disabled}
          onClick={() => {
            setNotice("");
            setChoice(choice === id ? "" : id);
          }}
        >
          <Icon size={19} />
          <span>
            {title}
            <small>{note}</small>
          </span>
          <span>
            {fmt(lab.rates[id])} YOTE{id === "training" ? "/h" : ""}
            <small>
              {money(lab.rates[id])}
              {id === "training" ? "/h" : ""}
            </small>
          </span>
          <ChevronRight size={15} />
        </button>
      ))}
      {selected && (
        <div className="redeem">
          <h3>{selected.title}</h3>
          <p>
            {choice === "training"
              ? "Run a trial on 12,000 synthetic ticks. You need 1,000 available credits. Only elapsed time is deducted, rounded up to one whole YOTE, with a one-hour limit. The running strategy stays unchanged."
              : "Redeem " +
                needed +
                " demo credits for a local ZIP. The models were trained on synthetic data and lost money in historical tests."}
          </p>
          {needed > lab.balance && (
            <small className="amber">
              Add {fmt(needed - lab.balance)} more demo credits to continue.
            </small>
          )}
          <div className="flex gap-3">
            <button
              className="primary neutral"
              disabled={disabled}
              onClick={() => setChoice("")}
            >
              Cancel
            </button>
            <button
              className="primary"
              disabled={disabled || needed > lab.balance}
              onClick={() => request(choice)}
            >
              {pending ? "Working…" : "Run demo job"}
            </button>
          </div>
        </div>
      )}
      {notice && (
        <p className="amber" role="alert">
          {notice}
        </p>
      )}
      {lab.busy && <p>A job is running. Refresh to check the receipt.</p>}
      {lab.history.length > 0 && (
        <>
          <h3>Local receipts</h3>
          <div className="receipts">
            {lab.history.map((e) => (
              <div key={e.id}>
                <span>
                  {e.detail}
                  <small>
                    {stamp(e.at)} UTC · {e.change > 0 ? "+" : ""}
                    {fmt(e.change)} YOTE
                  </small>
                </span>
                {e.change < 0 && (
                  <a href={"/lab/" + e.id + ".zip"} download>
                    Download ZIP
                  </a>
                )}
              </div>
            ))}
          </div>
        </>
      )}
      <p>
        Demo balances stay on this Mac. No wallet is connected. No tokens move.
        Model performance is unproven.
      </p>
    </div>
  );
}
