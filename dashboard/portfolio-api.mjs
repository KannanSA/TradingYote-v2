// Local portfolio bot control and simulation API. No real exchange or wallet write paths.
import {
  closeSync,
  existsSync,
  fstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { randomUUID } from "node:crypto";
import { join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";

const execFileAsync = promisify(execFile);

const VALID_PROFILES = ["conservative", "balanced", "growth"];
const SIMPLE_ACTIONS = new Set([
  "pause",
  "resume",
  "flatten",
  "refresh",
  "reset",
]);
const VALID_SIM_STARTS = [
  "2018-01-01",
  "2018-07-01",
  "2020-01-01",
  "2022-01-01",
  "2025-01-01",
];
const MAX_BODY_BYTES = 4096;
const BOT_FRESH_MS = 15000;
const BOT_ACK_WAIT_MS = 1500;
const BOT_ACK_POLL_MS = 40;
const SIM_TIMEOUT_MS = 30000;
const SIM_MAX_BUFFER = 2 * 1024 * 1024;
const DEFAULT_CAPITAL = 641.25;

function round6(v) {
  return Math.round(v * 1e6) / 1e6;
}

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e?.code === "EPERM";
  }
}

function isBotAlive(raw) {
  if (!raw || typeof raw !== "object") return false;
  const updated = Number(raw.updated_at);
  if (!Number.isFinite(updated) || updated <= 0) return false;
  const updatedMs = updated < 1e11 ? updated * 1000 : updated;
  if (Date.now() - updatedMs > BOT_FRESH_MS) return false;
  if (!Number.isInteger(raw.bot_pid) || raw.bot_pid <= 0) return false;
  return isPidAlive(raw.bot_pid);
}

function makeDefaultState(capital = DEFAULT_CAPITAL, overrides = {}) {
  const now = Date.now();
  return {
    schema_version: 1,
    bot_status: "standby",
    status: "standby",
    mode: "paper",
    market_source: "synthetic",
    active_profile: "balanced",
    profile: "balanced",
    allow_carry: false,
    use_qwen: true,
    paused: false,
    killed: false,
    starting_capital: capital,
    equity: capital,
    cash: capital,
    pnl_usdt: 0,
    pnl_pct: 0,
    peak_equity: capital,
    drawdown_pct: 0,
    max_drawdown_pct: 0,
    total_fees: 0,
    total_slippage: 0,
    fills_count: 0,
    benchmark_start_btc: 0,
    benchmark_buy_hold_pct: 0,
    regime: {
      label: "standby",
      trend_score: 0,
      vol_annualized: 0,
      vol_regime: "normal",
      dd_scale: 1.0,
      qwen_btc_score: 0,
      qwen_eth_score: 0,
      qwen_multiplier: 1.0,
      qwen_state: "idle",
    },
    positions: {
      BTC: {
        symbol: "BTCUSDT",
        qty: 0,
        price: 0,
        notional: 0,
        avg_entry: 0,
        unrealized_pnl: 0,
        realized_pnl: 0,
      },
      ETH: {
        symbol: "ETHUSDT",
        qty: 0,
        price: 0,
        notional: 0,
        avg_entry: 0,
        unrealized_pnl: 0,
        realized_pnl: 0,
      },
      CARRY: {
        symbol: "BTC_ETH_BASIS",
        notional: 0,
        funding_rate_8h_bps: 0,
        annualized_yield_pct: 0,
        accrued_funding_usdt: 0,
        active: false,
      },
    },
    target_weights: { btc: 0, eth: 0, carry: 0, cash: 1.0 },
    actual_weights: { btc: 0, eth: 0, carry: 0, cash: 1.0 },
    sleeves: {
      trend: {
        name: "Dual-Horizon Trend",
        btc_signal: 0,
        eth_signal: 0,
        target_btc_w: 0,
        target_eth_w: 0,
        status: "flat",
        reason: "Waiting for portfolio bot telemetry",
      },
      momentum_rotation: {
        name: "BTC/ETH Momentum Rotation",
        btc_signal: 0,
        eth_signal: 0,
        leader: "CASH",
        target_btc_w: 0,
        target_eth_w: 0,
        status: "flat",
        reason: "Waiting for portfolio bot telemetry",
      },
      rebound: {
        name: "Uptrend Pullback Rebound",
        btc_signal: 0,
        eth_signal: 0,
        target_btc_w: 0,
        target_eth_w: 0,
        status: "flat",
        reason: "Waiting for portfolio bot telemetry",
      },
      carry: {
        name: "Delta-Neutral Funding Carry",
        btc_funding_8h_bps: 0,
        eth_funding_8h_bps: 0,
        target_carry_w: 0,
        status: "inactive",
        reason: "Waiting for portfolio bot telemetry",
      },
      risk_overlay: {
        name: "Vol Target & DD Control",
        target_vol_pct: 18.0,
        realized_vol_pct: 0,
        vol_scalar: 1.0,
        dd_scalar: 1.0,
        gross_cap: 1.0,
        status: "normal",
        reason: "Standby",
      },
    },
    last_command_id: null,
    last_bar_ts: 0,
    started_at: now,
    updated_at: 0,
    bot_pid: null,
    ...overrides,
  };
}

function normalizeState(raw) {
  const base = makeDefaultState();
  if (!raw || typeof raw !== "object") return base;
  const activeProfile = VALID_PROFILES.includes(raw.active_profile)
    ? raw.active_profile
    : VALID_PROFILES.includes(raw.profile)
      ? raw.profile
      : base.active_profile;
  const botStatus =
    typeof raw.bot_status === "string"
      ? raw.bot_status
      : typeof raw.status === "string"
        ? raw.status
        : base.bot_status;
  return {
    ...base,
    ...raw,
    active_profile: activeProfile,
    profile: activeProfile,
    bot_status: botStatus,
    status: botStatus,
    regime: { ...base.regime, ...(raw.regime || {}) },
    positions: {
      BTC: { ...base.positions.BTC, ...(raw.positions?.BTC || {}) },
      ETH: { ...base.positions.ETH, ...(raw.positions?.ETH || {}) },
      CARRY: { ...base.positions.CARRY, ...(raw.positions?.CARRY || {}) },
    },
    target_weights: {
      ...base.target_weights,
      ...(raw.target_weights || {}),
    },
    actual_weights: {
      ...base.actual_weights,
      ...(raw.actual_weights || {}),
    },
    sleeves: {
      trend: { ...base.sleeves.trend, ...(raw.sleeves?.trend || {}) },
      momentum_rotation: {
        ...base.sleeves.momentum_rotation,
        ...(raw.sleeves?.momentum_rotation || {}),
      },
      rebound: {
        ...base.sleeves.rebound,
        ...(raw.sleeves?.rebound || raw.sleeves?.pullback || {}),
      },
      carry: { ...base.sleeves.carry, ...(raw.sleeves?.carry || {}) },
      risk_overlay: {
        ...base.sleeves.risk_overlay,
        ...(raw.sleeves?.risk_overlay || {}),
      },
    },
  };
}

function readJsonSafe(filePath) {
  if (!existsSync(filePath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(filePath, "utf8"));
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function readJsonlTail(filePath, maxLines) {
  if (!existsSync(filePath)) return [];
  try {
    const fd = openSync(filePath, "r");
    let text;
    try {
      const { size } = fstatSync(fd);
      if (size === 0) return [];
      const maxBytes = Math.min(size, Math.max(maxLines * 1024, 262144));
      const start = size - maxBytes;
      const buf = Buffer.allocUnsafe(maxBytes);
      const bytesRead = readSync(fd, buf, 0, maxBytes, start);
      text = buf.toString("utf8", 0, bytesRead);
      if (start > 0) {
        const nl = text.indexOf("\n");
        text = nl >= 0 ? text.slice(nl + 1) : "";
      }
    } finally {
      closeSync(fd);
    }
    const items = [];
    for (const line of text.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        items.push(JSON.parse(trimmed));
      } catch {
        // Ignore partial or malformed lines during concurrent appends.
      }
    }
    return items.length > maxLines ? items.slice(-maxLines) : items;
  } catch {
    return [];
  }
}

function validateAction(input) {
  if (!input || typeof input !== "object" || typeof input.action !== "string") {
    return { error: "Action is required." };
  }
  const { action, value } = input;
  if (SIMPLE_ACTIONS.has(action)) {
    if (action === "reset" && value !== undefined && value !== null) {
      if (
        typeof value !== "number" ||
        !Number.isFinite(value) ||
        value < 100 ||
        value > 1000000
      ) {
        return {
          error: "Capital must be a finite number between 100 and 1000000.",
        };
      }
      return { action, value };
    }
    return { action, value: null };
  }
  if (action === "profile") {
    if (typeof value !== "string" || !VALID_PROFILES.includes(value)) {
      return {
        error: "Profile must be one of: conservative, balanced, growth.",
      };
    }
    return { action, value };
  }
  if (action === "carry" || action === "qwen") {
    if (typeof value !== "boolean") {
      return { error: `${action} value must be a boolean.` };
    }
    return { action, value };
  }
  if (action === "capital") {
    if (
      typeof value !== "number" ||
      !Number.isFinite(value) ||
      value < 100 ||
      value > 1000000
    ) {
      return {
        error: "Capital must be a finite number between 100 and 1000000.",
      };
    }
    return { action, value };
  }
  return { error: "Unknown action." };
}

function validateSimulation(input) {
  if (!input || typeof input !== "object") {
    return { error: "Simulation parameters required." };
  }
  const profile = input.profile ?? "balanced";
  const capital = input.capital ?? DEFAULT_CAPITAL;
  const carry =
    input.carry !== undefined
      ? input.carry
      : input.allow_carry !== undefined
        ? input.allow_carry
        : false;
  const stress =
    input.stress !== undefined
      ? input.stress
      : input.stress_costs !== undefined
        ? input.stress_costs
        : false;
  const start =
    input.start !== undefined
      ? input.start
      : input.start_date !== undefined
        ? input.start_date
        : "2018-07-01";

  if (typeof profile !== "string" || !VALID_PROFILES.includes(profile)) {
    return {
      error: "Profile must be one of: conservative, balanced, growth.",
    };
  }
  if (
    typeof capital !== "number" ||
    !Number.isFinite(capital) ||
    capital < 100 ||
    capital > 1000000
  ) {
    return {
      error: "Capital must be a finite number between 100 and 1000000.",
    };
  }
  if (typeof carry !== "boolean") {
    return { error: "carry must be a boolean." };
  }
  if (typeof stress !== "boolean") {
    return { error: "stress must be a boolean." };
  }
  if (typeof start !== "string" || !VALID_SIM_STARTS.includes(start)) {
    return {
      error:
        "start must be one of: 2018-01-01, 2018-07-01, 2020-01-01, 2022-01-01, 2025-01-01.",
    };
  }
  return { profile, capital, carry, stress, start };
}

async function readJsonBody(req, maxBytes = MAX_BODY_BYTES) {
  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > maxBytes) {
      const err = new Error("Payload too large");
      err.status = 403;
      throw err;
    }
    chunks.push(buf);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  try {
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      const err = new Error("JSON object required");
      err.status = 400;
      throw err;
    }
    return parsed;
  } catch (e) {
    if (e?.status) throw e;
    const err = new Error("Invalid JSON");
    err.status = 400;
    throw err;
  }
}

export function createPortfolioApi(repoRoot, customDir) {
  const root = resolve(repoRoot);
  const folder = resolve(customDir || join(root, "work", "portfolio"));
  const statePath = join(folder, "state.json");
  const tradesPath = join(folder, "trades.jsonl");
  const equityPath = join(folder, "equity.jsonl");
  const controlPath = join(folder, "control.json");
  const walkforwardPath = join(folder, "walkforward.json");

  let simulating = false;
  let actionQueue = Promise.resolve();

  function writeJsonAtomic(filePath, data) {
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    const tmp = `${filePath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
    writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", { mode: 0o600 });
    renameSync(tmp, filePath);
  }

  function truncateFileAtomic(filePath) {
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    const tmp = `${filePath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
    writeFileSync(tmp, "", { mode: 0o600 });
    renameSync(tmp, filePath);
  }

  function getSnapshot() {
    const rawState = readJsonSafe(statePath);
    const botAlive = isBotAlive(rawState);
    const state = normalizeState(rawState);
    const trades = readJsonlTail(tradesPath, 60).reverse();
    const equity_series = readJsonlTail(equityPath, 300);
    const walkforward = readJsonSafe(walkforwardPath);
    return {
      state,
      bot_alive: botAlive,
      trades,
      equity_series,
      walkforward,
      simulating,
    };
  }

  function applyDirectFallback(action, value, commandId, botAlive) {
    const current = normalizeState(readJsonSafe(statePath));
    let next = current;

    if (action === "pause") {
      next.paused = true;
      next.bot_status = "paused";
      next.status = "paused";
    } else if (action === "resume") {
      next.paused = false;
      next.killed = false;
      const st = botAlive ? "running" : "standby";
      next.bot_status = st;
      next.status = st;
    } else if (action === "profile") {
      next.active_profile = value;
      next.profile = value;
    } else if (action === "carry") {
      next.allow_carry = value;
      if (!value && next.sleeves?.carry && !next.positions?.CARRY?.active) {
        next.sleeves.carry.status = "disabled";
      }
    } else if (action === "qwen") {
      next.use_qwen = value;
    } else if (action === "capital") {
      const st = botAlive ? "running" : "standby";
      next = makeDefaultState(value, {
        active_profile: next.active_profile,
        profile: next.active_profile,
        allow_carry: next.allow_carry,
        use_qwen: next.use_qwen,
        mode: next.mode,
        market_source: next.market_source,
        paused: next.paused,
        killed: false,
        bot_status: next.paused ? "paused" : st,
        status: next.paused ? "paused" : st,
        bot_pid: next.bot_pid,
      });
      truncateFileAtomic(tradesPath);
      truncateFileAtomic(equityPath);
    } else if (action === "flatten") {
      for (const key of ["BTC", "ETH"]) {
        const pos = next.positions?.[key];
        if (pos) {
          pos.realized_pnl = round6(
            (pos.realized_pnl || 0) + (pos.unrealized_pnl || 0),
          );
          pos.qty = 0;
          pos.notional = 0;
          pos.unrealized_pnl = 0;
        }
      }
      if (next.positions?.CARRY) {
        next.positions.CARRY.notional = 0;
        next.positions.CARRY.active = false;
      }
      next.cash = round6(next.equity);
      next.target_weights = { btc: 0, eth: 0, carry: 0, cash: 1.0 };
      next.actual_weights = { btc: 0, eth: 0, carry: 0, cash: 1.0 };
      next.paused = true;
      next.bot_status = "paused";
      next.status = "paused";
      if (next.sleeves?.trend) {
        next.sleeves.trend.target_btc_w = 0;
        next.sleeves.trend.target_eth_w = 0;
        next.sleeves.trend.status = "flat";
      }
      if (next.sleeves?.momentum_rotation) {
        next.sleeves.momentum_rotation.target_btc_w = 0;
        next.sleeves.momentum_rotation.target_eth_w = 0;
        next.sleeves.momentum_rotation.status = "flat";
      }
      if (next.sleeves?.carry) {
        next.sleeves.carry.target_carry_w = 0;
        next.sleeves.carry.status = "inactive";
      }
    } else if (action === "reset") {
      const cap =
        typeof value === "number" && Number.isFinite(value) && value >= 100
          ? value
          : Number.isFinite(next.starting_capital) && next.starting_capital >= 100
            ? next.starting_capital
            : DEFAULT_CAPITAL;
      const st = botAlive ? "running" : "standby";
      next = makeDefaultState(cap, {
        active_profile: next.active_profile,
        profile: next.active_profile,
        allow_carry: next.allow_carry,
        use_qwen: next.use_qwen,
        mode: next.mode,
        market_source: next.market_source,
        paused: false,
        killed: false,
        bot_status: st,
        status: st,
        bot_pid: next.bot_pid,
      });
      truncateFileAtomic(tradesPath);
      truncateFileAtomic(equityPath);
    }

    next.last_command_id = commandId;
    writeJsonAtomic(statePath, next);
  }

  async function applyActionInternal(input) {
    const validated = validateAction(input);
    if (validated.error) {
      const err = new Error(validated.error);
      err.status = 400;
      throw err;
    }
    const { action, value } = validated;
    const now = Date.now();
    const prevRawState = readJsonSafe(statePath);
    const botAlive = isBotAlive(prevRawState);
    const currentState = normalizeState(prevRawState);
    const prevControl = readJsonSafe(controlPath);

    const prevDesired = prevControl?.desired || {
      paused: currentState.paused,
      killed: currentState.killed,
      active_profile: currentState.active_profile,
      allow_carry: currentState.allow_carry,
      use_qwen: currentState.use_qwen,
      starting_capital: currentState.starting_capital,
    };

    const desired = { ...prevDesired };
    let pendingOneShot = null;

    if (action === "pause") {
      desired.paused = true;
    } else if (action === "resume") {
      desired.paused = false;
      desired.killed = false;
    } else if (action === "profile") {
      desired.active_profile = value;
    } else if (action === "carry") {
      desired.allow_carry = value;
    } else if (action === "qwen") {
      desired.use_qwen = value;
    } else if (action === "capital") {
      desired.starting_capital = value;
      pendingOneShot = "capital";
    } else if (action === "flatten") {
      desired.paused = true;
      pendingOneShot = "flatten";
    } else if (action === "refresh") {
      pendingOneShot = "refresh";
    } else if (action === "reset") {
      if (typeof value === "number" && Number.isFinite(value) && value >= 100) {
        desired.starting_capital = value;
      }
      desired.paused = false;
      desired.killed = false;
      pendingOneShot = "reset";
    }

    const seq = (Number.isInteger(prevControl?.seq) ? prevControl.seq : 0) + 1;
    const commandId = `cmd-${now}-${randomUUID().slice(0, 8)}`;

    const control = {
      schema_version: 1,
      seq,
      command_id: commandId,
      action,
      value,
      issued_at: now,
      desired,
      pending_one_shot: pendingOneShot,
      acked_seq: Number.isInteger(prevControl?.acked_seq)
        ? prevControl.acked_seq
        : 0,
      acked_at: Number.isFinite(prevControl?.acked_at)
        ? prevControl.acked_at
        : 0,
    };

    writeJsonAtomic(controlPath, control);

    let botAcked = false;
    if (botAlive && process.env.NODE_ENV !== "test") {
      const deadline = Date.now() + BOT_ACK_WAIT_MS;
      while (Date.now() < deadline) {
        await sleep(BOT_ACK_POLL_MS);
        const updated = readJsonSafe(statePath);
        if (updated?.last_command_id === commandId) {
          botAcked = true;
          break;
        }
      }
    }

    if (!botAcked && (!botAlive || process.env.NODE_ENV === "test")) {
      applyDirectFallback(action, value, commandId, botAlive);
    }

    return getSnapshot();
  }

  function applyAction(input) {
    const next = actionQueue.then(() => applyActionInternal(input));
    actionQueue = next.catch(() => {});
    return next;
  }

  async function runSimulation(input) {
    const validated = validateSimulation(input);
    if (validated.error) {
      const err = new Error(validated.error);
      err.status = 400;
      throw err;
    }
    if (simulating) {
      const err = new Error("A portfolio simulation is already running.");
      err.status = 409;
      throw err;
    }

    const pythonBin = join(root, ".venv", "bin", "python");
    const scriptPath = join(root, "ml", "portfolio", "backtest.py");
    if (!existsSync(pythonBin) || !existsSync(scriptPath)) {
      const err = new Error("Portfolio simulator unavailable.");
      err.status = 503;
      throw err;
    }

    simulating = true;
    try {
      const { stdout } = await execFileAsync(
        pythonBin,
        [
          scriptPath,
          "--json",
          "--profile",
          validated.profile,
          "--capital",
          String(validated.capital),
          "--carry",
          validated.carry ? "1" : "0",
          "--stress",
          validated.stress ? "1" : "0",
          "--start",
          validated.start,
        ],
        {
          cwd: root,
          timeout: SIM_TIMEOUT_MS,
          maxBuffer: SIM_MAX_BUFFER,
          env: {
            PATH: process.env.PATH,
            HOME: process.env.HOME,
            PYTHONNOUSERSITE: "1",
            OMP_NUM_THREADS: "1",
          },
        },
      );
      return JSON.parse(stdout);
    } catch (e) {
      const err = new Error(
        e?.killed
          ? "Portfolio simulation timed out."
          : "Portfolio simulation failed.",
      );
      err.status = 500;
      throw err;
    } finally {
      simulating = false;
    }
  }

  async function handle(req, res, port) {
    const deny = () => res.writeHead(403).end();
    const sendJson = (status, data) => {
      res.setHeader("Content-Type", "application/json");
      res.writeHead(status).end(JSON.stringify(data));
    };

    try {
      res.setHeader("Cache-Control", "no-store");
      res.setHeader("X-Content-Type-Options", "nosniff");

      const host = req.headers.host;
      const remote = req.socket.remoteAddress;
      const isLoopback =
        remote === "127.0.0.1" ||
        remote === "::ffff:127.0.0.1" ||
        remote === "::1";
      if (
        !["127.0.0.1:" + port, "localhost:" + port].includes(host) ||
        !isLoopback
      ) {
        return deny();
      }

      if (!req.url || !req.url.startsWith("/") || req.url.startsWith("//")) {
        return deny();
      }
      const pathname = new URL(req.url, "http://localhost").pathname;

      if (pathname === "/api/portfolio") {
        if (
          (req.headers.origin && req.headers.origin !== "http://" + host) ||
          req.headers["sec-fetch-site"] === "cross-site"
        ) {
          return deny();
        }
        if (req.method !== "GET") {
          return res.writeHead(405, { Allow: "GET" }).end();
        }
        return sendJson(200, getSnapshot());
      }

      if (
        pathname === "/api/portfolio/action" ||
        pathname === "/api/portfolio/simulate"
      ) {
        const contentType = req.headers["content-type"]
          ?.split(";")[0]
          .trim()
          .toLowerCase();
        if (
          req.method !== "POST" ||
          req.headers.origin !== "http://" + host ||
          contentType !== "application/json"
        ) {
          return deny();
        }

        let input;
        try {
          input = await readJsonBody(req, MAX_BODY_BYTES);
        } catch (e) {
          if (e?.status === 403) return deny();
          return sendJson(400, { error: e?.message || "Invalid JSON" });
        }

        try {
          const result =
            pathname === "/api/portfolio/action"
              ? await applyAction(input)
              : await runSimulation(input);
          return sendJson(200, result);
        } catch (e) {
          const status = Number.isInteger(e?.status) ? e.status : 500;
          return sendJson(status, { error: e?.message || "Request failed" });
        }
      }

      return res.writeHead(404).end();
    } catch {
      if (!res.headersSent) res.writeHead(500).end();
    }
  }

  return { handle, getSnapshot, applyAction, runSimulation };
}
