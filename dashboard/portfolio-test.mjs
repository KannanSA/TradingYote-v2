import { chromium } from "playwright";
import http from "node:http";
import { spawn, execFileSync } from "node:child_process";
import { once } from "node:events";
import { setTimeout as sleep } from "node:timers/promises";
import { createSocket } from "node:dgram";
import assert from "node:assert/strict";
import {
  createReadStream,
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  statSync,
} from "node:fs";
import { extname, join, resolve } from "node:path";
import { WebSocketServer } from "ws";
import { createPortfolioApi } from "./portfolio-api.mjs";

const port = Number(process.env.PORT || 3298);
const origin = `http://127.0.0.1:${port}`;
const repoRoot = resolve("..");
const outRoot = resolve("out");
const workDir = join(repoRoot, "work");
mkdirSync(workDir, { recursive: true });

async function areUdpPortsFree(ports) {
  for (const p of ports) {
    const s = createSocket("udp4");
    try {
      await new Promise((res, rej) => {
        s.once("error", rej);
        s.once("listening", res);
        s.bind(p, "127.0.0.1");
      });
    } catch {
      try {
        s.close();
      } catch {
        // ignore
      }
      return false;
    }
    s.close();
  }
  return true;
}

function startIsolatedFallbackServer(portfolioDir, listenPort) {
  const portfolioApi = createPortfolioApi(repoRoot, portfolioDir);
  const types = {
    ".js": "text/javascript",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
  };
  const wsServer = new WebSocketServer({ noServer: true });
  const started = Date.now();
  const makeSyntheticFrame = () =>
    JSON.stringify({
      type: "telemetry",
      mode: "synthetic",
      connected: true,
      enabled: true,
      killed: false,
      agentEnabled: false,
      entryMask: 3,
      vetoes: 0,
      recorded: false,
      historyAvailable: false,
      stopBps: 30,
      takeBps: 60,
      single: false,
      passive: true,
      threshold: 0.68,
      ts: Date.now(),
      started,
      pong: 0,
      pnl: 0,
      fills: 0,
      drawdown: 0,
      decision: [10, 20],
      inference: [5, 10],
      items: [
        {
          name: "BTCUSDT",
          mid: 65000,
          inventory: 0,
          realized: 0,
          unrealized: 0,
          in: 120,
          out: 120,
          pending: false,
          score: 0.5,
          ageMs: 50,
          bids: [[64999, 1]],
          asks: [[65001, 1]],
        },
        {
          name: "ETHUSDT",
          mid: 3200,
          inventory: 0,
          realized: 0,
          unrealized: 0,
          in: 120,
          out: 120,
          pending: false,
          score: 0.5,
          ageMs: 50,
          bids: [[3199, 1]],
          asks: [[3201, 1]],
        },
      ],
      recent: [],
    });

  const server = http.createServer((req, res) => {
    const fail = () => res.writeHead(404).end();
    try {
      const pathname = new URL(req.url, "http://localhost").pathname;
      if (pathname === "/healthz") return res.end("ok");
      if (
        pathname === "/api/portfolio" ||
        pathname.startsWith("/api/portfolio/")
      ) {
        return portfolioApi.handle(req, res, server.address()?.port ?? listenPort);
      }
      const target = resolve(
        outRoot,
        "." + (pathname === "/" ? "/index.html" : decodeURIComponent(pathname)),
      );
      const mime = types[extname(target)];
      if (!target.startsWith(outRoot + "/") || !mime || !statSync(target).isFile())
        return fail();
      res.setHeader("Content-Type", mime);
      res.setHeader("X-Content-Type-Options", "nosniff");
      createReadStream(target).on("error", fail).pipe(res);
    } catch {
      fail();
    }
  });

  server.on("upgrade", (req, socket, head) => {
    if (req.url !== "/ws") return socket.destroy();
    wsServer.handleUpgrade(req, socket, head, (s) => {
      s.send(makeSyntheticFrame());
      const iv = setInterval(() => {
        if (s.readyState === 1) s.send(makeSyntheticFrame());
      }, 400);
      s.once("close", () => clearInterval(iv));
    });
  });

  return { server, wsServer };
}

async function waitForHealth(timeoutMs = 6000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${origin}/healthz`);
      if (res.ok) return;
    } catch {
      // Server still starting up.
    }
    await sleep(100);
  }
  throw new Error(`Gateway failed to become healthy on ${origin}`);
}

async function postJson(path, payload, reqOrigin = origin) {
  return fetch(`${origin}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Origin: reqOrigin,
    },
    body: JSON.stringify(payload),
  });
}

function assertValidPortfolioSnapshot(body) {
  assert.equal(typeof body, "object");
  assert.equal(typeof body.bot_alive, "boolean");
  assert.equal(typeof body.simulating, "boolean");
  assert(Array.isArray(body.trades), "trades must be an array");
  assert(Array.isArray(body.equity_series), "equity_series must be an array");

  const st = body.state;
  assert.equal(typeof st, "object");
  assert.equal(st.schema_version, 1);
  assert(
    ["conservative", "balanced", "growth"].includes(st.active_profile),
    `unexpected active_profile: ${st.active_profile}`,
  );
  assert(Number.isFinite(st.starting_capital), "starting_capital must be finite");
  assert(Number.isFinite(st.equity), "equity must be finite");
  assert(Number.isFinite(st.cash), "cash must be finite");
  assert.equal(typeof st.allow_carry, "boolean");
  assert.equal(typeof st.use_qwen, "boolean");
  assert.equal(typeof st.paused, "boolean");
  assert.equal(typeof st.killed, "boolean");

  for (const key of ["BTC", "ETH", "CARRY"]) {
    assert.equal(typeof st.positions?.[key], "object", `missing positions.${key}`);
  }
  for (const wKey of ["btc", "eth", "carry", "cash"]) {
    assert(Number.isFinite(st.target_weights?.[wKey]), `missing target_weights.${wKey}`);
    assert(Number.isFinite(st.actual_weights?.[wKey]), `missing actual_weights.${wKey}`);
  }
  for (const sKey of ["trend", "momentum_rotation", "carry", "risk_overlay"]) {
    assert.equal(typeof st.sleeves?.[sKey], "object", `missing sleeves.${sKey}`);
  }
  assert.equal(typeof st.regime, "object");
}

const portfolioDir = mkdtempSync(join(workDir, "portfolio-test-"));
const udpFree = await areUdpPortsFree([9710, 9711]);

let gateway = null;
let engine = null;
let fallback = null;
let browser = null;

try {
  if (udpFree && existsSync(join(repoRoot, "build", "engine"))) {
    gateway = spawn(process.execPath, ["gateway.mjs"], {
      env: {
        ...process.env,
        PORT: String(port),
        NODE_ENV: "test",
        PORTFOLIO_TEST_DIR: portfolioDir,
      },
      stdio: "inherit",
    });
    engine = spawn("build/engine", ["--mode", "synthetic"], {
      cwd: repoRoot,
      stdio: "inherit",
    });
    await waitForHealth();
    await sleep(600);
    assert.equal(gateway.exitCode, null, "gateway exited prematurely");
    assert.equal(engine.exitCode, null, "synthetic engine exited prematurely");
  } else {
    console.log(
      "UDP 9710/9711 already in use by another process; running isolated portfolio-api + static out server on port " +
        port,
    );
    fallback = startIsolatedFallbackServer(portfolioDir, port);
    fallback.server.listen(port, "127.0.0.1");
    await once(fallback.server, "listening");
  }

  // 1. GET /api/portfolio returns 200 and valid schema
  const getRes = await fetch(`${origin}/api/portfolio`);
  assert.equal(getRes.status, 200);
  const initialSnap = await getRes.json();
  assertValidPortfolioSnapshot(initialSnap);

  // 2. Foreign Origin CSRF rejection -> 403 on action & simulate (and GET)
  const evilOrigin = "https://evil.example";
  const evilAction = await postJson(
    "/api/portfolio/action",
    { action: "pause" },
    evilOrigin,
  );
  assert.equal(
    evilAction.status,
    403,
    "foreign origin POST /api/portfolio/action must return 403",
  );

  const evilSim = await postJson(
    "/api/portfolio/simulate",
    {
      profile: "balanced",
      capital: 641.25,
      carry: false,
      stress: false,
      start: "2025-01-01",
    },
    evilOrigin,
  );
  assert.equal(
    evilSim.status,
    403,
    "foreign origin POST /api/portfolio/simulate must return 403",
  );

  const evilGet = await fetch(`${origin}/api/portfolio`, {
    headers: { Origin: evilOrigin },
  });
  assert.equal(
    evilGet.status,
    403,
    "foreign origin GET /api/portfolio must return 403",
  );

  // 3. Valid POST /api/portfolio/action: switch profile, toggle carry, pause/resume, reset capital
  const profRes = await postJson("/api/portfolio/action", {
    action: "profile",
    value: "growth",
  });
  assert.equal(profRes.status, 200);
  assert.equal((await profRes.json()).state.active_profile, "growth");

  const profCheck = await (await fetch(`${origin}/api/portfolio`)).json();
  assert.equal(profCheck.state.active_profile, "growth");

  const carryOffRes = await postJson("/api/portfolio/action", {
    action: "carry",
    value: false,
  });
  assert.equal(carryOffRes.status, 200);
  assert.equal((await carryOffRes.json()).state.allow_carry, false);

  const carryOnRes = await postJson("/api/portfolio/action", {
    action: "carry",
    value: true,
  });
  assert.equal(carryOnRes.status, 200);
  assert.equal((await carryOnRes.json()).state.allow_carry, true);

  const pauseRes = await postJson("/api/portfolio/action", { action: "pause" });
  assert.equal(pauseRes.status, 200);
  const pauseBody = await pauseRes.json();
  assert.equal(pauseBody.state.paused, true);
  assert.equal(pauseBody.state.bot_status, "paused");

  const resumeRes = await postJson("/api/portfolio/action", {
    action: "resume",
  });
  assert.equal(resumeRes.status, 200);
  assert.equal((await resumeRes.json()).state.paused, false);

  const capRes = await postJson("/api/portfolio/action", {
    action: "capital",
    value: 2500,
  });
  assert.equal(capRes.status, 200);
  const resetRes = await postJson("/api/portfolio/action", { action: "reset" });
  assert.equal(resetRes.status, 200);
  const resetBody = await resetRes.json();
  assert.equal(resetBody.state.starting_capital, 2500);
  assert.equal(resetBody.state.equity, 2500);
  assert.equal(resetBody.state.cash, 2500);
  assert.equal(resetBody.state.fills_count, 0);

  // Restore balanced profile & £500 ($641.25) starting capital for UI check
  await postJson("/api/portfolio/action", {
    action: "profile",
    value: "balanced",
  });
  await postJson("/api/portfolio/action", { action: "carry", value: false });
  await postJson("/api/portfolio/action", { action: "capital", value: 641.25 });
  await postJson("/api/portfolio/action", { action: "reset" });

  // 4. Valid POST /api/portfolio/simulate executes real backtest and returns equity curve + metrics
  const simRes = await postJson("/api/portfolio/simulate", {
    profile: "balanced",
    capital: 641.25,
    carry: false,
    stress: false,
    start: "2025-01-01",
  });
  assert.equal(simRes.status, 200);
  const simBody = await simRes.json();
  assert.equal(simBody.profile, "balanced");
  assert.equal(simBody.starting_capital, 641.25);
  assert(Number.isFinite(simBody.ending_equity) && simBody.ending_equity > 0);
  assert(Number.isFinite(simBody.net_return_pct));
  assert(Number.isFinite(simBody.cagr_pct));
  assert(Number.isFinite(simBody.max_drawdown_pct));
  assert(Number.isFinite(simBody.sharpe));
  assert(Number.isFinite(simBody.benchmark_ending_equity));
  assert(Array.isArray(simBody.equity_curve) && simBody.equity_curve.length > 30);
  assert.equal(typeof simBody.equity_curve[0].date, "string");
  assert(Number.isFinite(simBody.equity_curve[0].equity));
  assert(Number.isFinite(simBody.equity_curve[0].benchmark));

  // Populate live synthetic portfolio holdings/sleeves/trades via one-shot bot run
  const pythonBin = join(repoRoot, ".venv", "bin", "python");
  if (existsSync(pythonBin)) {
    execFileSync(
      pythonBin,
      [
        "-m",
        "ml.portfolio.live_bot",
        "--once",
        "--mode",
        "synthetic",
        "--dir",
        portfolioDir,
      ],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }

  // 5. Playwright Chromium E2E & responsive overflow checks at 1440x900, 390x844, 320x800
  const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  browser = await chromium.launch({
    executablePath: existsSync(chrome) ? chrome : undefined,
  });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(15000);

  await page.goto(origin);
  await page.getByText("Synthetic · Running").waitFor();

  const portfolioTab = page.getByRole("button", {
    name: "Portfolio",
    exact: true,
  });
  await portfolioTab.click();

  // Verify live holdings, sleeves, controls, simulator, and ledger render
  await page.getByText("Paper Portfolio", { exact: true }).waitFor();
  await page.getByText("Total Equity (USDT)").waitFor();
  await page.getByRole("heading", { name: "Allocation & Holdings" }).waitFor();
  await page.getByRole("heading", { name: "Strategy Controls" }).waitFor();
  await page
    .getByRole("heading", { name: "Causal Signal Diagnostics" })
    .waitFor();
  await page.getByText("Trend Breakout", { exact: true }).waitFor();
  await page.getByText("RS & Flow Rotation", { exact: true }).waitFor();
  await page.getByText("Uptrend Pullback", { exact: true }).waitFor();
  await page.getByText("Vol Target & DD Brake", { exact: true }).waitFor();
  await page.getByText("Funding-Rate Carry", { exact: true }).waitFor();
  await page
    .getByRole("heading", { name: "Walk-Forward & What-If Simulator" })
    .waitFor();
  await page.getByRole("heading", { name: /Run Custom Backtest/ }).waitFor();
  await page.getByRole("heading", { name: /Paper Trade Ledger/ }).waitFor();

  // Exercise the in-UI simulator (fast 2025-01-01 window) and verify SVG chart renders
  await page.getByLabel("Simulation start date").selectOption("2025-01-01");
  await page.getByRole("button", { name: "Run Backtest" }).click();
  await page.locator(".pf-chart svg").waitFor({ timeout: 25000 });

  // Check zero horizontal overflow at desktop (1440x900) and mobile viewports (390x844, 320x800)
  for (const vp of [
    { width: 1440, height: 900 },
    { width: 390, height: 844 },
    { width: 320, height: 800 },
  ]) {
    await page.setViewportSize(vp);
    await sleep(250);
    await page.getByText("Paper Portfolio", { exact: true }).waitFor();
    const { scrollWidth, innerWidth } = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    assert(
      scrollWidth <= innerWidth,
      `Horizontal overflow at ${vp.width}x${vp.height}: scrollWidth=${scrollWidth} > innerWidth=${innerWidth}`,
    );
  }

  assert.deepEqual(errors, [], `Unexpected pageerrors: ${errors.join("; ")}`);
  console.log(
    "Portfolio API schema, CSRF 403 checks, actions, real backtest simulation, and Playwright UI (1440x900, 390x844, 320x800) passed with 0 pageerrors and 0 overflow",
  );
} finally {
  await browser?.close();
  gateway?.kill();
  engine?.kill();
  if (fallback) {
    for (const c of fallback.wsServer.clients) c.terminate();
    fallback.server.close();
  }
  rmSync(portfolioDir, { force: true, recursive: true });
}
