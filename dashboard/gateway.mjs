import http from "node:http";
import { createLab } from "./lab.mjs";
import { createPortfolioApi } from "./portfolio-api.mjs";
import { createSocket } from "node:dgram";
import { createReadStream, statSync, existsSync, readFileSync } from "node:fs";
import { resolve, extname, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execFile } from "node:child_process";
import { WebSocketServer, WebSocket } from "ws";
const env = process.env;
const base = fileURLToPath(new URL(".", import.meta.url)),
  root = resolve(base, "out");
const port = Number(env.PORT || 3210),
  host = env.HOST || "127.0.0.1";
const relay = env.RELAY_URL,
  key = env.RELAY_KEY;
if ((relay || env.RELAY_ONLY) && !key) throw Error("Missing relay key");
const recording = env.REPLAY_CSV || resolve(base, "../work/market.csv");
const recorded = existsSync(recording);
const resultsPath = resolve(base, "../data/1m/summary.json");
const minuteReports = existsSync(resultsPath)
  ? JSON.parse(readFileSync(resultsPath, "utf8"))
  : [];
const historyAvailable = minuteReports.length > 0;
const ws = new WebSocketServer({
  noServer: true,
  maxPayload: 2048,
  perMessageDeflate: false,
});
const send = (s, o) => {
  if (s.readyState === 1 && s.bufferedAmount < 131072) s.send(o);
};
let agent;
const researchFile = resolve(base, "../work/research.json");
if (!relay && !env.K_SERVICE)
  setInterval(() => {
    try {
      if (!latest?.agentEnabled || latest.mode !== "paper") {
        agent = undefined;
        return;
      }
      agent = JSON.parse(readFileSync(researchFile, "utf8"));
      if (agent.until * 1000 <= Date.now() && agent.state === "ready")
        agent.state = "expired";
    } catch {
      agent = undefined;
    }
  }, 1000).unref();
let latest,
  received = 0,
  running = false,
  lastLog = 0,
  lastFill = 0;
const history = [],
  historyTs = [],
  minuteSeries = [];
const udp = relay ? null : createSocket("udp4");
udp?.on("message", (buf, peer) => {
  if (peer.port !== 9711 || peer.address !== "127.0.0.1") return;
  try {
    const t = JSON.parse(buf);
    if (
      t.type !== "telemetry" ||
      !Number.isFinite(t.pnl) ||
      !Array.isArray(t.items)
    )
      return;
    if (t.started !== latest?.started) {
      history.length = historyTs.length = minuteSeries.length = 0;
      lastFill = 0;
    }
    if (t.mode === "paper" && t.agentEnabled) t.agent = agent;
    latest = t;
    received = Date.now();
    history.push(t.pnl);
    historyTs.push(t.ts);
    if (history.length > 600) {
      history.shift();
      historyTs.shift();
    }
    // Preserve the last observation in each UTC minute, plus the newest reading.
    const bucket = Math.floor(t.ts / 60000);
    const last = minuteSeries.at(-1);
    if (last && Math.floor(last[0] / 60000) === bucket) minuteSeries.pop();
    minuteSeries.push([t.ts, t.pnl]);
    while (minuteSeries.length && minuteSeries[0][0] < t.ts - 86400000)
      minuteSeries.shift();
    if (env.LOG_TRADES) {
      for (const f of t.recent.toReversed())
        if (f.id > lastFill) {
          console.log(JSON.stringify({ event: "fill", ...f, pnl: t.pnl }));
          lastFill = f.id;
        }
      if (received - lastLog > 10000) {
        console.log(
          JSON.stringify({
            event: "equity",
            ts: t.ts,
            pnl: t.pnl,
            drawdown: t.drawdown,
            connected: t.connected,
            fills: t.fills,
          }),
        );
        lastLog = received;
      }
    }
    const data = JSON.stringify({ ...t, recorded, historyAvailable });
    for (const s of ws.clients) send(s, data);
  } catch (e) {
    console.error(e.message);
  }
});
udp?.bind(9710, "127.0.0.1");
const fresh = () => Date.now() - received < 3000;
function metrics() {
  const data = {
    connected: Number(fresh() && latest?.connected),
    decision_p99_us: latest?.decision[1] ?? 0,
    inference_p99_us: latest?.inference[1] ?? 0,
    drawdown: latest?.drawdown ?? 0,
    pnl: latest?.pnl ?? 0,
    killed: Number(!!latest?.killed),
    dropped: latest?.dropped ?? 0,
  };
  return Object.entries(data)
    .map(([k, v]) => "# TYPE yote_" + k + " gauge\nyote_" + k + " " + v + "\n")
    .join("");
}
const types = {
  ".js": "text/javascript",
  ".html": "text/html; charset=utf-8",
  ".css": "text/css",
  ".png": "image/png",
  ".woff2": "font/woff2",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};
const lab =
  host === "127.0.0.1" && !relay && !env.RELAY_ONLY && !env.K_SERVICE
    ? createLab(
        resolve(base, ".."),
        env.NODE_ENV === "test" ? env.LAB_TEST_DIR : undefined,
      )
    : null;
const portfolioApi =
  host === "127.0.0.1" && !relay && !env.RELAY_ONLY && !env.K_SERVICE
    ? createPortfolioApi(
        resolve(base, ".."),
        env.NODE_ENV === "test" ? env.PORTFOLIO_TEST_DIR : undefined,
      )
    : null;
const server = http.createServer((req, res) => {
  const fail = () => res.writeHead(404).end();
  try {
    const url = new URL(req.url, "http://localhost").pathname;
    if (url === "/lab" || url.startsWith("/lab/")) {
      if (!lab || !fresh() || !["paper", "synthetic"].includes(latest?.mode))
        return fail();
      return lab.handle(req, res, port);
    }
    if (url === "/api/portfolio" || url.startsWith("/api/portfolio/")) {
      if (
        !portfolioApi ||
        (latest?.mode && !["paper", "synthetic"].includes(latest.mode))
      )
        return fail();
      return portfolioApi.handle(req, res, server.address()?.port ?? port);
    }
    if (url === "/healthz") return res.end("ok");
    if (
      url === "/metrics" &&
      !relay &&
      ["127.0.0.1", "::1"].includes(req.socket.remoteAddress)
    ) {
      res.setHeader("content-type", "text/plain; version=0.0.4");
      return res.end(metrics());
    }
    if (env.RELAY_ONLY) return fail();
    const target = resolve(
      root,
      "." + (url === "/" ? "/index.html" : decodeURIComponent(url)),
    );
    const mime = types[extname(target)];
    if (!target.startsWith(root + "/") || !mime || !statSync(target).isFile())
      return fail();
    res.setHeader("Content-Type", mime);
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader(
      "Cache-Control",
      url.startsWith("/_next/static/")
        ? "public,max-age=31536000,immutable"
        : "private,no-cache",
    );
    createReadStream(target).on("error", fail).pipe(res);
  } catch {
    fail();
  }
});
server.on("upgrade", (req, socket, head) => {
  const origin = req.headers.origin;
  const local = ["localhost", "127.0.0.1"].includes(
    req.headers.host?.split(":")[0],
  );
  const validOrigin =
    origin === "https://" + req.headers.host ||
    (local && origin === "http://" + req.headers.host);
  const authorized = env.RELAY_ONLY
    ? req.headers.authorization === "Bearer " + key
    : (validOrigin || (!origin && local && !env.K_SERVICE)) &&
      (env.K_SERVICE || local);
  if (!authorized || req.url !== "/ws") return socket.destroy();
  ws.handleUpgrade(req, socket, head, (s) =>
    ws.emit("connection", s, req.headers["x-yote-phone"] === "1"),
  );
});
ws.on("connection", (s, phone) => {
  s.on("error", () => s.terminate());
  if (relay) {
    const upstream = new WebSocket(relay, {
      headers: { Authorization: "Bearer " + key },
      handshakeTimeout: 5000,
    });
    upstream.on("message", (buf) => send(s, buf.toString()));
    upstream.on("close", () => s.close());
    upstream.on("error", () => s.close());
    s.on("message", (buf) => send(upstream, buf.toString()));
    s.on("close", () => upstream.close());
    return;
  }
  if (latest && fresh())
    send(
      s,
      JSON.stringify({
        ...latest,
        history,
        historyTs,
        minuteSeries,
        recorded,
        historyAvailable,
      }),
    );
  let previous = 0;
  s.on("message", (buf) => {
    const error = (message) =>
      send(s, JSON.stringify({ type: "error", message }));
    try {
      const {
        action,
        symbol = "BTCUSDT",
        ticks = 20000,
        threshold = 0.68,
        fee = 3,
        confirm,
        single = true,
        source = "synthetic",
        model = "alpha",
        passive = true,
      } = JSON.parse(buf);
      if (phone && (!fresh() || !["paper", "synthetic"].includes(latest?.mode)))
        return error("Paper mode required");
      if (action !== "kill" && Date.now() - previous < 80)
        return error("Please wait a moment");
      previous = Date.now();
      if (action === "minutes") {
        const found = minuteReports.find(
          (r) => r.model === model && r.symbol === symbol,
        );
        if (!found)
          return error("Run the minute history backtests locally first.");
        return send(
          s,
          JSON.stringify({
            ...found,
            source: "minutes",
            type: "report",
            fee: 3,
          }),
        );
      }
      if (action === "backtest") {
        if (
          !["synthetic", "recorded"].includes(source) ||
          (source === "recorded" && !recorded)
        )
          return error("Recording unavailable");
        if (running) return error("Simulation in progress");
        if (
          !["alpha", "hybrid", "agreement"].includes(model) ||
          !["BTCUSDT", "ETHUSDT", "both"].includes(symbol) ||
          ![5000, 20000, 50000].includes(ticks) ||
          ![0.68, 0.8].includes(threshold) ||
          ![1, 3, 10].includes(fee)
        )
          return error("Invalid run parameters");
        const baseModel = env.MODEL || resolve(base, "../ml/alpha.onnx");
        const modelFile =
          model === "alpha"
            ? baseModel
            : resolve(dirname(baseModel), model + ".onnx");
        running = true;
        execFile(
          env.BACKTEST || resolve(base, "../build/backtest"),
          [
            "--model",
            modelFile,
            "--symbol",
            symbol,
            ...(source === "recorded" ? ["--csv", recording] : []),
            "--passive",
            passive ? "1" : "0",
            "--ticks",
            String(ticks),
            "--threshold",
            String(threshold),
            "--stop-bps",
            String(latest?.stopBps ?? 30),
            "--take-bps",
            String(latest?.takeBps ?? 60),
            "--taker-bps",
            String(fee),
            "--single",
            single ? "1" : "0",
          ],
          {
            timeout: 30000,
            env: {
              ...env,
              YOTE_INFERENCE: model === "alpha" ? "fixed" : "ort",
            },
          },
          (err, out) => {
            running = false;
            if (err)
              return error("Backtest failed. Check the binary and model.");
            try {
              send(
                s,
                JSON.stringify({
                  type: "report",
                  model,
                  source,
                  symbol,
                  fee,
                  ...JSON.parse(out),
                }),
              );
            } catch {
              error("Invalid report");
            }
          },
        );
      } else if (
        [
          "pause",
          "resume",
          "maker",
          "taker",
          "ping",
          "single",
          "dual",
          "sl10",
          "sl20",
          "sl30",
          "tp30",
          "tp60",
          "tp90",
          "strict",
          "normal",
          "kill",
        ].includes(action)
      ) {
        if (action === "kill" && confirm !== "FLATTEN")
          return error("Confirmation required");
        if (!fresh()) return error("Engine offline");
        udp.send(action, 9711, "127.0.0.1");
      } else error("Unknown command");
    } catch {
      error("Invalid request");
    }
  });
});
server.listen(port, host, () =>
  console.log("TradingYote listening on " + host + ":" + port),
);

process.once("SIGTERM", () => {
  for (const client of ws.clients) client.terminate();
  udp?.close();
  server.close(() => process.exit(0));
});
