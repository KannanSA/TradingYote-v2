// Separate tunnel origin. The public tunnel is never pointed at the local gateway.
import { gzipSync } from "node:zlib";

import { createServer } from "node:http";
import { randomBytes, timingSafeEqual } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import { writeFileSync, rmSync, readFileSync } from "node:fs";
import { WebSocket, WebSocketServer } from "ws";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
process.chdir(fileURLToPath(new URL("../", import.meta.url)));
process.umask(0o077);
const random = () => randomBytes(32).toString("base64url");
const matches = (a, b) =>
  typeof a === "string" &&
  typeof b === "string" &&
  a.length === 43 &&
  /^[A-Za-z0-9_-]+$/.test(a) &&
  timingSafeEqual(Buffer.from(a), Buffer.from(b));
let host = "",
  token = "",
  session = "",
  deadline = 0,
  expiry = 0,
  tries = 0;
const mobile = readFileSync("dashboard/mobile.html", "utf8");
const state = "work/phone.json";
const paired = (req) =>
  session &&
  Date.now() < expiry &&
  matches(
    req.headers.cookie?.match(
      /(?:^|; )__Host-yote=([A-Za-z0-9_-]{43})(?:;|$)/,
    )?.[1],
    session,
  );
const sockets = new WebSocketServer({
  noServer: true,
  maxPayload: 2048,
  perMessageDeflate: false,
});
function rotate() {
  if (!host) return;
  for (const s of sockets.clients) s.terminate();
  session = "";
  token = random();
  deadline = Date.now() + 30 * 60000;
  const made = spawnSync(
    ".venv/bin/python",
    [
      "-c",
      'import qrcode,sys; qrcode.make(sys.stdin.read()).save("work/phone.png")',
    ],
    { input: "https://" + host + "/#" + token },
  );
  if (made.status !== 0) throw Error("Unable to generate QR");
  writeFileSync(state, JSON.stringify({ pid: process.pid, host, deadline }));
}
process.on("SIGUSR2", rotate);
setInterval(() => {
  tries = 0;
  if (Date.now() > expiry) {
    session = "";
    for (const s of sockets.clients) s.terminate();
  }
  if (token && Date.now() > deadline) {
    token = "";
    rmSync("work/phone.png", { force: true });
  }
}, 30000).unref();
function challenge(res) {
  const nonce = random();
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.setHeader(
    "Content-Security-Policy",
    "default-src 'none'; style-src 'nonce-" +
      nonce +
      "'; script-src 'nonce-" +
      nonce +
      "'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
  );
  res.end(
    '<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TradingYote pairing</title><style nonce="' +
      nonce +
      '">body{margin:0;min-height:100svh;display:grid;place-items:center;color:#fff;font:16px/1.6 system-ui;background:linear-gradient(160deg,#43465e,#191b26)}main{max-width:310px;margin:16px;padding:28px;background:#222431;border-radius:16px}h1{font-size:25px}p{color:#dadbed}button{border:0;color:white;background:#ef305e;border-radius:10px;font:bold 16px system-ui;width:100%;padding:16px}</style><main><h1>¥ &nbsp;TradingYote</h1><p id="hint">Scan the pairing QR code from your Mac to open the private paper dashboard.</p><button hidden id="pair">Pair this phone</button></main><script nonce="' +
      nonce +
      '">const key=location.hash.slice(1);history.replaceState(null,"","/");const pair=document.getElementById("pair"),hint=document.getElementById("hint");if(key.length===43){pair.hidden=false;hint.innerText="Only pair a phone you trust. This grants access to paper trading controls for 12 hours.";pair.onclick=async()=>{pair.disabled=true;try{const r=await fetch("/pair",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key})});if(r.ok){location.replace("/");return}}catch{}hint.innerText="Pairing failed. Refresh the QR code on your Mac and scan again."}}</script></html>',
  );
}
const server = createServer(
  { maxHeaderSize: 8192, requestTimeout: 10000 },
  (req, res) => {
    const deny = () => res.writeHead(403).end();
    res.setHeader("Cache-Control", "private, no-store");
    res.setHeader("Referrer-Policy", "no-referrer");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader("X-Content-Type-Options", "nosniff");
    if (!host || req.headers.host !== host) return deny();
    if (req.method === "POST" && req.url === "/pair") {
      if (
        req.headers.origin !== "https://" + host ||
        req.headers["content-type"] !== "application/json" ||
        ++tries > 15
      )
        return deny();
      let body = "";
      req.on("data", (b) => {
        body += b;
        if (body.length > 256) req.destroy();
      });
      req.on("end", () => {
        try {
          if (
            !token ||
            Date.now() > deadline ||
            !matches(JSON.parse(body).key, token)
          )
            return deny();
          token = "";
          session = random();
          expiry = Date.now() + 43200000;
          rmSync("work/phone.png", { force: true });
          res.setHeader(
            "Set-Cookie",
            "__Host-yote=" +
              session +
              "; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age=43200",
          );
          res.writeHead(204).end();
        } catch {
          deny();
        }
      });
      return;
    }
    if (req.method !== "GET") return deny();
    if (!paired(req)) return req.url === "/" ? challenge(res) : deny();
    if (req.url !== "/") return deny();
    const nonce = random();
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.setHeader(
      "Content-Security-Policy",
      "default-src 'none'; style-src 'nonce-" +
        nonce +
        "'; script-src 'nonce-" +
        nonce +
        "'; connect-src 'self' wss://" +
        host +
        "; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    );
    const html = mobile.replaceAll("__NONCE__", nonce);
    if (req.headers["accept-encoding"]?.includes("gzip")) {
      res.setHeader("Content-Encoding", "gzip");
      return res.end(gzipSync(html));
    }
    res.end(html);
  },
);
server.on("upgrade", (req, socket, head) => {
  if (
    !host ||
    req.headers.host !== host ||
    req.headers.origin !== "https://" + host ||
    req.url !== "/ws" ||
    !paired(req)
  )
    return socket.destroy();
  sockets.handleUpgrade(req, socket, head, (s) => {
    const local = new WebSocket("ws://127.0.0.1:3210/ws", {
      headers: { "X-Yote-Phone": "1" },
      handshakeTimeout: 4000,
    });
    const until = expiry;
    let paper = false,
      lastSent = 0,
      lastPong = -1,
      pending = false;
    s.on("message", (b) => {
      if (!paper || Date.now() >= until || local.readyState !== 1) return;
      if (b.toString() === "ack") {
        pending = false;
        return;
      }
      try {
        const { action, confirm } = JSON.parse(b);
        if (
          [
            "ping",
            "pause",
            "resume",
            "sl10",
            "sl20",
            "sl30",
            "tp30",
            "tp60",
            "tp90",
            "kill",
          ].includes(action)
        )
          local.send(JSON.stringify({ action, confirm }));
      } catch {
        s.terminate();
      }
    });
    local.on("message", (buf) => {
      try {
        const t = JSON.parse(buf);
        if (t.type === "telemetry")
          paper = ["paper", "synthetic"].includes(t.mode);
        if (!paper || Date.now() >= until) return s.terminate();
        if (t.type === "telemetry") {
          if (t.pong === lastPong && (pending || Date.now() - lastSent < 1200))
            return;
          lastSent = Date.now();
          lastPong = t.pong;
          pending = true;
          for (const field of [
            "agent",
            "threshold",
            "historyAvailable",
            "historyTs",
            "minuteSeries",
            "passive",
            "single",
            "recorded",
            "decision",
            "inference",
            "recent",
            "dropped",
          ])
            delete t[field];
          t.items = t.items.map(({ ageMs, inventory, mid, pending, out }) => ({
            ageMs,
            inventory,
            mid: +mid.toFixed(2),
            pending,
            out,
          }));
          t.pnl = +t.pnl.toFixed(5);
          t.drawdown = +t.drawdown.toFixed(5);
          if (t.history)
            t.history = t.history
              .filter((_, i) => i % 24 === 0)
              .map((n) => +n.toFixed(4));
        }
        if (s.readyState === 1 && s.bufferedAmount < 131072)
          s.send(JSON.stringify(t));
      } catch {
        s.terminate();
      }
    });
    s.on("error", () => s.terminate());
    local.on("error", () => s.terminate());
    local.on("close", () => s.close());
    s.on("close", () => local.terminate());
  });
});
let child;
function stop() {
  child?.kill("SIGTERM");
  rmSync(state, { force: true });
  rmSync("work/phone.png", { force: true });
  process.exit(0);
}
process.on("SIGTERM", stop);
process.on("SIGINT", stop);
server.listen(3212, "127.0.0.1", () => {
  child = spawn(
    "ssh",
    [
      "-T",
      "-F",
      "/dev/null",
      "-o",
      "BatchMode=yes",
      "-o",
      "UserKnownHostsFile=" + resolve("dashboard/tunnel.known_hosts"),
      "-o",
      "StrictHostKeyChecking=yes",
      "-o",
      "IdentitiesOnly=yes",
      "-o",
      "IdentityAgent=none",
      "-o",
      "IdentityFile=none",
      "-o",
      "ExitOnForwardFailure=yes",
      "-o",
      "ServerAliveInterval=30",
      "-o",
      "ServerAliveCountMax=3",
      "-R",
      "80:127.0.0.1:3212",
      "nokey@localhost.run",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );
  for (const stream of [child.stdout, child.stderr])
    stream.on("data", (b) => {
      const line = b.toString();
      const found = line.match(/https:\/\/([a-z0-9-]+\.(?:app\.)?lhr\.life)\b/);
      if (found && host !== found[1]) {
        host = found[1];
        rotate();
      }
      if (/permission denied|error:|failed:/i.test(line))
        console.error("Tunnel connection failed");
    });
  child.on("exit", stop);
});
