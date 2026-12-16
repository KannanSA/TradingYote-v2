import { chromium } from "playwright";
import { existsSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import assert from "node:assert/strict";
import { WebSocket } from "ws";
import { once } from "node:events";

const host = process.argv[2] || "http://127.0.0.1:3210/";
const endpoint = new URL("/ws", host).href.replace(/^http/, "ws");
const mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const out = process.env.YOTE_SWARM || resolve("../work/swarm");
mkdirSync(out, { recursive: true });
const feed = new WebSocket(endpoint);
const [raw] = await once(feed, "message");
feed.close();
const real = JSON.parse(raw);
assert.equal(real.type, "telemetry");
assert(["paper", "synthetic"].includes(real.mode));
const baseline = {
  ...real,
  agent: {
    state: "ready",
    at: 1700000000,
    assets: {
      BTC: { score: -0.75, positive: 0, publishers: 4 },
      ETH: { score: 0.1, positive: 1, publishers: 2 },
    },
  },
  agentEnabled: true,
  entryMask: 0,
  enabled: true,
  connected: true,
  killed: false,
  recorded: false,
  items: real.items.map((i) => ({ ...i, inventory: 0, pending: false })),
  recent: [],
  pnl: -2.04,
  started: Date.UTC(2026, 1, 1, 9),
  ts: Date.UTC(2026, 1, 1, 11),
  history: Array(600).fill(-2.04),
  historyTs: undefined,
  minuteSeries: undefined,
};
const browser = await chromium.launch({
  executablePath: existsSync(mac) ? mac : undefined,
});
try {
  const errors = [];
  const page = await browser.newPage({ viewport: { width: 639, height: 725 } });
  page.on("pageerror", (e) => errors.push(e.message));
  const button = (name) => page.getByRole("button", { name, exact: true });
  await page.goto(host);
  await button("Overview").click();
  await page.locator(".session-plot").waitFor({ timeout: 5000 });
  await page
    .locator(".workspace")
    .screenshot({ path: resolve(out, "session.png") });
  await page.close();
  const p = await browser.newPage({ viewport: { width: 639, height: 725 } });
  p.on("pageerror", (e) => errors.push(e.message));
  let channel;
  const stub = async (ws) => {
    const ts = baseline.ts + (channel ? 600 : 0);
    channel = ws;
    ws.send(JSON.stringify({ ...baseline, ts }));
  };
  await p.routeWebSocket("**/ws", stub);
  const choose = (label) =>
    p.getByRole("button", { name: label, exact: true }).click();
  const shown = (selector) => p.locator(selector).waitFor({ timeout: 5000 });
  const push = (data) => channel.send(JSON.stringify(data));
  await p.goto(host);
  await choose("Overview");
  await shown(".unchanged");
  assert.match(
    await p.locator(".trace-notice").textContent(),
    /two positive publishers/,
  );
  assert.match(await p.locator(".unchanged").textContent(), /-2.0400/);
  assert.match(await p.locator(".trace-notice").textContent(), /Qwen blocked/);
  assert.match(
    await p.locator(".session-chart .axis").textContent(),
    /10:58:00/,
  );
  await p.locator(".session-plot").hover();
  await shown(".trace-tooltip");
  assert.match(await p.locator(".trace-tooltip").textContent(), /10:59:/);
  const when = baseline.ts;
  const updated = {
    ...baseline,
    ts: when + 200,
    pnl: -1.91,
    entryMask: 3,
    history: undefined,
  };
  push(updated);
  await shown(".session-chart .axis:has-text('High -1.9100')");
  await choose("Up to 24h");
  await shown(".session-chart .axis:has-text('Minute samples')");
  const series = Array.from({ length: 121 }, (_, i) => [
    when - (120 - i) * 60000,
    Math.sin(i / 6),
  ]);
  const restored = {
    ...updated,
    ts: when + 400,
    history: [-1.94, -1.91],
    historyTs: [when + 200, when + 400],
    minuteSeries: series,
  };
  push(restored);
  await shown(".session-chart .axis:has-text('09:00:00')");
  assert.equal(
    (
      await p.locator(".session-plot path[stroke='#ff688b']").getAttribute("d")
    ).split("L").length,
    121,
  );
  for (const width of [320, 390, 639, 1080]) {
    await p.setViewportSize({ width, height: 800 });
    assert(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      "overflow " + width,
    );
  }
  await choose("Recent");
  await channel.close();
  await shown(".unchanged");
  await choose("Up to 24h");
  await shown(".session-chart .axis:has-text('09:00:00')");
  await choose("Recent");
  push({ ...updated, started: when + 1000, ts: when + 1000, pnl: 0 });
  await shown(".empty.chart");
  push({ ...updated, started: when + 1000, ts: when + 1200, pnl: 0 });
  await shown(".unchanged");
  assert.doesNotMatch(
    await p.locator(".session-chart").textContent(),
    /-2.0400/,
  );
  assert.deepEqual(errors, []);
  console.log(
    "Read-only session check, flat and moving P&L, timestamps, long range, four widths, reconnect and session reset passed.",
  );
} finally {
  await browser.close();
}
